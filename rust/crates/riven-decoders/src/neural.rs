//! Learned decoder: a one-hidden-layer network trained on simulated errors to
//! predict the logical class of a syndrome, combined with a linear-algebra
//! correction that always satisfies the syndrome. A wrong prediction can
//! therefore cause a logical error but never leave the code space.

use crate::gf2::BitMatrix;
use crate::graph::Decoder;
use crate::{support, DecodingProblem};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[derive(Debug, Clone, Copy)]
pub struct TrainOptions {
    pub hidden: usize,
    pub steps: usize,
    pub batch: usize,
    pub learning_rate: f64,
    /// Physical error rate of the training samples, unless they are given one for each bit.
    pub p: f64,
    pub seed: u64,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self { hidden: 64, steps: 3000, batch: 64, learning_rate: 3e-3, p: 0.1, seed: 0 }
    }
}

/// Dense layer with Adam state.
#[derive(Debug, Clone)]
struct Layer {
    inputs: usize,
    w: Vec<f64>, // row per output: inputs weights then bias
    m: Vec<f64>,
    v: Vec<f64>,
}

impl Layer {
    fn new(inputs: usize, outputs: usize, rng: &mut StdRng) -> Self {
        let scale = (6.0 / (inputs + outputs).max(1) as f64).sqrt();
        let len = (inputs + 1) * outputs;
        let w = (0..len)
            .map(|i| if i % (inputs + 1) == inputs { 0.0 } else { rng.gen_range(-scale..scale) })
            .collect();
        Self { inputs, w, m: vec![0.0; len], v: vec![0.0; len] }
    }

    fn forward(&self, x: &[f64]) -> Vec<f64> {
        self.w
            .chunks(self.inputs + 1)
            .map(|row| row[self.inputs] + row.iter().zip(x).map(|(w, x)| w * x).sum::<f64>())
            .collect()
    }

    fn accumulate(&self, grad: &mut [f64], x: &[f64], delta: &[f64]) {
        for (row, d) in grad.chunks_mut(self.inputs + 1).zip(delta) {
            for (g, x) in row.iter_mut().zip(x) {
                *g += d * x;
            }
            row[self.inputs] += d;
        }
    }

    fn adam(&mut self, grad: &[f64], lr: f64, t: i32) {
        let (b1, b2) = (0.9f64, 0.999f64);
        let lr = lr * (1.0 - b2.powi(t)).sqrt() / (1.0 - b1.powi(t));
        for (i, &g) in grad.iter().enumerate() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            self.w[i] -= lr * self.m[i] / (self.v[i].sqrt() + 1e-8);
        }
    }
}

fn to_input(s: &[bool]) -> Vec<f64> {
    s.iter().map(|&b| if b { 1.0 } else { -1.0 }).collect()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Debug, Clone)]
pub struct NeuralDecoder {
    problem: DecodingProblem,
    matrix: BitMatrix,
    order: Vec<usize>,
    hidden: Layer,
    output: Layer,
}

impl NeuralDecoder {
    /// Trains on i.i.d. errors of rate `opts.p`. Deterministic for a given seed.
    pub fn train(problem: DecodingProblem, opts: TrainOptions) -> Self {
        let rates = vec![opts.p; problem.checks.num_bits];
        Self::train_with_rates(problem, &rates, opts)
    }

    /// As [`Self::train`], with a separate error rate for each bit in place of `opts.p`.
    pub fn train_with_rates(problem: DecodingProblem, rates: &[f64], opts: TrainOptions) -> Self {
        assert_eq!(rates.len(), problem.checks.num_bits, "need one rate per bit");
        assert!(rates.iter().all(|p| (0.0..=1.0).contains(p)), "rates must be in [0, 1]");
        assert!(opts.hidden > 0 && opts.batch > 0, "hidden and batch must be > 0");
        let mut rng = StdRng::seed_from_u64(opts.seed);
        let (n, m, k) = (problem.checks.num_bits, problem.checks.checks.len(), problem.logical_tests.len());
        let matrix = BitMatrix::from_supports(n, &problem.checks.checks);
        let mut net = Self {
            hidden: Layer::new(m, opts.hidden, &mut rng),
            output: Layer::new(opts.hidden, k, &mut rng),
            problem,
            matrix,
            order: (0..n).collect(),
        };
        for step in 1..=opts.steps {
            let mut gh = vec![0.0; net.hidden.w.len()];
            let mut go = vec![0.0; net.output.w.len()];
            for _ in 0..opts.batch {
                let e: Vec<bool> = rates.iter().map(|&p| rng.gen_bool(p)).collect();
                let x = to_input(&net.problem.syndrome(&e));
                let class = net.problem.logical_class(&e);
                let h: Vec<f64> = net.hidden.forward(&x).into_iter().map(f64::tanh).collect();
                let y = net.output.forward(&h);
                let dy: Vec<f64> = y
                    .iter()
                    .zip(&class)
                    .map(|(&y, &c)| (sigmoid(y) - f64::from(u8::from(c))) / opts.batch as f64)
                    .collect();
                let dh: Vec<f64> = (0..h.len())
                    .map(|j| {
                        let back: f64 = dy.iter().enumerate().map(|(o, d)| d * net.output.w[o * (h.len() + 1) + j]).sum();
                        back * (1.0 - h[j] * h[j])
                    })
                    .collect();
                net.output.accumulate(&mut go, &h, &dy);
                net.hidden.accumulate(&mut gh, &x, &dh);
            }
            let lr = opts.learning_rate * (1.0 - 0.9 * step as f64 / opts.steps as f64);
            net.hidden.adam(&gh, lr, step as i32);
            net.output.adam(&go, lr, step as i32);
        }
        net
    }

    /// Predicted probability that each logical test is flipped.
    pub fn class_marginals(&self, syndrome: &[bool]) -> Vec<f64> {
        let h: Vec<f64> = self.hidden.forward(&to_input(syndrome)).into_iter().map(f64::tanh).collect();
        self.output.forward(&h).into_iter().map(sigmoid).collect()
    }
}

impl Decoder for NeuralDecoder {
    /// Panics if `defects` is not a syndrome any error can produce.
    fn decode(&self, defects: &[usize]) -> Vec<usize> {
        let syndrome = self.problem.defects_to_syndrome(defects);
        let mut e = self.matrix.solve(&syndrome, &self.order).expect("syndrome is not producible by any error");
        let target: Vec<bool> = self.class_marginals(&syndrome).iter().map(|&p| p > 0.5).collect();
        self.problem.shift_to_class(&mut e, &target);
        support(&e)
    }
}
