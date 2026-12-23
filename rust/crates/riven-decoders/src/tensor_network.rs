//! Tensor-network maximum-likelihood decoder.
//!
//! The joint distribution over (syndrome, logical class) is built as an MPS
//! with one site per check and one per logical test. A qubit with error rate
//! `p` acts as `(1 - p) I + p X_S` on the sites `S` it flips; a check is
//! projected onto its observed value once its last qubit has been applied, so
//! bonds stay small. What remains is the probability of each logical class
//! summed over all consistent errors, i.e. degeneracy is accounted for.
//! Exact when the bond cap does not bind.

use crate::gf2::BitMatrix;
use crate::graph::Decoder;
use crate::{support, DecodingProblem};
use riven_sim::{Mps, MpsOptions};

/// Classes are enumerated, so the number of logical qubits is capped.
pub const MAX_LOGICALS: usize = 10;

#[derive(Debug, Clone)]
pub struct TensorNetworkDecoder {
    problem: DecodingProblem,
    matrix: BitMatrix,
    rates: Vec<f64>,
    opts: MpsOptions,
    /// Sites flipped by each qubit, in application order.
    steps: Vec<(usize, Vec<usize>)>,
    /// Checks that become final after each step.
    finished: Vec<Vec<usize>>,
}

impl TensorNetworkDecoder {
    /// `rates[q]` is qubit `q`'s error probability; `max_bond` caps the MPS bond.
    pub fn new(problem: DecodingProblem, rates: Vec<f64>, max_bond: usize) -> Self {
        let (n, m) = (problem.checks.num_bits, problem.checks.checks.len());
        assert_eq!(rates.len(), n, "one error rate per qubit");
        assert!(rates.iter().all(|p| (0.0..=1.0).contains(p)), "rates must be in [0, 1]");
        assert!(
            problem.logical_tests.len() <= MAX_LOGICALS,
            "tensor-network decoder enumerates logical classes; {} logical qubits is over the limit of {MAX_LOGICALS}",
            problem.logical_tests.len()
        );
        let mut steps: Vec<(usize, Vec<usize>)> = (0..n).map(|q| (q, Vec::new())).collect();
        for (site, row) in problem.checks.checks.iter().chain(&problem.logical_tests).enumerate() {
            for &q in row {
                steps[q].1.push(site);
            }
        }
        steps.sort_by_key(|(q, sites)| {
            let checks: Vec<usize> = sites.iter().copied().filter(|&s| s < m).collect();
            (checks.iter().max().copied(), checks.iter().min().copied(), *q)
        });
        let mut finished = vec![Vec::new(); n];
        for c in 0..m {
            let last = steps.iter().rposition(|(_, s)| s.contains(&c)).unwrap_or(0);
            finished[last].push(c);
        }
        let matrix = BitMatrix::from_supports(n, &problem.checks.checks);
        let opts = MpsOptions { max_bond, cutoff: 1e-20 };
        Self { problem, matrix, rates, opts, steps, finished }
    }

    /// Normalized probability of each logical class given the syndrome. Bit `i`
    /// of the index is the parity of `logical_tests[i]`.
    pub fn class_probabilities(&self, syndrome: &[bool]) -> Vec<f64> {
        let (m, k) = (self.problem.checks.checks.len(), self.problem.logical_tests.len());
        assert_eq!(syndrome.len(), m, "syndrome length must match number of checks");
        let mut mps = Mps::new((m + k).max(1), self.opts);
        for ((q, sites), done) in self.steps.iter().zip(&self.finished) {
            mps.apply_branching_flip(sites, 1.0 - self.rates[*q], self.rates[*q]);
            for &c in done {
                mps.project_out(c, syndrome[c]);
            }
            mps.normalize();
        }
        let mut probs: Vec<f64> = (0..1usize << k)
            .map(|class| {
                let bits: Vec<bool> = (0..(m + k).max(1)).map(|i| i >= m && class >> (i - m) & 1 == 1).collect();
                mps.amplitude(&bits).re.max(0.0) // truncation can leave tiny negatives
            })
            .collect();
        let total: f64 = probs.iter().sum();
        if total > 0.0 {
            probs.iter_mut().for_each(|p| *p /= total);
        }
        probs
    }
}

impl Decoder for TensorNetworkDecoder {
    /// Panics if `defects` is not a syndrome any error can produce.
    fn decode(&self, defects: &[usize]) -> Vec<usize> {
        let syndrome = self.problem.defects_to_syndrome(defects);
        let probs = self.class_probabilities(&syndrome);
        let best = (0..probs.len()).max_by(|&a, &b| probs[a].total_cmp(&probs[b])).unwrap_or(0);
        let order: Vec<usize> = (0..self.matrix.cols).collect();
        let mut e = self.matrix.solve(&syndrome, &order).expect("syndrome is not producible by any error");
        let target: Vec<bool> = (0..self.problem.logical_tests.len()).map(|i| best >> i & 1 == 1).collect();
        self.problem.shift_to_class(&mut e, &target);
        support(&e)
    }
}
