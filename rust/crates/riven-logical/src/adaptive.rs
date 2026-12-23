//! Decoding that learns the noise from the syndrome data itself.
//!
//! For detectors `i`, `j` joined by an edge of probability `p`, the detection
//! events are correlated in a way that fixes `p` (Spitz et al. 2018, Google
//! Quantum AI 2021). Averages decay with time, so the estimate follows drift.

use crate::spacetime::{either, FaultModel, Matcher};

pub struct AdaptiveDecoder {
    model: FaultModel,
    /// Detector pairs (or a detector and the boundary) and their total prior probability.
    edges: Vec<(usize, Option<usize>)>,
    prior: Vec<f64>,
    single: Vec<f64>,
    pair: Vec<f64>,
    /// Effective number of shots behind the averages.
    weight: f64,
    decay: f64,
    refresh: usize,
    since_refresh: usize,
    matcher: Matcher,
}

/// Shots' worth of trust in the prior rates.
const PRIOR_SHOTS: f64 = 100.0;

impl AdaptiveDecoder {
    /// `prior` supplies the structure and initial rates. Statistics fade over
    /// about `memory_shots` shots; weights are recomputed every `refresh` shots.
    pub fn new(prior: FaultModel, memory_shots: f64, refresh: usize) -> Self {
        assert!(memory_shots >= 1.0 && refresh > 0, "memory_shots must be >= 1 and refresh > 0");
        let mut edges = Vec::new();
        let mut rates: Vec<f64> = Vec::new();
        for f in &prior.faults {
            let Some(key) = Self::edge(&f.detectors) else { continue };
            match edges.iter().position(|e| *e == key) {
                Some(i) => rates[i] = either(rates[i], f.p),
                None => {
                    edges.push(key);
                    rates.push(f.p);
                }
            }
        }
        Self {
            matcher: Matcher::new(&prior),
            single: vec![0.0; prior.num_detectors],
            pair: vec![0.0; edges.len()],
            prior: rates,
            edges,
            model: prior,
            weight: 0.0,
            decay: 1.0 - 1.0 / memory_shots,
            refresh,
            since_refresh: 0,
        }
    }

    fn edge(detectors: &[usize]) -> Option<(usize, Option<usize>)> {
        match *detectors {
            [a] => Some((a, None)),
            [a, b] => Some((a.min(b), Some(a.max(b)))),
            _ => None,
        }
    }

    /// Decodes one shot, then learns from it.
    pub fn decode(&mut self, defects: &[usize]) -> bool {
        let flip = self.matcher.decode(defects);
        self.weight = self.weight * self.decay + 1.0;
        let mut hit = vec![false; self.single.len()];
        defects.iter().for_each(|&d| hit[d] = true);
        for (s, &h) in self.single.iter_mut().zip(&hit) {
            *s = *s * self.decay + f64::from(u8::from(h));
        }
        for (s, e) in self.pair.iter_mut().zip(&self.edges) {
            let both = hit[e.0] && e.1.is_some_and(|b| hit[b]);
            *s = *s * self.decay + f64::from(u8::from(both));
        }
        self.since_refresh += 1;
        if self.since_refresh == self.refresh {
            self.since_refresh = 0;
            self.matcher = Matcher::new(&self.learned());
        }
        flip
    }

    /// Current estimate of each edge's total fault probability.
    fn edge_rates(&self) -> Vec<f64> {
        let mean = |s: f64| s / self.weight.max(1.0);
        let mut rates = vec![0.0; self.edges.len()];
        // Product of (1 - 2p) over the two-detector edges at each detector.
        let mut bulk = vec![1.0; self.single.len()];
        for (i, &(a, b)) in self.edges.iter().enumerate() {
            let Some(b) = b else { continue };
            let (xa, xb, xab) = (mean(self.single[a]), mean(self.single[b]), mean(self.pair[i]));
            let denominator = 1.0 - 2.0 * xa - 2.0 * xb + 4.0 * xab;
            let inside = if denominator > 1e-9 { 0.25 - (xab - xa * xb) / denominator } else { 0.0 };
            rates[i] = (0.5 - inside.max(0.0).sqrt()).clamp(0.0, 0.49);
            bulk[a] *= 1.0 - 2.0 * rates[i];
            bulk[b] *= 1.0 - 2.0 * rates[i];
        }
        for (i, &(a, b)) in self.edges.iter().enumerate() {
            if b.is_none() {
                rates[i] = (0.5 - 0.5 * (1.0 - 2.0 * mean(self.single[a])) / bulk[a].max(1e-9)).clamp(0.0, 0.49);
            }
        }
        let trust = self.weight / (self.weight + PRIOR_SHOTS);
        rates.iter().zip(&self.prior).map(|(r, p)| trust * r + (1.0 - trust) * p).collect()
    }

    /// The fault model with the rates learned so far.
    pub fn learned(&self) -> FaultModel {
        let rates = self.edge_rates();
        let mut out = self.model.clone();
        for f in &mut out.faults {
            if let Some(key) = Self::edge(&f.detectors) {
                let i = self.edges.iter().position(|e| *e == key).expect("every fault has an edge");
                // Parallel faults keep their prior proportions.
                f.p = (f.p * rates[i] / self.prior[i].max(1e-12)).clamp(1e-9, 0.49);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spacetime::memory;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    /// Rates of a device where every seventh fault location is bad; `phase` picks which.
    fn uneven(phase: usize) -> FaultModel {
        let mut m = memory(5, 5, 0.006, 0.006)[0].clone();
        for (i, f) in m.faults.iter_mut().enumerate() {
            if i % 37 % 7 == phase {
                f.p = 0.12;
            }
        }
        m
    }

    /// The same numbers are pinned in `python/tests/test_logical.py`.
    #[test]
    fn seeded_decoding_shared_with_the_python_tests() {
        let device = memory(3, 3, 0.05, 0.01)[0].clone();
        let prior = memory(3, 3, 0.01, 0.05)[0].clone();
        let (fixed, mut adaptive) = (Matcher::new(&prior), AdaptiveDecoder::new(prior, 2000.0, 100));
        let mut rng = StdRng::seed_from_u64(3);
        let mut wrong = [0, 0];
        for _ in 0..4000 {
            let (defects, flipped) = device.sample(&mut rng);
            wrong[0] += usize::from(fixed.decode(&defects) != flipped);
            wrong[1] += usize::from(adaptive.decode(&defects) != flipped);
        }
        assert_eq!(wrong, [653, 475]);
    }

    #[test]
    fn learned_rates_converge_and_beat_a_uniform_prior_through_drift() {
        let prior = memory(5, 5, 0.02, 0.02)[0].clone();
        let fixed = Matcher::new(&prior);
        let mut adaptive = AdaptiveDecoder::new(prior, 4000.0, 500);
        let mut rng = StdRng::seed_from_u64(11);
        for phase in [1, 4] {
            let truth = uneven(phase);
            for _ in 0..12_000 {
                let (defects, _) = truth.sample(&mut rng);
                adaptive.decode(&defects);
            }
            let ideal = Matcher::new(&truth);
            let (mut a, mut b, mut c) = (0, 0, 0);
            for _ in 0..12_000 {
                let (defects, flipped) = truth.sample(&mut rng);
                a += usize::from(adaptive.decode(&defects) != flipped);
                b += usize::from(fixed.decode(&defects) != flipped);
                c += usize::from(ideal.decode(&defects) != flipped);
            }
            println!("phase {phase}: adaptive {a}, fixed {b}, true rates {c}");
            assert!((a as f64) < 0.85 * b as f64 && (a as f64) < 1.25 * c as f64, "adaptive {a} fixed {b} ideal {c}");
        }
    }
}
