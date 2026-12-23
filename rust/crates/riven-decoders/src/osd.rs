//! Belief propagation followed by order-0 ordered-statistics decoding
//! (Panteleev & Kalachev 2021): when BP does not converge, the syndrome is
//! solved exactly on the bits BP considers least reliable. Works on any code,
//! including qLDPC codes with no matching structure.

use crate::bp::belief_propagation_with_rates;
use crate::gf2::BitMatrix;
use crate::graph::Decoder;
use crate::{support, DecodingProblem};

#[derive(Debug, Clone)]
pub struct BpOsdDecoder {
    problem: DecodingProblem,
    matrix: BitMatrix,
    rates: Vec<f64>,
    max_iters: usize,
}

impl BpOsdDecoder {
    pub fn new(problem: DecodingProblem, p: f64, max_iters: usize) -> Self {
        let rates = vec![p; problem.checks.num_bits];
        Self::with_rates(problem, rates, max_iters)
    }

    /// As [`Self::new`], with a separate error rate for each bit.
    pub fn with_rates(problem: DecodingProblem, rates: Vec<f64>, max_iters: usize) -> Self {
        let matrix = BitMatrix::from_supports(problem.checks.num_bits, &problem.checks.checks);
        let rates = rates.into_iter().map(|p| p.clamp(1e-9, 0.499)).collect();
        Self { problem, matrix, rates, max_iters }
    }
}

impl Decoder for BpOsdDecoder {
    /// Panics if `defects` is not a syndrome any error can produce.
    fn decode(&self, defects: &[usize]) -> Vec<usize> {
        if defects.is_empty() {
            return Vec::new();
        }
        let syndrome = self.problem.defects_to_syndrome(defects);
        let (llr, converged) = belief_propagation_with_rates(&self.problem.checks, &syndrome, &self.rates, self.max_iters);
        if converged {
            return (0..llr.len()).filter(|&b| llr[b] < 0.0).collect();
        }
        let mut order: Vec<usize> = (0..llr.len()).collect();
        order.sort_by(|&a, &b| llr[a].total_cmp(&llr[b]));
        support(&self.matrix.solve(&syndrome, &order).expect("syndrome is not producible by any error"))
    }
}
