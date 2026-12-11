//! Belief-propagation decoding via the sum-product algorithm over a binary
//! parity-check (Tanner) graph.
//!
//! Operates directly on data-qubit indices for any CSS check matrix. On
//! graphs with short cycles (such as surface-code weight-4 plaquettes), BP may
//! not converge, so callers should check the returned convergence flag and
//! fall back to a matching decoder when false.

/// A binary parity-check matrix as a Tanner graph: `checks[i]` lists the
/// data-bit indices check `i` involves (each check tests their XOR parity).
#[derive(Debug, Clone)]
pub struct ParityCheckMatrix {
    pub num_bits: usize,
    pub checks: Vec<Vec<usize>>,
}

impl ParityCheckMatrix {
    pub fn new(num_bits: usize, checks: Vec<Vec<usize>>) -> Self {
        for check in &checks {
            for &b in check {
                assert!(
                    b < num_bits,
                    "check references bit {b} but num_bits={num_bits}"
                );
            }
        }
        Self { num_bits, checks }
    }
}

fn satisfies_syndrome(h: &ParityCheckMatrix, syndrome: &[bool], decision: &[bool]) -> bool {
    h.checks
        .iter()
        .enumerate()
        .all(|(i, check)| check.iter().fold(false, |acc, &b| acc ^ decision[b]) == syndrome[i])
}

/// Sum-product belief-propagation decode: given `syndrome` (one bit per
/// check, true = unsatisfied) and a uniform per-bit prior error probability
/// `p`, returns the bits BP proposes flipping and whether that correction
/// satisfies every check within `max_iters` rounds.
pub fn belief_propagation_decode(
    h: &ParityCheckMatrix,
    syndrome: &[bool],
    p: f64,
    max_iters: usize,
) -> (Vec<usize>, bool) {
    assert_eq!(
        syndrome.len(),
        h.checks.len(),
        "syndrome length must match number of checks"
    );
    assert!(
        p > 0.0 && p < 1.0,
        "p must be in (0,1) for a finite prior LLR"
    );

    let prior_llr = ((1.0 - p) / p).ln();
    let n = h.num_bits;
    let m = h.checks.len();

    let mut bit_to_check: Vec<Vec<f64>> =
        h.checks.iter().map(|c| vec![prior_llr; c.len()]).collect();
    let mut bit_occurrences: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (i, check) in h.checks.iter().enumerate() {
        for (pos, &b) in check.iter().enumerate() {
            bit_occurrences[b].push((i, pos));
        }
    }

    let mut hard_decision = vec![false; n];
    let mut check_to_bit: Vec<Vec<f64>> = h.checks.iter().map(|c| vec![0.0; c.len()]).collect();
    let max_deg = h.checks.iter().map(Vec::len).max().unwrap_or(0);
    let mut tanh_vals = Vec::with_capacity(max_deg);
    let mut total_llr = vec![0.0; n];

    for _ in 0..max_iters {
        for i in 0..m {
            tanh_vals.clear();
            for &x in &bit_to_check[i] {
                tanh_vals.push((x / 2.0).tanh().clamp(-0.999_999, 0.999_999));
            }
            let sign = if syndrome[i] { -1.0 } else { 1.0 };
            for (pos, slot) in check_to_bit[i].iter_mut().enumerate() {
                let product: f64 = tanh_vals
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != pos)
                    .map(|(_, &tv)| tv)
                    .product();
                *slot = sign * 2.0 * product.clamp(-0.999_999, 0.999_999).atanh();
            }
        }

        total_llr.fill(prior_llr);
        for (i, check) in h.checks.iter().enumerate() {
            for (pos, &b) in check.iter().enumerate() {
                total_llr[b] += check_to_bit[i][pos];
            }
        }
        for b in 0..n {
            hard_decision[b] = total_llr[b] < 0.0;
        }

        if satisfies_syndrome(h, syndrome, &hard_decision) {
            return ((0..n).filter(|&b| hard_decision[b]).collect(), true);
        }

        for b in 0..n {
            for &(i, pos) in &bit_occurrences[b] {
                bit_to_check[i][pos] = total_llr[b] - check_to_bit[i][pos];
            }
        }
    }

    let converged = satisfies_syndrome(h, syndrome, &hard_decision);
    ((0..n).filter(|&b| hard_decision[b]).collect(), converged)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repetition_check_matrix(n: usize) -> ParityCheckMatrix {
        let checks = (0..n - 1).map(|i| vec![i, i + 1]).collect();
        ParityCheckMatrix::new(n, checks)
    }

    #[test]
    fn no_syndrome_means_no_correction() {
        let h = repetition_check_matrix(5);
        let (correction, ok) = belief_propagation_decode(&h, &[false; 4], 0.05, 20);
        assert!(ok);
        assert!(correction.is_empty());
    }

    #[test]
    fn single_interior_flip_on_repetition_code() {
        let h = repetition_check_matrix(5);
        // Bit 2 flipped: checks (1,2) and (2,3) both fire, (0,1) and (3,4) don't.
        let syndrome = vec![false, true, true, false];
        let (correction, ok) = belief_propagation_decode(&h, &syndrome, 0.05, 20);
        assert!(ok);
        assert_eq!(correction, vec![2]);
    }

    #[test]
    fn endpoint_flip_on_repetition_code() {
        let h = repetition_check_matrix(5);
        // Bit 0 flipped: only check (0,1) fires.
        let syndrome = vec![true, false, false, false];
        let (correction, ok) = belief_propagation_decode(&h, &syndrome, 0.05, 20);
        assert!(ok);
        assert_eq!(correction, vec![0]);
    }

    #[test]
    fn two_well_separated_flips() {
        let h = repetition_check_matrix(9);
        // Bits 1 and 6 flipped: checks (0,1),(1,2) fire around bit 1;
        // checks (5,6),(6,7) fire around bit 6.
        let mut syndrome = vec![false; 8];
        syndrome[0] = true;
        syndrome[1] = true;
        syndrome[5] = true;
        syndrome[6] = true;
        let (correction, ok) = belief_propagation_decode(&h, &syndrome, 0.05, 30);
        assert!(
            ok,
            "expected convergence on a well-separated two-flip syndrome"
        );
        assert_eq!(correction, vec![1, 6]);
    }

    #[test]
    fn bounded_iteration_count_always_terminates() {
        // A 4-cycle Tanner graph (like a single surface-code plaquette):
        // BP is not guaranteed to converge here, but the function must
        // still return within max_iters regardless.
        let h = ParityCheckMatrix::new(4, vec![vec![0, 1], vec![1, 2], vec![2, 3], vec![3, 0]]);
        let (_correction, _ok) =
            belief_propagation_decode(&h, &[true, false, true, false], 0.1, 10);
        // No panic and no infinite loop is the actual assertion here.
    }
}
