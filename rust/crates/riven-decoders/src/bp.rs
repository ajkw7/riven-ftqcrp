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

/// For each position, the product of all other values.
///
/// Checks of circuit-level fault models touch hundreds of faults, so long lists
/// use running products from both ends. Short ones multiply directly, which
/// rounds differently and keeps seeded results of small-weight codes unchanged.
fn products_of_others(values: &[f64], out: &mut [f64]) {
    if values.len() <= 16 {
        for (pos, slot) in out.iter_mut().enumerate().take(values.len()) {
            *slot = values.iter().enumerate().filter(|&(j, _)| j != pos).map(|(_, &v)| v).product();
        }
        return;
    }
    let mut before = 1.0;
    for (slot, v) in out.iter_mut().zip(values) {
        *slot = before;
        before *= v;
    }
    let mut after = 1.0;
    for (slot, v) in out.iter_mut().zip(values).rev() {
        *slot *= after;
        after *= v;
    }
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
    let (llr, converged) = belief_propagation_soft(h, syndrome, p, max_iters);
    ((0..h.num_bits).filter(|&b| llr[b] < 0.0).collect(), converged)
}

/// Like [`belief_propagation_decode`], but returns each bit's posterior
/// log-likelihood ratio (negative means "flipped").
pub fn belief_propagation_soft(
    h: &ParityCheckMatrix,
    syndrome: &[bool],
    p: f64,
    max_iters: usize,
) -> (Vec<f64>, bool) {
    belief_propagation_with_rates(h, syndrome, &vec![p; h.num_bits], max_iters)
}

/// Like [`belief_propagation_soft`], with a separate prior error probability for each bit.
pub fn belief_propagation_with_rates(
    h: &ParityCheckMatrix,
    syndrome: &[bool],
    rates: &[f64],
    max_iters: usize,
) -> (Vec<f64>, bool) {
    assert_eq!(rates.len(), h.num_bits, "one prior per bit");
    assert_eq!(
        syndrome.len(),
        h.checks.len(),
        "syndrome length must match number of checks"
    );
    assert!(
        rates.iter().all(|&p| p > 0.0 && p < 1.0),
        "p must be in (0,1) for a finite prior LLR"
    );

    let prior_llr: Vec<f64> = rates.iter().map(|p| ((1.0 - p) / p).ln()).collect();
    let n = h.num_bits;
    let m = h.checks.len();

    let mut bit_to_check: Vec<Vec<f64>> =
        h.checks.iter().map(|c| c.iter().map(|&b| prior_llr[b]).collect()).collect();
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
    let mut others = vec![1.0; max_deg];
    let mut total_llr = prior_llr.clone();

    for _ in 0..max_iters {
        for i in 0..m {
            tanh_vals.clear();
            for &x in &bit_to_check[i] {
                tanh_vals.push((x / 2.0).tanh().clamp(-0.999_999, 0.999_999));
            }
            let sign = if syndrome[i] { -1.0 } else { 1.0 };
            products_of_others(&tanh_vals, &mut others);
            for (slot, product) in check_to_bit[i].iter_mut().zip(&others) {
                *slot = sign * 2.0 * product.clamp(-0.999_999, 0.999_999).atanh();
            }
        }

        total_llr.copy_from_slice(&prior_llr);
        for (i, check) in h.checks.iter().enumerate() {
            for (pos, &b) in check.iter().enumerate() {
                total_llr[b] += check_to_bit[i][pos];
            }
        }
        for b in 0..n {
            hard_decision[b] = total_llr[b] < 0.0;
        }

        if satisfies_syndrome(h, syndrome, &hard_decision) {
            return (total_llr, true);
        }

        for b in 0..n {
            for &(i, pos) in &bit_occurrences[b] {
                bit_to_check[i][pos] = total_llr[b] - check_to_bit[i][pos];
            }
        }
    }

    let converged = satisfies_syndrome(h, syndrome, &hard_decision);
    (total_llr, converged)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_products_agree_with_direct_ones() {
        let values: Vec<f64> = (0..40).map(|i| 0.9 + 0.002 * f64::from(i)).collect();
        let mut out = vec![7.0; 50];
        products_of_others(&values, &mut out);
        for (i, x) in out[..40].iter().enumerate() {
            let direct: f64 = values.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, v)| v).product();
            assert!((x - direct).abs() < 1e-14);
        }
    }

    #[test]
    fn unequal_rates_decide_between_equivalent_explanations() {
        // Checks (0, 1) and (1, 2) both fire: bit 1 alone, or bits 0 and 2.
        let h = repetition_check_matrix(3);
        for (rates, want) in [([0.1, 0.1, 0.1], vec![1]), ([0.3, 0.001, 0.3], vec![0, 2])] {
            let (llr, ok) = belief_propagation_with_rates(&h, &[true, true], &rates, 20);
            assert!(ok);
            assert_eq!((0..3).filter(|&b| llr[b] < 0.0).collect::<Vec<_>>(), want);
        }
    }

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
