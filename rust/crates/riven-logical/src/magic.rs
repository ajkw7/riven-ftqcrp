//! Magic states: 15-to-1 distillation and T gates by injection.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use riven_sim::gates::{one_qubit, two_qubit};
use riven_sim::{StateVector, C64};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Distillation {
    /// Probability that the round is accepted.
    pub accept: f64,
    /// Error rate of the output state, given acceptance.
    pub output_error: f64,
}

/// Exact 15-to-1 performance (Bravyi and Kitaev 2005) for independent Z errors
/// of rate `p` on the input states and perfect Clifford gates; `~35 p^3`.
pub fn distill_15_to_1(p: f64) -> Distillation {
    let a = 1.0 - 2.0 * p;
    let seen = 1.0 + 15.0 * a.powi(8);
    // The closed form cancels badly for small p, so use the weight enumerator there.
    let output = if p < 1e-3 { 35.0 * p.powi(3) } else { (1.0 + 15.0 * a.powi(8) - 15.0 * a.powi(7) - a.powi(15)) / (2.0 * seen) };
    Distillation { accept: seen / 16.0, output_error: output }
}

/// Runs the 15-to-1 circuit on faulty inputs. Input `i` rotates the parity of
/// the qubits in the binary form of `i + 1` together with the output qubit; a Z
/// error on it adds that parity as an extra Z. Returns the four check outcomes
/// (all false = accept) and the fidelity of the output qubit with the T-type state.
pub fn distillation_circuit(errors: &[bool; 15]) -> ([bool; 4], f64) {
    let n = 5;
    let mut sv = StateVector::new(n);
    let (h, x) = (one_qubit("h").unwrap(), two_qubit("cnot").unwrap());
    (0..n).for_each(|q| sv.apply_1q(q, &h));
    let half = std::f64::consts::PI / 8.0;
    let zero = C64::new(0.0, 0.0);
    for (i, &error) in errors.iter().enumerate() {
        let controls: Vec<usize> = (0..4).filter(|b| (i + 1) >> b & 1 == 1).collect();
        controls.iter().for_each(|&c| sv.apply_2q(c, 4, &x));
        let sign = if error { -1.0 } else { 1.0 };
        sv.apply_1q(4, &[[C64::from_polar(1.0, -half), zero], [zero, C64::from_polar(1.0, half) * sign]]);
        controls.iter().for_each(|&c| sv.apply_2q(c, 4, &x));
    }
    let mut rng = StdRng::seed_from_u64(0);
    let checks = [0, 1, 2, 3].map(|q| {
        sv.apply_1q(q, &h);
        sv.measure(q, &mut rng) == 1
    });
    // Ideal output is T^dagger |+>, whose Bloch vector is (1, -1, 0) / sqrt(2).
    let b = sv.bloch(4);
    (checks, 0.5 + 0.5 * (b[0] - b[1]) * std::f64::consts::FRAC_1_SQRT_2)
}

/// Monte Carlo of repeated distillation: `levels` rounds starting from input error `p`.
pub fn simulate_distillation(p: f64, trials: usize, seed: u64) -> Distillation {
    let mut rng = StdRng::seed_from_u64(seed);
    let (mut accepted, mut wrong) = (0usize, 0usize);
    for _ in 0..trials {
        // Checks are the parities of the error set's binary labels; the output flips on odd weight.
        let (mut syndrome, mut odd) = (0usize, false);
        for i in 1..16 {
            if rng.gen::<f64>() < p {
                syndrome ^= i;
                odd = !odd;
            }
        }
        if syndrome == 0 {
            accepted += 1;
            wrong += usize::from(odd);
        }
    }
    Distillation { accept: accepted as f64 / trials.max(1) as f64, output_error: wrong as f64 / accepted.max(1) as f64 }
}

/// Applies T to the state with Bloch angles `(theta, phi)` using one magic state,
/// a CNOT, a measurement and a conditional S. Returns the fidelity with the
/// exact result; `faulty` puts a Z error on the magic state.
pub fn inject_t(theta: f64, phi: f64, faulty: bool, rng: &mut impl Rng) -> f64 {
    let gate = |n: &str| one_qubit(n).expect("known gate");
    let (c, s) = ((theta / 2.0).cos(), (theta / 2.0).sin());
    let prepare = [[C64::new(c, 0.0), -C64::from_polar(s, -phi)], [C64::from_polar(s, phi), C64::new(c, 0.0)]];
    let mut sv = StateVector::new(2);
    sv.apply_1q(0, &prepare);
    sv.apply_1q(1, &gate("h"));
    sv.apply_1q(1, &gate("t"));
    if faulty {
        sv.apply_1q(1, &gate("z"));
    }
    sv.apply_2q(0, 1, &two_qubit("cnot").expect("known gate"));
    if sv.measure(1, rng) == 1 {
        sv.apply_1q(0, &gate("s"));
    }
    let mut want = StateVector::new(1);
    want.apply_1q(0, &prepare);
    want.apply_1q(0, &gate("t"));
    let (a, b) = (sv.bloch(0), want.bloch(0));
    0.5 * (1.0 + a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>())
}

/// Monte Carlo of [`inject_t`] with magic states that carry a Z error with
/// probability `p`: the mean fidelity, `1 - p sin^2(theta)` in the limit.
pub fn simulate_t_injection(theta: f64, phi: f64, p: f64, trials: usize, seed: u64) -> f64 {
    let mut rng = StdRng::seed_from_u64(seed);
    let total: f64 = (0..trials)
        .map(|_| {
            let faulty = rng.gen::<f64>() < p;
            inject_t(theta, phi, faulty, &mut rng)
        })
        .sum();
    total / trials.max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formula_matches_enumeration() {
        for p in [2e-3, 0.01, 0.05, 0.1] {
            let (mut pass, mut bad) = (0.0, 0.0);
            for set in 0u32..1 << 15 {
                let w = set.count_ones() as i32;
                if (0..15).filter(|i| set >> i & 1 == 1).fold(0, |s, i| s ^ (i + 1)) == 0 {
                    let prob = f64::powi(p, w) * f64::powi(1.0 - p, 15 - w);
                    pass += prob;
                    bad += if w % 2 == 1 { prob } else { 0.0 };
                }
            }
            let d = distill_15_to_1(p);
            assert!((d.accept - pass).abs() < 1e-12 && (d.output_error - bad / pass).abs() < 1e-10, "{p}");
        }
        assert!((distill_15_to_1(1.1e-3).output_error / (35.0 * 1.1e-3f64.powi(3)) - 1.0).abs() < 0.02);
    }

    #[test]
    fn the_circuit_obeys_the_error_rule() {
        let mut rng = StdRng::seed_from_u64(2);
        for t in 0..60 {
            let errors: [bool; 15] = std::array::from_fn(|_| t > 0 && rng.gen_bool(0.25));
            let syndrome = (0..15).filter(|&i| errors[i]).fold(0, |s, i| s ^ (i + 1));
            let (checks, fidelity) = distillation_circuit(&errors);
            assert_eq!(checks, std::array::from_fn(|b| syndrome >> b & 1 == 1));
            if syndrome == 0 {
                let odd = errors.iter().filter(|&&e| e).count() % 2 == 1;
                assert!((fidelity - if odd { 0.0 } else { 1.0 }).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn simulation_agrees_with_the_formula() {
        let (s, d) = (simulate_distillation(0.05, 200_000, 4), distill_15_to_1(0.05));
        assert!((s.accept - d.accept).abs() < 0.005 && (s.output_error / d.output_error - 1.0).abs() < 0.15, "{s:?} {d:?}");
    }

    #[test]
    fn mean_injection_fidelity_follows_the_error_rate() {
        assert!((simulate_t_injection(1.0, 0.3, 0.0, 100, 1) - 1.0).abs() < 1e-9);
        let (p, s) = (0.2, 1.0f64.sin().powi(2));
        let mean = simulate_t_injection(1.0, 0.3, p, 10_000, 1);
        // Five standard deviations.
        assert!((mean - (1.0 - p * s)).abs() < 5.0 * s * (p * (1.0 - p) / 10_000.0).sqrt(), "{mean}");
    }

    /// The same number is pinned in `python/tests/test_logical.py`.
    #[test]
    fn seeded_injection_shared_with_the_python_tests() {
        assert!((simulate_t_injection(1.0, 0.3, 0.2, 1000, 5) - 0.869_006_417_619_391).abs() < 1e-12);
    }

    #[test]
    fn injection_applies_t_and_passes_errors_through() {
        let mut rng = StdRng::seed_from_u64(6);
        for _ in 0..50 {
            let (theta, phi) = (rng.gen_range(0.0..3.1), rng.gen_range(0.0..6.2));
            assert!((inject_t(theta, phi, false, &mut rng) - 1.0).abs() < 1e-9);
            // A Z on the magic state becomes a Z on the data: fidelity cos^2(theta).
            assert!((inject_t(theta, phi, true, &mut rng) - theta.cos().powi(2)).abs() < 1e-9);
        }
    }
}
