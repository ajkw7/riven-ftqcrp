//! Quantum error correction codes built on the stabilizer tableau backend:
//! 3-qubit bit-flip and phase-flip repetition codes, Shor's 9-qubit code,
//! Steane's [[7,1,3]] CSS code, a distance-d rotated surface code, and
//! general CSS codes (toric, XZZX, color, qLDPC) in `css`.

use rand::Rng;
use riven_circuit::{execute_in_shot, last_outcomes, Circuit, NoiseConfig, ShotState};
use riven_decoders::MajorityVoteDecoder3;
use riven_hardware::DeviceProfile;
use riven_stabilizer::StabilizerTableau;

pub mod bacon_shor;
pub mod css;
pub mod css_circuit;
pub mod logical_qubit;
pub mod phase_flip;
pub mod shor;
pub mod steane;
pub mod surface;

pub use bacon_shor::{
    run_bacon_shor_trial, run_bacon_shor_trial_multiround,
    run_bacon_shor_trial_multiround_with_noise, run_bacon_shor_trial_with_noise,
    BaconShorTrialResult,
};
pub use css::{code_capacity_trial, CssCode, PauliNoise};
pub use css_circuit::CssCircuitTrial;
pub use logical_qubit::{
    run_logical_trial, BaconShorCode, BitFlipCode, LogicalQubit, LogicalTrialResult, PhaseFlipCode,
    ShorCode, SteaneCode, SurfaceCode,
};

pub fn default_device(num_qubits: usize) -> DeviceProfile {
    DeviceProfile::superconducting_transmon(1, num_qubits)
}

pub use phase_flip::{run_phase_flip_trial, run_phase_flip_trial_with_noise, PhaseFlipTrialResult};
pub use shor::{run_shor_trial, run_shor_trial_with_noise, ShorTrialResult};
pub use steane::{run_steane_trial, run_steane_trial_in_basis, run_steane_trial_with_noise, SteaneTrialResult};
pub use surface::{
    run_surface_code_trial, run_surface_code_trial_in_basis, run_surface_code_trial_multiround,
    run_surface_code_trial_multiround_in_basis, run_surface_code_trial_multiround_with_noise,
    run_surface_code_trial_with_noise, CheckKind,
    DecoderChoice, SurfaceCodeContext, SurfaceCodeLattice, SurfaceTrialResult,
};

/// Outcome of a single bit-flip-code trial.
#[derive(Debug, Clone, Copy)]
pub struct TrialResult {
    pub logical_bit_in: bool,
    pub logical_bit_out: bool,
    pub syndrome: (bool, bool),
    pub correction: Option<usize>,
}

impl TrialResult {
    pub fn logical_error(&self) -> bool {
        self.logical_bit_in != self.logical_bit_out
    }
}

/// Runs one trial of the 3-qubit bit-flip repetition code under independent
/// per-qubit X-error noise with probability `p`.
///
/// Layout: qubits 0-2 are the data qubits, qubits 3-4 are syndrome
/// ancillas. A uniformly random logical bit is encoded, X errors are
/// injected independently on each data qubit with probability `p`, the two
/// adjacent-parity stabilizers (Z0Z1, Z1Z2) are measured via ancilla CNOTs,
/// the majority-vote decoder proposes a correction, and the logical value
/// is read out via majority vote of the three data qubits. Z errors do not
/// affect the result; `run_bit_flip_x_basis_trial_with_noise` shows them.
pub fn run_bit_flip_trial(p: f64, rng: &mut impl Rng) -> TrialResult {
    let device = default_device(5);
    let noise = NoiseConfig::default();
    run_bit_flip_trial_with_noise(p, &device, &noise, rng)
}

pub fn run_bit_flip_trial_with_noise(
    p: f64,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    rng: &mut impl Rng,
) -> TrialResult {
    assert!((0.0..=1.0).contains(&p), "p must be in [0,1]");
    let logical_bit_in = rng.gen_bool(0.5);
    let mut t = StabilizerTableau::new(5);
    let mut shot = ShotState::for_trial(5, 3);

    let encode = build_bit_flip_encode_circuit(logical_bit_in, p, rng);
    execute_in_shot(&encode, device, noise, &mut shot, &mut t, rng);

    let outcomes = last_outcomes(&execute_in_shot(
        &build_bit_flip_syndrome_circuit().starting_round(0),
        device,
        noise,
        &mut shot,
        &mut t,
        rng,
    ));
    let s01 = outcomes[&3] == 1;
    let s12 = outcomes[&4] == 1;
    let correction = decode_bit_flip_syndrome(&outcomes);

    let readout = build_bit_flip_readout_circuit(correction);
    let outcomes = last_outcomes(&execute_in_shot(&readout, device, noise, &mut shot, &mut t, rng));
    let logical_bit_out = decode_bit_flip_readout(&outcomes);
    shot.assert_complete();

    TrialResult {
        logical_bit_in,
        logical_bit_out,
        syndrome: (s01, s12),
        correction,
    }
}

/// As `run_bit_flip_trial_with_noise`, with the logical bit stored as
/// `|000> + |111>` or `|000> - |111>` and read out as the X-parity of the three
/// data qubits. This is flipped by Z errors, which the code cannot correct, and
/// not by X errors.
pub fn run_bit_flip_x_basis_trial_with_noise(
    p: f64,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    rng: &mut impl Rng,
) -> TrialResult {
    assert!((0.0..=1.0).contains(&p), "p must be in [0,1]");
    let logical_bit_in = rng.gen_bool(0.5);
    let mut t = StabilizerTableau::new(5);
    let mut shot = ShotState::for_trial(5, 3);

    let mut encode = Circuit::new(5);
    if logical_bit_in {
        encode.x(0);
    }
    encode.h(0);
    encode.instructions.extend(build_bit_flip_encode_circuit(false, p, rng).instructions);
    execute_in_shot(&encode, device, noise, &mut shot, &mut t, rng);

    let syndrome = build_bit_flip_syndrome_circuit().starting_round(0);
    let outcomes = last_outcomes(&execute_in_shot(&syndrome, device, noise, &mut shot, &mut t, rng));
    let correction = decode_bit_flip_syndrome(&outcomes);

    let mut readout = build_bit_flip_correction_circuit(correction);
    for q in 0..3 {
        readout.h(q).measure(q);
    }
    let data = last_outcomes(&execute_in_shot(&readout, device, noise, &mut shot, &mut t, rng));
    shot.assert_complete();

    TrialResult {
        logical_bit_in,
        logical_bit_out: (data[&0] + data[&1] + data[&2]) % 2 == 1,
        syndrome: (outcomes[&3] == 1, outcomes[&4] == 1),
        correction,
    }
}

/// Layout: qubits 0-2 are the data qubits, qubits 3-4 are syndrome
/// ancillas. Shared by `run_bit_flip_trial_with_noise` and
/// `logical_qubit::BitFlipCode` so the two entry points can't drift apart.
pub(crate) fn build_bit_flip_encode_circuit(
    logical_bit_in: bool,
    p: f64,
    rng: &mut impl Rng,
) -> Circuit {
    let mut c = Circuit::new(5);
    if logical_bit_in {
        c.x(0);
    }
    c.cnot(0, 1).cnot(0, 2);
    for q in 0..3 {
        if rng.gen_bool(p) {
            c.x(q);
        }
    }
    c
}

pub(crate) fn build_bit_flip_syndrome_circuit() -> Circuit {
    let mut c = Circuit::new(5);
    c.cnot(0, 3).cnot(1, 3).cnot(1, 4).cnot(2, 4);
    c.measure(3).measure(4);
    c
}

pub(crate) fn decode_bit_flip_syndrome(
    outcomes: &std::collections::HashMap<usize, u8>,
) -> Option<usize> {
    let s01 = outcomes[&3] == 1;
    let s12 = outcomes[&4] == 1;
    MajorityVoteDecoder3.decode(s01, s12)
}

pub(crate) fn build_bit_flip_correction_circuit(correction: Option<usize>) -> Circuit {
    let mut c = Circuit::new(5);
    if let Some(q) = correction {
        c.x(q);
    }
    c
}

pub(crate) fn build_bit_flip_readout_circuit(correction: Option<usize>) -> Circuit {
    let mut c = build_bit_flip_correction_circuit(correction);
    c.measure(0).measure(1).measure(2);
    c
}

pub(crate) fn decode_bit_flip_readout(outcomes: &std::collections::HashMap<usize, u8>) -> bool {
    outcomes[&0] + outcomes[&1] + outcomes[&2] >= 2
}

/// Closed-form logical failure probability for the 3-qubit bit-flip code
/// under independent per-qubit error probability `p`: fails exactly when 2
/// or 3 of the 3 qubits flip.
pub fn analytic_logical_error_rate(p: f64) -> f64 {
    3.0 * p * p * (1.0 - p) + p * p * p
}

#[cfg(test)]
mod tests {
    use super::*;
    use riven_circuit::execute_on_tableau;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn no_noise_never_fails() {
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..200 {
            let r = run_bit_flip_trial(0.0, &mut rng);
            assert!(!r.logical_error());
            assert_eq!(r.syndrome, (false, false));
            assert_eq!(r.correction, None);
        }
    }

    #[test]
    fn x_basis_trials_see_z_errors_and_nothing_else() {
        let device = crate::default_device(5);
        let quiet = NoiseConfig::default();
        let burst = NoiseConfig { coherent_over_rotation_rad: 0.5, ..NoiseConfig::default() };
        let mut rng = StdRng::seed_from_u64(5);
        let mut failures = [0; 2];
        for _ in 0..500 {
            assert!(!run_bit_flip_x_basis_trial_with_noise(0.3, &device, &quiet, &mut rng).logical_error());
            failures[0] += usize::from(run_bit_flip_trial_with_noise(0.0, &device, &burst, &mut rng).logical_error());
            failures[1] += usize::from(run_bit_flip_x_basis_trial_with_noise(0.0, &device, &burst, &mut rng).logical_error());
        }
        assert!(failures[0] == 0 && failures[1] > 50, "{failures:?}");
    }

    #[test]
    fn a_leaked_qubit_stays_leaked_until_the_readout() {
        // Every data qubit leaks while encoding, so the readout is random.
        let device = crate::default_device(5);
        let noise = NoiseConfig { leakage_prob_per_gate: 1.0, ..NoiseConfig::default() };
        let mut rng = StdRng::seed_from_u64(6);
        let ones = (0..2000).filter(|_| run_bit_flip_trial_with_noise(0.0, &device, &noise, &mut rng).logical_bit_out).count();
        let wrong = (0..2000).filter(|_| run_bit_flip_trial_with_noise(0.0, &device, &noise, &mut rng).logical_error()).count();
        assert!((900..1100).contains(&ones) && (900..1100).contains(&wrong), "{ones} {wrong}");
    }

    type LeakyTrial<'a> = Box<dyn Fn(&DeviceProfile, &NoiseConfig, &mut StdRng) -> bool + 'a>;

    /// Failures without and with certain leakage recovery at every round.
    fn failures_without_and_with_resets(leakage: f64, trials: usize, trial: &LeakyTrial) -> (usize, usize) {
        let device = crate::default_device(17);
        let run = |reset| {
            let noise = NoiseConfig {
                leakage_prob_per_gate: leakage,
                leakage_reset_prob_per_round: reset,
                ..NoiseConfig::default()
            };
            let mut rng = StdRng::seed_from_u64(8);
            (0..trials).filter(|_| trial(&device, &noise, &mut rng)).count()
        };
        (run(0.0), run(1.0))
    }

    #[test]
    fn leakage_resets_help_every_code() {
        let ctx = SurfaceCodeContext::new(3);
        let uf = DecoderChoice::UnionFind;
        // Rates and trial counts at which the difference is about five standard deviations.
        let cases: Vec<(&str, f64, usize, LeakyTrial)> = vec![
            ("bit flip", 0.05, 16_000, Box::new(|d, n, r| run_bit_flip_trial_with_noise(0.0, d, n, r).logical_error())),
            ("phase flip", 0.05, 24_000, Box::new(|d, n, r| run_phase_flip_trial_with_noise(0.0, d, n, r).logical_error())),
            ("shor", 0.05, 24_000, Box::new(|d, n, r| run_shor_trial_with_noise(0.0, d, n, r).logical_error())),
            ("steane z", 0.01, 6_000, Box::new(|d, n, r| run_steane_trial_in_basis(CheckKind::Z, 0.0, d, n, r).logical_error())),
            ("steane x", 0.01, 6_000, Box::new(|d, n, r| run_steane_trial_in_basis(CheckKind::X, 0.0, d, n, r).logical_error())),
            ("bacon-shor, 10 rounds", 0.01, 2_500, Box::new(|d, n, r| run_bacon_shor_trial_multiround_with_noise(0.0, 10, d, n, r).logical_error())),
            ("surface, 10 rounds", 0.01, 1_500, Box::new(|d, n, r| run_surface_code_trial_multiround_with_noise(&ctx, 0.0, uf, 10, d, n, r).logical_error())),
        ];
        let mut weak = Vec::new();
        for (name, leakage, trials, trial) in &cases {
            let (without, with) = failures_without_and_with_resets(*leakage, *trials, trial);
            // Three standard deviations of the difference.
            let margin = 3.0 * ((without + with) as f64).sqrt();
            if without as f64 - with as f64 <= margin {
                weak.push(format!("{name}: {without} of {trials} fail without resets, {with} with"));
            }
        }
        assert!(weak.is_empty(), "{weak:#?}");
    }

    #[test]
    fn leakage_resets_make_little_difference_to_some_trials() {
        // A recovered qubit is in a random state. The bit-flip code cannot correct
        // the Z errors this means in the X basis, and in a single surface-code
        // round there is hardly any time for a leaked qubit to do more harm.
        let ctx = SurfaceCodeContext::new(3);
        let uf = DecoderChoice::UnionFind;
        let cases: Vec<(&str, f64, usize, LeakyTrial)> = vec![
            ("bit flip x", 0.05, 10_000, Box::new(|d, n, r| run_bit_flip_x_basis_trial_with_noise(0.0, d, n, r).logical_error())),
            ("surface z", 0.01, 3_000, Box::new(|d, n, r| run_surface_code_trial_in_basis(&ctx, CheckKind::Z, 0.0, uf, d, n, r).logical_error())),
            ("surface x", 0.01, 3_000, Box::new(|d, n, r| run_surface_code_trial_in_basis(&ctx, CheckKind::X, 0.0, uf, d, n, r).logical_error())),
        ];
        for (name, leakage, trials, trial) in &cases {
            let (without, with) = failures_without_and_with_resets(*leakage, *trials, trial);
            assert_ne!(without, with, "{name}: resets have no effect at all");
            let margin = 5.0 * ((without + with) as f64).sqrt();
            assert!((without as f64 - with as f64).abs() < margin, "{name}: {without} without resets, {with} with");
        }
    }

    #[test]
    fn trait_trials_mark_the_same_rounds_as_direct_ones() {
        let direct: LeakyTrial = Box::new(|d, n, r| run_shor_trial_with_noise(0.0, d, n, r).logical_error());
        let via_trait: LeakyTrial = Box::new(|d, n, r| run_logical_trial(&ShorCode, 0.0, d, n, r).logical_error());
        assert_eq!(
            failures_without_and_with_resets(0.05, 1000, &direct),
            failures_without_and_with_resets(0.05, 1000, &via_trait)
        );
    }

    #[test]
    fn a_trial_has_at_most_one_cosmic_ray_burst() {
        // Without couplings a burst is a single Z error, which the phase-flip
        // code always corrects. Two in one trial would sometimes be too many.
        let mut device = crate::default_device(5);
        device.connectivity.clear();
        let noise = NoiseConfig { cosmic_ray_rate_per_shot: 1.0, ..NoiseConfig::default() };
        let mut rng = StdRng::seed_from_u64(9);
        for _ in 0..500 {
            assert!(!run_phase_flip_trial_with_noise(0.0, &device, &noise, &mut rng).logical_error());
        }
        // The bit-flip code cannot correct Z errors: X-basis trials fail if the
        // burst strikes the syndrome or readout circuit (2 of 3; at the start of
        // the encoding it has no effect) on a data qubit (3 of 5).
        let trials = 6000;
        let failures = (0..trials)
            .filter(|_| run_bit_flip_x_basis_trial_with_noise(0.0, &device, &noise, &mut rng).logical_error())
            .count();
        let rate = failures as f64 / f64::from(trials);
        assert!((rate - 0.4).abs() < 0.04, "{rate}");
    }

    #[test]
    fn single_error_always_corrected() {
        let mut rng = StdRng::seed_from_u64(11);
        let device = crate::default_device(5);
        let noise = NoiseConfig::default();
        let decoder = MajorityVoteDecoder3;
        for err_qubit in 0..3 {
            for bit in [false, true] {
                let mut t = StabilizerTableau::new(5);
                let mut c = build_bit_flip_encode_circuit(bit, 0.0, &mut rng);
                c.x(err_qubit);
                execute_on_tableau(&c, &device, &noise, &mut t, &mut rng);

                let syn = last_outcomes(&execute_on_tableau(
                    &build_bit_flip_syndrome_circuit(),
                    &device,
                    &noise,
                    &mut t,
                    &mut rng,
                ));
                let corr = decoder.decode(syn[&3] == 1, syn[&4] == 1);
                let mut fin = build_bit_flip_correction_circuit(corr);
                for q in 0..3 {
                    fin.measure(q);
                }
                let out = last_outcomes(&execute_on_tableau(&fin, &device, &noise, &mut t, &mut rng));
                let ones = out[&0] + out[&1] + out[&2];
                assert_eq!(ones >= 2, bit, "failed on err_qubit={err_qubit}, bit={bit}");
            }
        }
    }

    #[test]
    fn low_noise_matches_analytic_curve() {
        let mut rng = StdRng::seed_from_u64(11);
        let p = 0.1;
        let trials = 20_000;
        let failures = (0..trials)
            .filter(|_| run_bit_flip_trial(p, &mut rng).logical_error())
            .count();
        let empirical = failures as f64 / trials as f64;
        let analytic = analytic_logical_error_rate(p);
        assert!(
            (empirical - analytic).abs() < 0.01,
            "empirical={empirical}, analytic={analytic}"
        );
    }

    #[test]
    fn full_noise_always_fails_or_matches_analytic() {
        let mut rng = StdRng::seed_from_u64(13);
        let p = 0.9;
        let trials = 20_000;
        let failures = (0..trials)
            .filter(|_| run_bit_flip_trial(p, &mut rng).logical_error())
            .count();
        let empirical = failures as f64 / trials as f64;
        let analytic = analytic_logical_error_rate(p);
        assert!(
            (empirical - analytic).abs() < 0.01,
            "empirical={empirical}, analytic={analytic}"
        );
    }
}
