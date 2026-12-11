//! Quantum error correction codes built on the stabilizer tableau backend:
//! 3-qubit bit-flip and phase-flip repetition codes, Shor's 9-qubit code,
//! Steane's [[7,1,3]] CSS code, and a distance-d rotated surface code.

use rand::Rng;
use riven_circuit::{execute_on_tableau, last_outcomes, Circuit, NoiseConfig};
use riven_decoders::MajorityVoteDecoder3;
use riven_hardware::DeviceProfile;
use riven_stabilizer::StabilizerTableau;

pub mod logical_qubit;
pub mod phase_flip;
pub mod shor;
pub mod steane;
pub mod surface;

pub use logical_qubit::{
    run_logical_trial, BitFlipCode, LogicalQubit, LogicalTrialResult, PhaseFlipCode, ShorCode,
    SteaneCode, SurfaceCode,
};

pub fn default_device(num_qubits: usize) -> DeviceProfile {
    DeviceProfile::superconducting_transmon(1, num_qubits)
}

pub use phase_flip::{run_phase_flip_trial, run_phase_flip_trial_with_noise, PhaseFlipTrialResult};
pub use shor::{run_shor_trial, run_shor_trial_with_noise, ShorTrialResult};
pub use steane::{run_steane_trial, run_steane_trial_with_noise, SteaneTrialResult};
pub use surface::{
    run_surface_code_trial, run_surface_code_trial_multiround,
    run_surface_code_trial_multiround_with_noise, run_surface_code_trial_with_noise, CheckKind,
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
/// is read out via majority vote of the three data qubits.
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

    let encode = build_bit_flip_encode_circuit(logical_bit_in, p, rng);
    execute_on_tableau(&encode, device, noise, &mut t, rng);

    let outcomes = last_outcomes(&execute_on_tableau(
        &build_bit_flip_syndrome_circuit(),
        device,
        noise,
        &mut t,
        rng,
    ));
    let s01 = outcomes[&3] == 1;
    let s12 = outcomes[&4] == 1;
    let correction = decode_bit_flip_syndrome(&outcomes);

    let readout = build_bit_flip_readout_circuit(correction);
    let outcomes = last_outcomes(&execute_on_tableau(&readout, device, noise, &mut t, rng));
    let logical_bit_out = decode_bit_flip_readout(&outcomes);

    TrialResult {
        logical_bit_in,
        logical_bit_out,
        syndrome: (s01, s12),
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
