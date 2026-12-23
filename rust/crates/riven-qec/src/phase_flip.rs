//! 3-qubit phase-flip repetition code: the bit-flip code's dual under
//! Hadamard conjugation. Logical basis states are |+++> and |--->; a Z
//! error on any one data qubit is detected via X-basis parity checks
//! (X0X1, X1X2) and corrected by majority vote, exactly mirroring the
//! bit-flip code's Z-basis parity checks.

use std::collections::HashMap;

use rand::Rng;
use riven_circuit::{execute_in_shot, last_outcomes, Circuit, NoiseConfig, ShotState};
use riven_decoders::MajorityVoteDecoder3;
use riven_hardware::DeviceProfile;
use riven_stabilizer::StabilizerTableau;

#[derive(Debug, Clone, Copy)]
pub struct PhaseFlipTrialResult {
    pub logical_bit_in: bool,
    pub logical_bit_out: bool,
    pub syndrome: (bool, bool),
    pub correction: Option<usize>,
}

impl PhaseFlipTrialResult {
    pub fn logical_error(&self) -> bool {
        self.logical_bit_in != self.logical_bit_out
    }
}

fn append_x_parity(circuit: &mut Circuit, anc: usize, a: usize, b: usize) {
    circuit.h(anc).cnot(anc, a).cnot(anc, b).h(anc).measure(anc);
}

/// Layout matches the bit-flip code's, in the X basis. Shared by
/// `run_phase_flip_trial_with_noise` and `logical_qubit::PhaseFlipCode` so
/// the two entry points can't drift apart.
pub(crate) fn build_encode_circuit(logical_bit_in: bool, p: f64, rng: &mut impl Rng) -> Circuit {
    let mut c = Circuit::new(5);
    c.h(0).h(1).h(2);
    if logical_bit_in {
        c.z(0).z(1).z(2);
    }
    for q in 0..3 {
        if rng.gen_bool(p) {
            c.z(q);
        }
    }
    c
}

pub(crate) fn build_syndrome_circuit() -> Circuit {
    let mut c = Circuit::new(5);
    append_x_parity(&mut c, 3, 0, 1);
    append_x_parity(&mut c, 4, 1, 2);
    c
}

pub(crate) fn decode_syndrome(outcomes: &HashMap<usize, u8>) -> Option<usize> {
    let s01 = outcomes[&3] == 1;
    let s12 = outcomes[&4] == 1;
    MajorityVoteDecoder3.decode(s01, s12)
}

pub(crate) fn build_correction_circuit(correction: Option<usize>) -> Circuit {
    let mut c = Circuit::new(5);
    if let Some(q) = correction {
        c.z(q);
    }
    c
}

pub(crate) fn build_readout_circuit(correction: Option<usize>) -> Circuit {
    let mut c = build_correction_circuit(correction);
    c.h(0).h(1).h(2).measure(0).measure(1).measure(2);
    c
}

pub(crate) fn decode_readout(outcomes: &HashMap<usize, u8>) -> bool {
    outcomes[&0] + outcomes[&1] + outcomes[&2] >= 2
}

pub fn run_phase_flip_trial(p: f64, rng: &mut impl Rng) -> PhaseFlipTrialResult {
    let device = crate::default_device(5);
    let noise = NoiseConfig::default();
    run_phase_flip_trial_with_noise(p, &device, &noise, rng)
}

pub fn run_phase_flip_trial_with_noise(
    p: f64,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    rng: &mut impl Rng,
) -> PhaseFlipTrialResult {
    assert!((0.0..=1.0).contains(&p), "p must be in [0,1]");
    let logical_bit_in = rng.gen_bool(0.5);
    let mut t = StabilizerTableau::new(5);
    let mut shot = ShotState::for_trial(5, 3);

    let encode = build_encode_circuit(logical_bit_in, p, rng);
    execute_in_shot(&encode, device, noise, &mut shot, &mut t, rng);

    let outcomes = last_outcomes(&execute_in_shot(
        &build_syndrome_circuit().starting_round(0),
        device,
        noise,
        &mut shot,
        &mut t,
        rng,
    ));
    let s01 = outcomes[&3] == 1;
    let s12 = outcomes[&4] == 1;
    let correction = decode_syndrome(&outcomes);

    let readout = build_readout_circuit(correction);
    let outcomes = last_outcomes(&execute_in_shot(&readout, device, noise, &mut shot, &mut t, rng));
    let logical_bit_out = decode_readout(&outcomes);
    shot.assert_complete();

    PhaseFlipTrialResult {
        logical_bit_in,
        logical_bit_out,
        syndrome: (s01, s12),
        correction,
    }
}

/// Identical combinatorics to the bit-flip code's closed form: the code
/// fails exactly when 2 or 3 of the 3 qubits suffer a Z error.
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
        let mut rng = StdRng::seed_from_u64(21);
        for _ in 0..200 {
            let r = run_phase_flip_trial(0.0, &mut rng);
            assert!(!r.logical_error());
            assert_eq!(r.syndrome, (false, false));
        }
    }

    #[test]
    fn matches_analytic_curve_at_moderate_p() {
        let mut rng = StdRng::seed_from_u64(22);
        let p = 0.15;
        let trials = 20_000;
        let failures = (0..trials)
            .filter(|_| run_phase_flip_trial(p, &mut rng).logical_error())
            .count();
        let empirical = failures as f64 / trials as f64;
        let analytic = analytic_logical_error_rate(p);
        assert!(
            (empirical - analytic).abs() < 0.01,
            "empirical={empirical}, analytic={analytic}"
        );
    }
}
