//! A code-agnostic `LogicalQubit` abstraction capturing the
//! `[prep rounds] -> encode -> (syndrome-extract -> correct)* -> readout`
//! trial lifecycle, plus `run_logical_trial` to drive any implementor.

use std::collections::HashMap;

use rand::{Rng, SeedableRng};
use riven_circuit::{execute_in_shot, last_outcomes, Circuit, Instruction, NoiseConfig, ShotState};
use riven_hardware::DeviceProfile;
use riven_stabilizer::StabilizerTableau;

use crate::surface::{CheckKind, DecoderChoice, SurfaceCodeContext};
use crate::{bacon_shor, shor, steane, surface};

/// A logical qubit's full trial shape, decoupled from any specific code.
pub trait LogicalQubit {
    fn num_qubits(&self) -> usize;

    /// Rounds of syndrome-extract-and-correct run *before* `logical_bit_in`
    /// is encoded (e.g. the surface code's ground-state prep). Most codes
    /// need none.
    fn prep_rounds(&self) -> usize {
        0
    }

    /// Builds the encode circuit, including any per-qubit noise injection
    /// decided via `rng` at build time (the physical-error-rate `p` axis).
    fn build_encode_circuit(&self, logical_bit_in: bool, p: f64, rng: &mut impl Rng) -> Circuit;

    /// How many syndrome-extract-then-correct rounds run *after* encoding
    /// (repetition codes: 1; Shor: 2, inner then outer).
    fn correction_rounds(&self) -> usize;

    fn build_syndrome_circuit(&self, round: usize) -> Circuit;

    /// Whether `round` begins a pass over the stabilizers, and so gets a
    /// `SyndromeRound` marker. Codes that split a pass over two correction
    /// rounds answer `true` for the first only.
    fn starts_pass(&self, _round: usize) -> bool {
        true
    }

    /// Decodes `round`'s syndrome outcomes and builds the resulting
    /// correction circuit.
    fn build_correction_circuit(&self, round: usize, outcomes: &HashMap<usize, u8>) -> Circuit;

    fn build_readout_circuit(&self) -> Circuit;

    fn decode_readout(&self, outcomes: &HashMap<usize, u8>) -> bool;
}

/// Builds one fixed, deterministic circuit spanning every phase (prep
/// rounds, encode with `logical_bit_in=true`, correction rounds, readout)
/// for diagram/introspection purposes -- not an actual trial (no RNG-driven
/// noise decisions beyond `p`, and correction-round outcomes are all-zero
/// since a real syndrome doesn't exist without running the circuit). This
/// shows the circuit's fixed *structure*; in a real trial, a correction
/// round's gates are chosen conditionally on the qubits measured that
/// round, not baked into a static diagram.
pub fn representative_circuit(code: &impl LogicalQubit, p: f64) -> Circuit {
    let mut combined = Circuit::new(code.num_qubits());
    let mut round = 0;
    for _ in 0..code.prep_rounds() {
        append_representative_round(code, &mut combined, round);
        round += 1;
    }

    let mut rng = rand::rngs::StdRng::seed_from_u64(0);
    let encode = code.build_encode_circuit(true, p, &mut rng);
    combined.instructions.extend(encode.instructions);

    for _ in 0..code.correction_rounds() {
        append_representative_round(code, &mut combined, round);
        round += 1;
    }

    let readout = code.build_readout_circuit();
    combined.instructions.extend(readout.instructions);
    combined
}

fn append_representative_round(code: &impl LogicalQubit, combined: &mut Circuit, round: usize) {
    let syndrome = code.build_syndrome_circuit(round);
    let zero_outcomes: HashMap<usize, u8> = syndrome
        .instructions
        .iter()
        .filter_map(|i| match i {
            Instruction::Measure { qubit } => Some((*qubit, 0u8)),
            _ => None,
        })
        .collect();
    combined.instructions.extend(syndrome.instructions.clone());
    let correction = code.build_correction_circuit(round, &zero_outcomes);
    combined.instructions.extend(correction.instructions);
}

#[derive(Debug, Clone, Copy)]
pub struct LogicalTrialResult {
    pub logical_bit_in: bool,
    pub logical_bit_out: bool,
}

impl LogicalTrialResult {
    pub fn logical_error(&self) -> bool {
        self.logical_bit_in != self.logical_bit_out
    }
}

fn run_syndrome_and_correct_round(
    code: &impl LogicalQubit,
    round: usize,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    shot: &mut ShotState,
    t: &mut StabilizerTableau,
    rng: &mut impl Rng,
) {
    let mut syndrome = code.build_syndrome_circuit(round);
    if code.starts_pass(round) {
        syndrome = syndrome.starting_round(round);
    }
    let outcomes = last_outcomes(&execute_in_shot(&syndrome, device, noise, shot, t, rng));
    let correction = code.build_correction_circuit(round, &outcomes);
    execute_in_shot(&correction, device, noise, shot, t, rng);
}

/// Runs one trial of any `LogicalQubit`: `prep_rounds()` rounds of
/// syndrome-extract-and-correct, encode, `correction_rounds()` more such
/// rounds, then readout -- every phase a `Circuit` run through
/// `execute_in_shot`, so `device`/`noise` apply throughout exactly as
/// they do for each code's own `run_*_trial_with_noise`.
pub fn run_logical_trial(
    code: &impl LogicalQubit,
    p: f64,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    rng: &mut impl Rng,
) -> LogicalTrialResult {
    assert!((0.0..=1.0).contains(&p), "p must be in [0,1]");
    let mut t = StabilizerTableau::new(code.num_qubits());
    let rounds = code.prep_rounds() + code.correction_rounds();
    let mut shot = ShotState::for_trial(code.num_qubits(), 2 + 2 * rounds);

    let mut round = 0;
    for _ in 0..code.prep_rounds() {
        run_syndrome_and_correct_round(code, round, device, noise, &mut shot, &mut t, rng);
        round += 1;
    }

    let logical_bit_in = rng.gen_bool(0.5);
    let encode = code.build_encode_circuit(logical_bit_in, p, rng);
    execute_in_shot(&encode, device, noise, &mut shot, &mut t, rng);

    for _ in 0..code.correction_rounds() {
        run_syndrome_and_correct_round(code, round, device, noise, &mut shot, &mut t, rng);
        round += 1;
    }

    let readout = code.build_readout_circuit();
    let readout_outcomes = last_outcomes(&execute_in_shot(&readout, device, noise, &mut shot, &mut t, rng));
    let logical_bit_out = code.decode_readout(&readout_outcomes);
    shot.assert_complete();

    LogicalTrialResult {
        logical_bit_in,
        logical_bit_out,
    }
}

/// 3-qubit bit-flip repetition code, expressed as a `LogicalQubit`.
/// Qubit layout matches `run_bit_flip_trial` exactly: 0-2 data, 3-4
/// syndrome ancillas.
pub struct BitFlipCode;

impl LogicalQubit for BitFlipCode {
    fn num_qubits(&self) -> usize {
        5
    }

    fn build_encode_circuit(&self, logical_bit_in: bool, p: f64, rng: &mut impl Rng) -> Circuit {
        crate::build_bit_flip_encode_circuit(logical_bit_in, p, rng)
    }

    fn correction_rounds(&self) -> usize {
        1
    }

    fn build_syndrome_circuit(&self, _round: usize) -> Circuit {
        crate::build_bit_flip_syndrome_circuit()
    }

    fn build_correction_circuit(&self, _round: usize, outcomes: &HashMap<usize, u8>) -> Circuit {
        crate::build_bit_flip_correction_circuit(crate::decode_bit_flip_syndrome(outcomes))
    }

    fn build_readout_circuit(&self) -> Circuit {
        crate::build_bit_flip_readout_circuit(None)
    }

    fn decode_readout(&self, outcomes: &HashMap<usize, u8>) -> bool {
        crate::decode_bit_flip_readout(outcomes)
    }
}

/// 3-qubit phase-flip repetition code, expressed as a `LogicalQubit`.
/// Qubit layout matches `run_phase_flip_trial` exactly.
pub struct PhaseFlipCode;

impl LogicalQubit for PhaseFlipCode {
    fn num_qubits(&self) -> usize {
        5
    }

    fn build_encode_circuit(&self, logical_bit_in: bool, p: f64, rng: &mut impl Rng) -> Circuit {
        crate::phase_flip::build_encode_circuit(logical_bit_in, p, rng)
    }

    fn correction_rounds(&self) -> usize {
        1
    }

    fn build_syndrome_circuit(&self, _round: usize) -> Circuit {
        crate::phase_flip::build_syndrome_circuit()
    }

    fn build_correction_circuit(&self, _round: usize, outcomes: &HashMap<usize, u8>) -> Circuit {
        crate::phase_flip::build_correction_circuit(crate::phase_flip::decode_syndrome(outcomes))
    }

    fn build_readout_circuit(&self) -> Circuit {
        crate::phase_flip::build_readout_circuit(None)
    }

    fn decode_readout(&self, outcomes: &HashMap<usize, u8>) -> bool {
        crate::phase_flip::decode_readout(outcomes)
    }
}

/// Bacon-Shor \[\[9,1,3\]\] subsystem code, expressed as a `LogicalQubit`.
/// Round 0 measures horizontal Z-gauges and applies X correction; round 1
/// measures vertical X-gauges and applies Z correction.
pub struct BaconShorCode;

impl LogicalQubit for BaconShorCode {
    fn num_qubits(&self) -> usize {
        bacon_shor::TOTAL_QUBITS
    }

    fn build_encode_circuit(&self, logical_bit_in: bool, p: f64, rng: &mut impl Rng) -> Circuit {
        bacon_shor::build_encode_circuit(logical_bit_in, p, rng)
    }

    fn correction_rounds(&self) -> usize {
        2
    }

    fn build_syndrome_circuit(&self, round: usize) -> Circuit {
        match round {
            0 => bacon_shor::build_z_gauge_round(),
            1 => bacon_shor::build_x_gauge_round(),
            other => panic!("BaconShorCode has 2 correction rounds, got round {other}"),
        }
    }

    fn starts_pass(&self, round: usize) -> bool {
        round == 0
    }

    fn build_correction_circuit(&self, round: usize, outcomes: &HashMap<usize, u8>) -> Circuit {
        match round {
            0 => bacon_shor::build_z_correction_from_outcomes(outcomes),
            1 => bacon_shor::build_x_correction_from_outcomes(outcomes),
            other => panic!("BaconShorCode has 2 correction rounds, got round {other}"),
        }
    }

    fn build_readout_circuit(&self) -> Circuit {
        bacon_shor::build_readout_circuit()
    }

    fn decode_readout(&self, outcomes: &HashMap<usize, u8>) -> bool {
        bacon_shor::decode_readout(outcomes)
    }
}

/// Shor's \[\[9,1,3\]\] code, expressed as a `LogicalQubit`. Round 0 is the
/// inner (per-block bit-flip) correction, round 1 the outer (phase-flip)
/// correction -- reuses `shor`'s own `pub(crate)` circuit builders.
pub struct ShorCode;

impl LogicalQubit for ShorCode {
    fn num_qubits(&self) -> usize {
        17
    }

    fn build_encode_circuit(&self, logical_bit_in: bool, p: f64, rng: &mut impl Rng) -> Circuit {
        shor::build_encode_and_noise_circuit(logical_bit_in, p, rng)
    }

    fn correction_rounds(&self) -> usize {
        2
    }

    fn build_syndrome_circuit(&self, round: usize) -> Circuit {
        match round {
            0 => shor::build_inner_syndrome_circuit(),
            1 => shor::build_outer_syndrome_circuit(),
            other => panic!("ShorCode has 2 correction rounds, got round {other}"),
        }
    }

    fn starts_pass(&self, round: usize) -> bool {
        round == 0
    }

    fn build_correction_circuit(&self, round: usize, outcomes: &HashMap<usize, u8>) -> Circuit {
        match round {
            0 => shor::build_inner_correction_circuit(&shor::decode_inner(outcomes).1),
            1 => shor::build_outer_correction_circuit(shor::decode_outer(outcomes).1),
            other => panic!("ShorCode has 2 correction rounds, got round {other}"),
        }
    }

    fn build_readout_circuit(&self) -> Circuit {
        shor::build_readout_circuit()
    }

    fn decode_readout(&self, outcomes: &HashMap<usize, u8>) -> bool {
        shor::decode_readout(outcomes)
    }
}

/// Steane's \[\[7,1,3\]\] code, expressed as a `LogicalQubit`. Round 0 is
/// the state-prep round (X-check measurement, Z-correction, forcing
/// |0>^7 into |0_L>); round 1 measures both check types and applies both
/// corrections in one combined circuit -- reuses `steane`'s own
/// `pub(crate)` circuit builders.
pub struct SteaneCode;

impl LogicalQubit for SteaneCode {
    fn num_qubits(&self) -> usize {
        13
    }

    fn prep_rounds(&self) -> usize {
        1
    }

    fn build_encode_circuit(&self, logical_bit_in: bool, p: f64, rng: &mut impl Rng) -> Circuit {
        steane::build_logical_flip_and_noise_circuit(CheckKind::Z, logical_bit_in, p, rng)
    }

    fn correction_rounds(&self) -> usize {
        1
    }

    fn build_syndrome_circuit(&self, round: usize) -> Circuit {
        match round {
            0 => steane::build_prep_syndrome_circuit(CheckKind::Z),
            1 => steane::build_syndrome_circuit(),
            other => {
                panic!("SteaneCode has 1 prep round and 1 correction round, got round {other}")
            }
        }
    }

    fn build_correction_circuit(&self, round: usize, outcomes: &HashMap<usize, u8>) -> Circuit {
        match round {
            0 => {
                let x_syndrome = steane::read_x_syndrome(outcomes);
                steane::build_z_correction_circuit(steane::decode_hamming(x_syndrome))
            }
            1 => {
                let x_syndrome = steane::read_x_syndrome(outcomes);
                let z_syndrome = steane::read_z_syndrome(outcomes);
                let z_correction = steane::decode_hamming(x_syndrome);
                let x_correction = steane::decode_hamming(z_syndrome);
                steane::build_full_correction_circuit(x_correction, z_correction)
            }
            other => {
                panic!("SteaneCode has 1 prep round and 1 correction round, got round {other}")
            }
        }
    }

    fn build_readout_circuit(&self) -> Circuit {
        steane::build_readout_circuit(CheckKind::Z)
    }

    fn decode_readout(&self, outcomes: &HashMap<usize, u8>) -> bool {
        steane::decode_readout(outcomes)
    }
}

/// The distance-`d` rotated surface code, expressed as a `LogicalQubit`.
pub struct SurfaceCode<'a> {
    pub ctx: &'a SurfaceCodeContext,
    pub decoder: DecoderChoice,
}

impl LogicalQubit for SurfaceCode<'_> {
    fn num_qubits(&self) -> usize {
        self.ctx.lattice.total_qubits()
    }

    fn prep_rounds(&self) -> usize {
        1
    }

    fn build_encode_circuit(&self, logical_bit_in: bool, p: f64, rng: &mut impl Rng) -> Circuit {
        surface::build_logical_flip_and_noise_circuit(
            &self.ctx.lattice,
            CheckKind::Z,
            logical_bit_in,
            p,
            rng,
        )
    }

    fn correction_rounds(&self) -> usize {
        1
    }

    fn build_syndrome_circuit(&self, _round: usize) -> Circuit {
        surface::build_syndrome_circuit(&self.ctx.lattice)
    }

    fn build_correction_circuit(&self, round: usize, outcomes: &HashMap<usize, u8>) -> Circuit {
        let x_syndrome = surface::syndrome_from_outcomes(&self.ctx.lattice, CheckKind::X, outcomes);
        let z_syndrome = surface::syndrome_from_outcomes(&self.ctx.lattice, CheckKind::Z, outcomes);
        let correction_from_x = surface::decode_correction(
            &self.ctx.x_graph,
            &self.ctx.x_map,
            &self.ctx.x_node_to_ancilla,
            &self.ctx.x_check_matrix,
            &self.ctx.x_check_order,
            &x_syndrome,
            0.05,
            self.decoder,
        );
        let mut correction_from_z = surface::decode_correction(
            &self.ctx.z_graph,
            &self.ctx.z_map,
            &self.ctx.z_node_to_ancilla,
            &self.ctx.z_check_matrix,
            &self.ctx.z_check_order,
            &z_syndrome,
            0.05,
            self.decoder,
        );
        if round == 0 {
            // State prep from |0...0>: the Z checks are known, see `surface::prepare`.
            correction_from_z.clear();
        }
        surface::build_correction_circuit(
            self.ctx.lattice.total_qubits(),
            &correction_from_x,
            &correction_from_z,
        )
    }

    fn build_readout_circuit(&self) -> Circuit {
        surface::build_readout_circuit(&self.ctx.lattice, CheckKind::Z)
    }

    fn decode_readout(&self, outcomes: &HashMap<usize, u8>) -> bool {
        surface::decode_corrected_readout(self.ctx, outcomes, 0.05, self.decoder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{analytic_logical_error_rate, phase_flip};
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn bit_flip_via_trait_matches_analytic_curve() {
        let device = crate::default_device(5);
        let noise = NoiseConfig::default();
        let mut rng = StdRng::seed_from_u64(51);
        let p = 0.1;
        let trials = 20_000;
        let failures = (0..trials)
            .filter(|_| {
                run_logical_trial(&BitFlipCode, p, &device, &noise, &mut rng).logical_error()
            })
            .count();
        let empirical = failures as f64 / trials as f64;
        let analytic = analytic_logical_error_rate(p);
        assert!(
            (empirical - analytic).abs() < 0.01,
            "empirical={empirical}, analytic={analytic}"
        );
    }

    #[test]
    fn phase_flip_via_trait_matches_analytic_curve() {
        let device = crate::default_device(5);
        let noise = NoiseConfig::default();
        let mut rng = StdRng::seed_from_u64(52);
        let p = 0.15;
        let trials = 20_000;
        let failures = (0..trials)
            .filter(|_| {
                run_logical_trial(&PhaseFlipCode, p, &device, &noise, &mut rng).logical_error()
            })
            .count();
        let empirical = failures as f64 / trials as f64;
        let analytic = phase_flip::analytic_logical_error_rate(p);
        assert!(
            (empirical - analytic).abs() < 0.01,
            "empirical={empirical}, analytic={analytic}"
        );
    }

    #[test]
    fn no_noise_never_fails_for_either_code() {
        let device = crate::default_device(5);
        let noise = NoiseConfig::default();
        let mut rng = StdRng::seed_from_u64(53);
        for _ in 0..200 {
            assert!(
                !run_logical_trial(&BitFlipCode, 0.0, &device, &noise, &mut rng).logical_error()
            );
            assert!(
                !run_logical_trial(&PhaseFlipCode, 0.0, &device, &noise, &mut rng).logical_error()
            );
        }
    }

    #[test]
    fn shor_via_trait_no_noise_never_fails() {
        let device = crate::default_device(17);
        let noise = NoiseConfig::default();
        let mut rng = StdRng::seed_from_u64(54);
        for _ in 0..100 {
            assert!(!run_logical_trial(&ShorCode, 0.0, &device, &noise, &mut rng).logical_error());
        }
    }

    #[test]
    fn shor_via_trait_suppresses_errors_at_low_p() {
        let device = crate::default_device(17);
        let noise = NoiseConfig::default();
        let mut rng = StdRng::seed_from_u64(55);
        let p = 0.02;
        let trials = 4_000;
        let failures = (0..trials)
            .filter(|_| run_logical_trial(&ShorCode, p, &device, &noise, &mut rng).logical_error())
            .count();
        let empirical = failures as f64 / trials as f64;
        assert!(
            empirical < p,
            "expected QEC to suppress errors: empirical={empirical}, physical p={p}"
        );
    }

    #[test]
    fn representative_circuit_is_deterministic_and_nonempty() {
        for _ in 0..5 {
            let a = representative_circuit(&SteaneCode, 0.0);
            let b = representative_circuit(&SteaneCode, 0.0);
            assert_eq!(a.instructions.len(), b.instructions.len());
            assert!(!a.instructions.is_empty());
            assert_eq!(a.num_qubits, 13);
        }
    }

    #[test]
    fn representative_circuit_covers_every_code() {
        assert!(!representative_circuit(&BitFlipCode, 0.0)
            .instructions
            .is_empty());
        assert!(!representative_circuit(&PhaseFlipCode, 0.0)
            .instructions
            .is_empty());
        assert!(!representative_circuit(&ShorCode, 0.0)
            .instructions
            .is_empty());
        assert!(!representative_circuit(&SteaneCode, 0.0)
            .instructions
            .is_empty());
        let ctx = crate::SurfaceCodeContext::new(3);
        let surface = SurfaceCode {
            ctx: &ctx,
            decoder: DecoderChoice::Mwpm,
        };
        assert!(!representative_circuit(&surface, 0.0)
            .instructions
            .is_empty());
    }

    #[test]
    fn steane_via_trait_no_noise_never_fails() {
        let device = crate::default_device(13);
        let noise = NoiseConfig::default();
        let mut rng = StdRng::seed_from_u64(59);
        for _ in 0..100 {
            assert!(
                !run_logical_trial(&SteaneCode, 0.0, &device, &noise, &mut rng).logical_error()
            );
        }
    }

    #[test]
    fn steane_via_trait_matches_direct_trial_statistically() {
        let device = crate::default_device(13);
        let noise = NoiseConfig::default();
        let p = 0.02;
        let trials = 4_000;

        let mut rng_trait = StdRng::seed_from_u64(60);
        let via_trait = (0..trials)
            .filter(|_| {
                run_logical_trial(&SteaneCode, p, &device, &noise, &mut rng_trait).logical_error()
            })
            .count();
        let mut rng_direct = StdRng::seed_from_u64(61);
        let direct = (0..trials)
            .filter(|_| crate::steane::run_steane_trial(p, &mut rng_direct).logical_error())
            .count();

        let rate_trait = via_trait as f64 / trials as f64;
        let rate_direct = direct as f64 / trials as f64;
        assert!(
            (rate_trait - rate_direct).abs() < 0.03,
            "trait={rate_trait}, direct={rate_direct}"
        );
    }

    #[test]
    fn surface_via_trait_no_noise_never_fails() {
        let ctx = crate::SurfaceCodeContext::new(3);
        let code = SurfaceCode {
            ctx: &ctx,
            decoder: DecoderChoice::Mwpm,
        };
        let device = crate::default_device(ctx.lattice.total_qubits());
        let noise = NoiseConfig::default();
        let mut rng = StdRng::seed_from_u64(56);
        for _ in 0..100 {
            assert!(!run_logical_trial(&code, 0.0, &device, &noise, &mut rng).logical_error());
        }
    }

    #[test]
    fn surface_via_trait_matches_direct_trial_statistically() {
        let ctx = crate::SurfaceCodeContext::new(3);
        let code = SurfaceCode {
            ctx: &ctx,
            decoder: DecoderChoice::Mwpm,
        };
        let device = crate::default_device(ctx.lattice.total_qubits());
        let noise = NoiseConfig::default();
        let p = 0.02;
        let trials = 4_000;

        let mut rng_trait = StdRng::seed_from_u64(57);
        let via_trait = (0..trials)
            .filter(|_| {
                run_logical_trial(&code, p, &device, &noise, &mut rng_trait).logical_error()
            })
            .count();
        let mut rng_direct = StdRng::seed_from_u64(58);
        let direct = (0..trials)
            .filter(|_| {
                surface::run_surface_code_trial(&ctx, p, DecoderChoice::Mwpm, &mut rng_direct)
                    .logical_error()
            })
            .count();

        let rate_trait = via_trait as f64 / trials as f64;
        let rate_direct = direct as f64 / trials as f64;
        assert!(
            (rate_trait - rate_direct).abs() < 0.03,
            "trait={rate_trait}, direct={rate_direct}"
        );
    }
}
