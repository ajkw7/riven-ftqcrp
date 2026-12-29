//! Experiment orchestration layer: parallel Monte Carlo parameter sweeps
//! with reproducible, thread-independent seeding.

use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;
use riven_circuit::NoiseConfig;
use riven_hardware::DeviceProfile;
use riven_decoders::{BpOsdDecoder, Decoder, NeuralDecoder, TensorNetworkDecoder, TrainOptions};
use riven_qec::surface::CheckKind;
use riven_qec::{
    code_capacity_trial, CssCircuitTrial, CssCode, PauliNoise,
    analytic_logical_error_rate, run_bit_flip_trial, run_bit_flip_trial_with_noise,
    run_bit_flip_x_basis_trial_with_noise,
    run_phase_flip_trial_with_noise, run_shor_trial_with_noise, run_steane_trial_in_basis,
    run_surface_code_trial_in_basis, run_surface_code_trial_multiround_in_basis,
    DecoderChoice, SurfaceCodeContext,
};
use riven_syndrome::CircuitNoise;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct SweepPoint {
    pub physical_error_rate: f64,
    pub trials: usize,
    pub logical_failures: usize,
    pub logical_error_rate: f64,
    pub analytic_logical_error_rate: f64,
}

/// Runs a Monte Carlo sweep for the 3-qubit bit-flip repetition code: for
/// each physical error probability in `physical_error_rates`, runs
/// `trials_per_point` independent trials and records the empirical logical
/// failure rate. Points are evaluated in parallel (rayon); each point's RNG
/// is derived deterministically from `seed`, so results are reproducible
/// regardless of thread scheduling or core count.
pub fn run_bit_flip_threshold_sweep(
    physical_error_rates: &[f64],
    trials_per_point: usize,
    seed: u64,
) -> Vec<SweepPoint> {
    assert!(trials_per_point > 0, "trials_per_point must be > 0");
    physical_error_rates
        .par_iter()
        .enumerate()
        .map(|(idx, &p)| {
            let point_seed = seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut rng = StdRng::seed_from_u64(point_seed);
            let failures = (0..trials_per_point)
                .filter(|_| run_bit_flip_trial(p, &mut rng).logical_error())
                .count();
            SweepPoint {
                physical_error_rate: p,
                trials: trials_per_point,
                logical_failures: failures,
                logical_error_rate: failures as f64 / trials_per_point as f64,
                analytic_logical_error_rate: analytic_logical_error_rate(p),
            }
        })
        .collect()
}

/// Code and decoder configuration for a generic sweep.
#[derive(Debug, Clone)]
pub enum CodeKind {
    BitFlipRepetition,
    PhaseFlipRepetition,
    Shor9,
    Steane7,
    Surface {
        distance: usize,
        decoder: DecoderChoice,
    },
}

impl CodeKind {
    pub fn label(&self) -> String {
        match self {
            CodeKind::BitFlipRepetition => "bit_flip_repetition".to_string(),
            CodeKind::PhaseFlipRepetition => "phase_flip_repetition".to_string(),
            CodeKind::Shor9 => "shor_9".to_string(),
            CodeKind::Steane7 => "steane_7".to_string(),
            CodeKind::Surface { distance, decoder } => format!("surface_d{distance}_{decoder:?}"),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct GenericSweepPoint {
    pub code: String,
    pub physical_error_rate: f64,
    pub trials: usize,
    pub logical_failures: usize,
    pub logical_error_rate: f64,
    /// Only populated for codes with a known closed-form (the two
    /// repetition codes); Shor and the surface code have no simple
    /// analytic formula, so this is `None` for them.
    pub analytic_logical_error_rate: Option<f64>,
    /// Trials in which union-find did some of the decoding that
    /// `DecoderChoice::BeliefPropagation` was asked for; `None` for other decoders.
    pub union_find_trials: Option<usize>,
}

fn required_qubits(code: &CodeKind) -> usize {
    match code {
        CodeKind::BitFlipRepetition | CodeKind::PhaseFlipRepetition => 5,
        CodeKind::Shor9 => 17,
        CodeKind::Steane7 => 13,
        CodeKind::Surface { distance, .. } => distance * distance + (distance * distance - 1),
    }
}

/// Runs a Monte Carlo sweep for any code in `CodeKind`.
pub fn run_code_sweep(
    code: &CodeKind,
    physical_error_rates: &[f64],
    trials_per_point: usize,
    seed: u64,
) -> Vec<GenericSweepPoint> {
    let device = riven_qec::default_device(required_qubits(code));
    let noise = NoiseConfig::default();
    run_code_sweep_with_noise(code, physical_error_rates, trials_per_point, seed, &device, &noise)
}

/// Hardware/noise-aware sweep for any code in `CodeKind`. `device` must have at
/// least as many qubits as the code requires (5 for repetition, 13 for Steane-7,
/// 17 for Shor-9, `2 * distance^2 - 1` for the surface code).
pub fn run_code_sweep_with_noise(
    code: &CodeKind,
    physical_error_rates: &[f64],
    trials_per_point: usize,
    seed: u64,
    device: &DeviceProfile,
    noise: &NoiseConfig,
) -> Vec<GenericSweepPoint> {
    run_code_sweep_in_basis(code, CheckKind::Z, physical_error_rates, trials_per_point, seed, device, noise)
}

/// As `run_code_sweep_with_noise`, for a logical bit stored in `basis`. Z errors
/// on the data only show up with `CheckKind::X`, which exists for the bit-flip,
/// Steane and surface codes.
pub fn run_code_sweep_in_basis(
    code: &CodeKind,
    basis: CheckKind,
    physical_error_rates: &[f64],
    trials_per_point: usize,
    seed: u64,
    device: &DeviceProfile,
    noise: &NoiseConfig,
) -> Vec<GenericSweepPoint> {
    assert!(trials_per_point > 0, "trials_per_point must be > 0");
    let x_basis = basis == CheckKind::X;
    assert!(
        !x_basis || matches!(code, CodeKind::BitFlipRepetition | CodeKind::Steane7 | CodeKind::Surface { .. }),
        "X-basis trials exist only for the bit-flip, Steane and surface codes"
    );
    let label = code.label() + if x_basis { "_x_basis" } else { "" };
    let needed = required_qubits(code);
    assert!(
        device.num_qubits >= needed,
        "device has {} qubits, {} needs {needed}",
        device.num_qubits,
        code.label()
    );
    let surface_ctx = match code {
        CodeKind::Surface { distance, .. } => Some(SurfaceCodeContext::new(*distance)),
        _ => None,
    };

    physical_error_rates
        .par_iter()
        .enumerate()
        .map(|(idx, &p)| {
            let point_seed = seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut rng = StdRng::seed_from_u64(point_seed);
            let mut union_find_trials = None;

            let (failures, analytic) = match code {
                CodeKind::BitFlipRepetition if x_basis => {
                    let f = (0..trials_per_point)
                        .filter(|_| {
                            run_bit_flip_x_basis_trial_with_noise(p, device, noise, &mut rng)
                                .logical_error()
                        })
                        .count();
                    (f, None)
                }
                CodeKind::BitFlipRepetition => {
                    let f = (0..trials_per_point)
                        .filter(|_| {
                            run_bit_flip_trial_with_noise(p, device, noise, &mut rng)
                                .logical_error()
                        })
                        .count();
                    (f, Some(analytic_logical_error_rate(p)))
                }
                CodeKind::PhaseFlipRepetition => {
                    let f = (0..trials_per_point)
                        .filter(|_| {
                            run_phase_flip_trial_with_noise(p, device, noise, &mut rng)
                                .logical_error()
                        })
                        .count();
                    (
                        f,
                        Some(riven_qec::phase_flip::analytic_logical_error_rate(p)),
                    )
                }
                CodeKind::Shor9 => {
                    let f = (0..trials_per_point)
                        .filter(|_| {
                            run_shor_trial_with_noise(p, device, noise, &mut rng).logical_error()
                        })
                        .count();
                    (f, None)
                }
                CodeKind::Steane7 => {
                    let f = (0..trials_per_point)
                        .filter(|_| {
                            run_steane_trial_in_basis(basis, p, device, noise, &mut rng).logical_error()
                        })
                        .count();
                    (f, None)
                }
                CodeKind::Surface { decoder, .. } => {
                    let ctx = surface_ctx.as_ref().expect("surface context initialized");
                    let mut fallbacks = 0;
                    let f = (0..trials_per_point)
                        .filter(|_| {
                            let trial = run_surface_code_trial_in_basis(
                                ctx, basis, p, *decoder, device, noise, &mut rng,
                            );
                            fallbacks += usize::from(trial.union_find_fallback);
                            trial.logical_error()
                        })
                        .count();
                    if *decoder == DecoderChoice::BeliefPropagation {
                        union_find_trials = Some(fallbacks);
                    }
                    (f, None)
                }
            };

            GenericSweepPoint {
                code: label.clone(),
                physical_error_rate: p,
                trials: trials_per_point,
                logical_failures: failures,
                logical_error_rate: failures as f64 / trials_per_point as f64,
                analytic_logical_error_rate: analytic,
                union_find_trials,
            }
        })
        .collect()
}

/// Sweeps physical error rate across multiple surface-code distances.
pub fn run_surface_distance_sweep(
    distances: &[usize],
    physical_error_rates: &[f64],
    trials_per_point: usize,
    decoder: DecoderChoice,
    seed: u64,
) -> Vec<GenericSweepPoint> {
    assert!(trials_per_point > 0, "trials_per_point must be > 0");
    distances
        .iter()
        .flat_map(|&d| {
            let code = CodeKind::Surface {
                distance: d,
                decoder,
            };
            let distance_seed = seed ^ (d as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
            run_code_sweep(&code, physical_error_rates, trials_per_point, distance_seed)
        })
        .collect()
}

/// Sweeps physical error rate for a multi-round surface-code trial.
pub fn run_surface_multiround_sweep(
    distance: usize,
    decoder: DecoderChoice,
    rounds: usize,
    physical_error_rates: &[f64],
    trials_per_point: usize,
    seed: u64,
) -> Vec<GenericSweepPoint> {
    let ctx = SurfaceCodeContext::new(distance);
    let noise = NoiseConfig::default();
    run_surface_multiround_sweep_with_noise(
        distance,
        decoder,
        rounds,
        physical_error_rates,
        trials_per_point,
        seed,
        &ctx.device,
        &noise,
    )
}

/// Hardware/noise-aware multi-round surface-code sweep.
#[allow(clippy::too_many_arguments)]
pub fn run_surface_multiround_sweep_with_noise(
    distance: usize,
    decoder: DecoderChoice,
    rounds: usize,
    physical_error_rates: &[f64],
    trials_per_point: usize,
    seed: u64,
    device: &DeviceProfile,
    noise: &NoiseConfig,
) -> Vec<GenericSweepPoint> {
    run_surface_multiround_sweep_in_basis(
        distance,
        CheckKind::Z,
        decoder,
        rounds,
        physical_error_rates,
        trials_per_point,
        seed,
        device,
        noise,
    )
}

/// As `run_surface_multiround_sweep_with_noise`, for a logical bit stored in `basis`.
#[allow(clippy::too_many_arguments)]
pub fn run_surface_multiround_sweep_in_basis(
    distance: usize,
    basis: CheckKind,
    decoder: DecoderChoice,
    rounds: usize,
    physical_error_rates: &[f64],
    trials_per_point: usize,
    seed: u64,
    device: &DeviceProfile,
    noise: &NoiseConfig,
) -> Vec<GenericSweepPoint> {
    assert!(rounds >= 1, "rounds must be >= 1");
    assert!(trials_per_point > 0, "trials_per_point must be > 0");
    let ctx = SurfaceCodeContext::new(distance);
    assert!(
        device.num_qubits >= ctx.lattice.total_qubits(),
        "device has {} qubits, distance-{distance} surface code needs {}",
        device.num_qubits,
        ctx.lattice.total_qubits()
    );
    // Belief propagation only decodes single rounds.
    let decoder_label = match decoder {
        DecoderChoice::BeliefPropagation => "BeliefPropagationAsUnionFind".to_string(),
        other => format!("{other:?}"),
    };
    let suffix = if basis == CheckKind::X { "_x_basis" } else { "" };
    let label = format!("surface_d{distance}_{decoder_label}_r{rounds}{suffix}");

    physical_error_rates
        .par_iter()
        .enumerate()
        .map(|(idx, &p)| {
            let point_seed = seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut rng = StdRng::seed_from_u64(point_seed);
            let failures = (0..trials_per_point)
                .filter(|_| {
                    run_surface_code_trial_multiround_in_basis(
                        &ctx, basis, p, decoder, rounds, device, noise, &mut rng,
                    )
                    .logical_error()
                })
                .count();
            GenericSweepPoint {
                code: label.clone(),
                physical_error_rate: p,
                trials: trials_per_point,
                logical_failures: failures,
                logical_error_rate: failures as f64 / trials_per_point as f64,
                analytic_logical_error_rate: None,
                union_find_trials: (decoder == DecoderChoice::BeliefPropagation).then_some(trials_per_point),
            }
        })
        .collect()
}

/// Memory of any CSS code under circuit-level noise, decoded with BP+OSD: the
/// encoded qubits are held for `rounds` rounds of noisy syndrome extraction (see
/// [`CssCode::extraction_steps`]). Each of `points` is a rate to report and the
/// noise to simulate for it. A failure is a flip of any logical qubit.
pub fn run_css_circuit_sweep(
    code: &CssCode,
    rounds: usize,
    points: &[(f64, CircuitNoise)],
    trials_per_point: usize,
    seed: u64,
) -> Vec<GenericSweepPoint> {
    assert!(trials_per_point > 0, "trials_per_point must be > 0");
    const CHUNK: usize = 256;
    points
        .par_iter()
        .enumerate()
        .map(|(idx, (p, noise))| {
            let point_seed = seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let trial = CssCircuitTrial::new(code, rounds, noise);
            let failures = (0..trials_per_point.div_ceil(CHUNK))
                .into_par_iter()
                .map(|chunk| {
                    let mut rng = StdRng::seed_from_u64(point_seed ^ (chunk as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
                    (0..CHUNK.min(trials_per_point - chunk * CHUNK)).filter(|_| trial.run(&mut rng)).count()
                })
                .sum::<usize>();
            GenericSweepPoint {
                code: format!("{}_circuit_r{rounds}", code.name),
                physical_error_rate: *p,
                trials: trials_per_point,
                logical_failures: failures,
                logical_error_rate: failures as f64 / trials_per_point as f64,
                analytic_logical_error_rate: None,
                union_find_trials: None,
            }
        })
        .collect()
}

/// Decoders for general CSS codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CssDecoder {
    BpOsd,
    TensorNetwork,
    Neural,
}

/// Code-capacity sweep (perfect syndromes) of any CSS code under Pauli noise with
/// bias `eta = p_z / (p_x + p_y)`; `eta = 0.5` is depolarizing. A failure is a
/// flip of any logical qubit. Decoders are rebuilt for every error rate.
pub fn run_css_sweep(
    code: &CssCode,
    decoder: CssDecoder,
    eta: f64,
    physical_error_rates: &[f64],
    trials_per_point: usize,
    seed: u64,
) -> Vec<GenericSweepPoint> {
    assert!(trials_per_point > 0, "trials_per_point must be > 0");
    physical_error_rates
        .par_iter()
        .enumerate()
        .map(|(idx, &p)| {
            let point_seed = seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let noise = PauliNoise::biased(p, eta);
            let (px, pz) = code.frame_rates(&noise);
            let build = |kind, rates: Vec<f64>| -> Box<dyn Decoder + Send + Sync> {
                let problem = code.problem(kind);
                match decoder {
                    CssDecoder::BpOsd => Box::new(BpOsdDecoder::with_rates(problem, rates, 30)),
                    CssDecoder::TensorNetwork => {
                        Box::new(TensorNetworkDecoder::new(problem, rates.iter().map(|r| r.clamp(1e-9, 0.499)).collect(), 16))
                    }
                    CssDecoder::Neural => {
                        let rates: Vec<f64> = rates.iter().map(|r| r.clamp(1e-6, 0.499)).collect();
                        Box::new(NeuralDecoder::train_with_rates(problem, &rates, TrainOptions::default()))
                    }
                }
            };
            let (dx, dz) = (build(CheckKind::Z, px), build(CheckKind::X, pz));
            let failures = (0..trials_per_point.div_ceil(256))
                .into_par_iter()
                .map(|chunk| {
                    let mut rng = StdRng::seed_from_u64(point_seed ^ (chunk as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
                    (0..256.min(trials_per_point - chunk * 256))
                        .filter(|_| code_capacity_trial(code, &noise, &*dx, &*dz, &mut rng))
                        .count()
                })
                .sum::<usize>();
            GenericSweepPoint {
                code: format!("{}_{decoder:?}", code.name),
                physical_error_rate: p,
                trials: trials_per_point,
                logical_failures: failures,
                logical_error_rate: failures as f64 / trials_per_point as f64,
                analytic_logical_error_rate: None,
                union_find_trials: None,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    #[test]
    fn sweep_is_reproducible_across_runs() {
        let ps = [0.01, 0.05, 0.1, 0.2];
        let a = run_bit_flip_threshold_sweep(&ps, 5_000, 42);
        let b = run_bit_flip_threshold_sweep(&ps, 5_000, 42);
        for (pa, pb) in a.iter().zip(b.iter()) {
            assert_eq!(pa.logical_failures, pb.logical_failures);
        }
    }

    #[test]
    fn sweep_tracks_analytic_curve() {
        let ps = [0.02, 0.1, 0.3];
        let points = run_bit_flip_threshold_sweep(&ps, 20_000, 99);
        for pt in &points {
            assert!(
                (pt.logical_error_rate - pt.analytic_logical_error_rate).abs() < 0.01,
                "p={}: empirical={} analytic={}",
                pt.physical_error_rate,
                pt.logical_error_rate,
                pt.analytic_logical_error_rate
            );
        }
    }

    #[test]
    fn css_decoders_know_the_rate_of_each_qubit() {
        // Under pure Z noise, half the qubits of the XZZX code only have X
        // errors and the other half only Z errors. A decoder that expects the
        // same rate everywhere fails several times as often (0.04 at d = 5).
        let code = CssCode::xzzx(5);
        let points = run_css_sweep(&code, CssDecoder::BpOsd, f64::INFINITY, &[0.1], 20_000, 3);
        assert!(points[0].logical_error_rate < 0.02, "{}", points[0].logical_error_rate);
        let code = CssCode::xzzx(3);
        let rate = |decoder| run_css_sweep(&code, decoder, f64::INFINITY, &[0.1], 20_000, 3)[0].logical_error_rate;
        let (neural, exact) = (rate(CssDecoder::Neural), rate(CssDecoder::TensorNetwork));
        assert!(neural < 1.15 * exact, "neural {neural}, exact {exact}");
    }

    #[test]
    fn generic_sweep_covers_every_code_kind_without_panicking() {
        let ps = [0.05];
        for code in [
            CodeKind::BitFlipRepetition,
            CodeKind::PhaseFlipRepetition,
            CodeKind::Shor9,
            CodeKind::Steane7,
            CodeKind::Surface {
                distance: 3,
                decoder: DecoderChoice::UnionFind,
            },
        ] {
            let points = run_code_sweep(&code, &ps, 200, 7);
            assert_eq!(points.len(), 1);
            assert!(points[0].logical_error_rate <= 1.0);
        }
    }

    #[test]
    fn noise_aware_sweep_matches_default_at_zero_noise() {
        let ps = [0.05];
        let device = riven_qec::default_device(5);
        let noise = NoiseConfig::default();
        let with_noise =
            run_code_sweep_with_noise(&CodeKind::BitFlipRepetition, &ps, 300, 55, &device, &noise);
        let plain = run_code_sweep(&CodeKind::BitFlipRepetition, &ps, 300, 55);
        assert_eq!(with_noise[0].code, plain[0].code);
        assert!(with_noise[0].logical_error_rate <= 1.0);
    }

    #[test]
    fn heavy_idle_decay_measurably_increases_logical_error_rate() {
        let ps = [0.0];
        let mut device = riven_qec::default_device(5);
        device.t1_us = 0.001;
        device.t2_us = 0.001;
        let quiet = NoiseConfig::default();
        let noisy = NoiseConfig {
            idle_decay: true,
            ..NoiseConfig::default()
        };

        let quiet_rate =
            run_code_sweep_with_noise(&CodeKind::BitFlipRepetition, &ps, 2000, 60, &device, &quiet)
                [0]
            .logical_error_rate;
        let noisy_rate =
            run_code_sweep_with_noise(&CodeKind::BitFlipRepetition, &ps, 2000, 60, &device, &noisy)
                [0]
            .logical_error_rate;
        assert!(noisy_rate > quiet_rate, "expected idle decay to raise the logical error rate: quiet={quiet_rate}, noisy={noisy_rate}");
    }

    #[test]
    fn x_basis_sweeps_show_coherent_errors() {
        let noise = NoiseConfig { coherent_over_rotation_rad: 0.5, ..NoiseConfig::default() };
        let surface = CodeKind::Surface { distance: 3, decoder: DecoderChoice::Mwpm };
        for code in [CodeKind::BitFlipRepetition, CodeKind::Steane7, surface] {
            let device = riven_qec::default_device(required_qubits(&code));
            let run = |basis| run_code_sweep_in_basis(&code, basis, &[0.0], 400, 3, &device, &noise).remove(0);
            let (z, x) = (run(CheckKind::Z), run(CheckKind::X));
            assert_eq!(z.logical_failures, 0);
            assert!(x.logical_error_rate > 0.05 && x.code.ends_with("_x_basis"), "{x:?}");
        }
    }

    #[test]
    fn surface_distance_sweep_produces_one_series_per_distance() {
        let points =
            run_surface_distance_sweep(&[3, 5], &[0.01, 0.02], 300, DecoderChoice::UnionFind, 11);
        assert_eq!(points.len(), 4);
        assert!(points.iter().any(|p| p.code.contains("surface_d3")));
        assert!(points.iter().any(|p| p.code.contains("surface_d5")));
    }

    #[test]
    fn surface_multiround_sweep_runs_cleanly() {
        let points =
            run_surface_multiround_sweep(3, DecoderChoice::UnionFind, 3, &[0.0, 0.02], 50, 21);
        assert_eq!(points.len(), 2);
        assert_eq!(points[0].logical_error_rate, 0.0);
        assert!(points[0].code.ends_with("_r3"));
    }

    #[test]
    fn sweeps_report_when_union_find_replaces_belief_propagation() {
        let bp = DecoderChoice::BeliefPropagation;
        let sweep = |decoder| run_code_sweep(&CodeKind::Surface { distance: 3, decoder }, &[0.0, 0.08], 200, 5);
        assert_eq!(sweep(bp)[0].union_find_trials, Some(0));
        assert!((1..200).contains(&sweep(bp)[1].union_find_trials.unwrap()));
        assert_eq!(sweep(DecoderChoice::Mwpm)[1].union_find_trials, None);
        // Multi-round trials never run belief propagation.
        let many = |decoder| run_surface_multiround_sweep(3, decoder, 2, &[0.05], 200, 5).remove(0);
        let (asked, real) = (many(bp), many(DecoderChoice::UnionFind));
        assert_eq!(asked.logical_failures, real.logical_failures);
        assert_eq!((asked.union_find_trials, real.union_find_trials), (Some(200), None));
        assert_eq!(asked.code, "surface_d3_BeliefPropagationAsUnionFind_r2");
    }

    /// The same numbers are pinned in `python/tests/test_logical.py` and
    /// `python/tests/test_experiments.py`, so the bindings must agree with this API.
    #[test]
    fn seeded_results_shared_with_the_python_tests() {
        let device = DeviceProfile::superconducting_transmon(17, 1);
        let noise = NoiseConfig { coherent_over_rotation_rad: 0.1, readout_errors: true, ..NoiseConfig::default() };
        let run = |basis| {
            run_surface_multiround_sweep_in_basis(3, basis, DecoderChoice::Mwpm, 2, &[0.02, 0.05], 400, 7, &device, &noise)
        };
        let count = |points: Vec<GenericSweepPoint>| points.iter().map(|p| p.logical_failures).collect::<Vec<_>>();
        let x = run(CheckKind::X);
        assert_eq!(x[0].code, "surface_d3_Mwpm_r2_x_basis");
        assert_eq!((count(run(CheckKind::Z)), count(x)), (vec![11, 40], vec![24, 65]));
        let points = [0.005, 0.02].map(|p| (p, CircuitNoise::uniform(p)));
        assert_eq!(count(run_css_circuit_sweep(&CssCode::toric(3), 2, &points, 600, 5)), vec![74, 482]);
    }

    /// Failure rate of a distance-3, two-round Z-basis trial without a tableau:
    /// flips with probability `p` on data before each round and on every
    /// measurement outcome, tracked as plain bits. With equal rates all edges of
    /// the matching graph weigh the same, as in the trial's own decoder.
    fn two_rounds_by_hand(p: f64, shots: usize) -> f64 {
        let lattice = riven_qec::SurfaceCodeLattice::new(3);
        let checks: Vec<_> = lattice.checks.iter().filter(|c| c.kind == CheckKind::Z).collect();
        let graphs = [2, 3].map(|rounds| lattice.space_time_decoding_graph(CheckKind::Z, rounds));
        let parity = |bits: &[bool], support: &[usize]| support.iter().fold(false, |a, &q| a ^ bits[q]);
        let decode = |history: &[Vec<bool>]| {
            let (graph, nodes) = &graphs[history.len() - 2];
            let fired = |t: usize, c: usize| history[t][c] ^ (t > 0 && history[t - 1][c]);
            let events = (0..history.len()).flat_map(|t| (0..checks.len()).map(move |c| (t, c)));
            let mut defects: Vec<usize> = events.filter(|&(t, c)| fired(t, c)).map(|(t, c)| nodes[&(t, checks[c].ancilla)]).collect();
            defects.sort_unstable();
            graph.mwpm_decode_with_pairs(&defects).0
        };
        let mut rng = StdRng::seed_from_u64(1);
        let failures = (0..shots).filter(|_| {
            let mut data = vec![false; 9];
            let mut history: Vec<Vec<bool>> = Vec::new();
            for _ in 0..2 {
                data.iter_mut().for_each(|b| *b ^= rng.gen_bool(p));
                history.push(checks.iter().map(|c| parity(&data, &c.data_qubits) ^ rng.gen_bool(p)).collect());
            }
            data.iter_mut().for_each(|b| *b ^= rng.gen_bool(p));
            let last: Vec<bool> = checks.iter().map(|c| parity(&data, &c.data_qubits)).collect();
            // The readout only counts as another round if it contradicts the last one.
            if last != history[1] {
                history.push(last);
            }
            for q in decode(&history) {
                data[q] ^= true;
            }
            parity(&data, &lattice.logical_z)
        });
        failures.count() as f64 / shots as f64
    }

    #[test]
    fn multiround_sweeps_agree_with_independent_simulations() {
        use riven_logical::spacetime::{failure_rate, memory};
        let mut device = DeviceProfile::superconducting_transmon(17, 1);
        let (p, n, shots) = (0.02, 4000, 60_000);
        let perfect = failure_rate(&memory(3, 2, p, 0.0)[1..], shots, 1);
        for (readout_errors, misread, want) in [(false, p, perfect), (true, 0.0, perfect), (true, p, two_rounds_by_hand(p, shots))] {
            let noise = NoiseConfig { readout_errors, ..NoiseConfig::default() };
            device.measurement_fidelity = 1.0 - misread;
            let sigma = (want * (1.0 - want) * (1.0 / n as f64 + 1.0 / shots as f64)).sqrt();
            for basis in [CheckKind::X, CheckKind::Z] {
                let r = run_surface_multiround_sweep_in_basis(3, basis, DecoderChoice::Mwpm, 2, &[p], n, 9, &device, &noise);
                let got = r[0].logical_error_rate;
                assert!((got - want).abs() < 5.0 * sigma, "readout errors {readout_errors}, misread {misread}, {basis:?}: {got} {want}");
            }
        }
    }

    #[test]
    fn css_circuit_sweeps_suppress_errors() {
        let points = [0.0, 0.001, 0.02].map(|p| (p, CircuitNoise::uniform(p)));
        let r = run_css_circuit_sweep(&CssCode::rotated_surface(3), 3, &points, 1000, 1);
        assert_eq!((r[0].code.as_str(), r[0].logical_failures), ("surface_d3_circuit_r3", 0));
        assert!(r[1].logical_error_rate < 0.01 && r[2].logical_error_rate > 0.1, "{r:?}");
    }

    #[test]
    fn css_sweeps_are_reproducible_and_suppress_errors() {
        for (code, decoder) in [
            (CssCode::toric(3), CssDecoder::BpOsd),
            (CssCode::color_666(3), CssDecoder::TensorNetwork),
            (CssCode::xzzx(3), CssDecoder::Neural),
        ] {
            let run = || run_css_sweep(&code, decoder, 0.5, &[0.0, 0.02, 0.15], 1000, 4);
            let a = run();
            assert_eq!(a.iter().map(|p| p.logical_failures).collect::<Vec<_>>(), run().iter().map(|p| p.logical_failures).collect::<Vec<_>>());
            assert_eq!(a[0].logical_failures, 0, "{}", code.name);
            assert!(a[1].logical_error_rate < 0.02 && a[2].logical_error_rate > 3.0 * a[1].logical_error_rate, "{a:?}");
        }
    }
}
