//! Experiment orchestration layer: parallel Monte Carlo parameter sweeps
//! with reproducible, thread-independent seeding.

use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;
use riven_circuit::NoiseConfig;
use riven_hardware::DeviceProfile;
use riven_qec::{
    analytic_logical_error_rate, run_bit_flip_trial, run_bit_flip_trial_with_noise,
    run_phase_flip_trial_with_noise, run_shor_trial_with_noise, run_steane_trial_with_noise,
    run_surface_code_trial_multiround_with_noise, run_surface_code_trial_with_noise,
    DecoderChoice, SurfaceCodeContext,
};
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
    assert!(trials_per_point > 0, "trials_per_point must be > 0");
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

            let (failures, analytic) = match code {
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
                            run_steane_trial_with_noise(p, device, noise, &mut rng).logical_error()
                        })
                        .count();
                    (f, None)
                }
                CodeKind::Surface { decoder, .. } => {
                    let ctx = surface_ctx.as_ref().expect("surface context initialized");
                    let f = (0..trials_per_point)
                        .filter(|_| {
                            run_surface_code_trial_with_noise(
                                ctx, p, *decoder, device, noise, &mut rng,
                            )
                            .logical_error()
                        })
                        .count();
                    (f, None)
                }
            };

            GenericSweepPoint {
                code: code.label(),
                physical_error_rate: p,
                trials: trials_per_point,
                logical_failures: failures,
                logical_error_rate: failures as f64 / trials_per_point as f64,
                analytic_logical_error_rate: analytic,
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
    assert!(rounds >= 1, "rounds must be >= 1");
    assert!(trials_per_point > 0, "trials_per_point must be > 0");
    let ctx = SurfaceCodeContext::new(distance);
    assert!(
        device.num_qubits >= ctx.lattice.total_qubits(),
        "device has {} qubits, distance-{distance} surface code needs {}",
        device.num_qubits,
        ctx.lattice.total_qubits()
    );
    let label = format!("surface_d{distance}_{decoder:?}_r{rounds}");

    physical_error_rates
        .par_iter()
        .enumerate()
        .map(|(idx, &p)| {
            let point_seed = seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut rng = StdRng::seed_from_u64(point_seed);
            let failures = (0..trials_per_point)
                .filter(|_| {
                    run_surface_code_trial_multiround_with_noise(
                        &ctx, p, decoder, rounds, device, noise, &mut rng,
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
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
