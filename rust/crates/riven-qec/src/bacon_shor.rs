//! Bacon-Shor \[\[9,1,3\]\] subsystem code with Aliferis-Cross interleaved
//! multi-round gauge tracking.
//!
//! Layout: 9 data qubits arranged on a 3x3 grid (`q(r, c) = 3 * r + c`),
//! plus 6 shared ancilla qubits (`9..15`, total 15 qubits).
//!
//! - Horizontal Z-gauges: `gZ(r, c) = Z_{r,c} Z_{r,c+1}` for `r in 0..3, c in 0..2`.
//!   Stabilizer products across rows commute with all X- and Z-gauges:
//!   `S_Z0 = gZ(0,0) gZ(1,0) gZ(2,0) = Z_col0 Z_col1`,
//!   `S_Z1 = gZ(0,1) gZ(1,1) gZ(2,1) = Z_col1 Z_col2`.
//! - Vertical X-gauges: `gX(r, c) = X_{r,c} X_{r+1,c}` for `r in 0..2, c in 0..3`.
//!   Stabilizer products across columns commute with all X- and Z-gauges:
//!   `S_X0 = gX(0,0) gX(0,1) gX(0,2) = X_row0 X_row1`,
//!   `S_X1 = gX(1,0) gX(1,1) gX(1,2) = X_row1 X_row2`.
//! - Logical operators: `Z_L = Z_0 Z_3 Z_6` (column 0), `X_L = X_0 X_1 X_2` (row 0).

use std::collections::HashMap;

use rand::Rng;
use riven_circuit::{execute_in_shot, last_outcomes, Circuit, NoiseConfig, ShotState};
use riven_decoders::MajorityVoteDecoder3;
use riven_hardware::DeviceProfile;
use riven_stabilizer::StabilizerTableau;
use riven_syndrome::SyndromeTimeline;

pub const NUM_DATA_QUBITS: usize = 9;
pub const NUM_ANCILLA_QUBITS: usize = 6;
pub const TOTAL_QUBITS: usize = NUM_DATA_QUBITS + NUM_ANCILLA_QUBITS;

#[inline]
pub fn data_qubit(row: usize, col: usize) -> usize {
    debug_assert!(row < 3 && col < 3);
    3 * row + col
}

/// Outcome of a single- or multi-round Bacon-Shor \[\[9,1,3\]\] trial.
#[derive(Debug, Clone)]
pub struct BaconShorTrialResult {
    pub logical_bit_in: bool,
    pub logical_bit_out: bool,
    pub x_syndromes: Vec<(bool, bool)>,
    pub z_syndromes: Vec<(bool, bool)>,
    pub z_gauge_rounds: Vec<[bool; 6]>,
    pub x_gauge_rounds: Vec<[bool; 6]>,
    pub z_detection_events: usize,
    pub x_detection_events: usize,
    pub measurement_blips: usize,
}

impl BaconShorTrialResult {
    pub fn logical_error(&self) -> bool {
        self.logical_bit_in != self.logical_bit_out
    }
}

/// Encodes `|0_L>` (or `|1_L>` when `logical_bit_in` is true) on the 3x3 grid
/// in a `+1` eigenstate of `S_Z0`, `S_Z1`, `S_X0`, `S_X1`, and all vertical
/// X-gauges, then injects independent depolarizing data errors with rate `p`.
pub(crate) fn build_encode_circuit(
    logical_bit_in: bool,
    p: f64,
    rng: &mut impl Rng,
) -> Circuit {
    let mut c = Circuit::new(TOTAL_QUBITS);
    for col in 0..3 {
        let q0 = data_qubit(0, col);
        let q1 = data_qubit(1, col);
        let q2 = data_qubit(2, col);
        c.h(q0).h(q1).cnot(q0, q2).cnot(q1, q2);
    }
    if logical_bit_in {
        for col in 0..3 {
            c.x(data_qubit(0, col));
        }
    }
    inject_depolarizing(&mut c, p, rng);
    c
}

fn inject_depolarizing(c: &mut Circuit, p: f64, rng: &mut impl Rng) {
    if p <= 0.0 {
        return;
    }
    for q in 0..NUM_DATA_QUBITS {
        if rng.gen_bool(p) {
            match rng.gen_range(0..3u8) {
                0 => {
                    c.x(q);
                }
                1 => {
                    c.z(q);
                }
                _ => {
                    c.y(q);
                }
            }
        }
    }
}

/// Measures all 6 horizontal Z-gauges `Z_{r,0}Z_{r,1}`, `Z_{r,1}Z_{r,2}`
/// into ancillas `9..15`.
pub(crate) fn build_z_gauge_round() -> Circuit {
    let mut c = Circuit::new(TOTAL_QUBITS);
    for r in 0..3 {
        let a0 = NUM_DATA_QUBITS + 2 * r;
        let a1 = a0 + 1;
        c.reset(a0)
            .cnot(data_qubit(r, 0), a0)
            .cnot(data_qubit(r, 1), a0)
            .measure(a0);
        c.reset(a1)
            .cnot(data_qubit(r, 1), a1)
            .cnot(data_qubit(r, 2), a1)
            .measure(a1);
    }
    c
}

/// Measures all 6 vertical X-gauges `X_{0,c}X_{1,c}`, `X_{1,c}X_{2,c}`
/// into ancillas `9..15`.
pub(crate) fn build_x_gauge_round() -> Circuit {
    let mut c = Circuit::new(TOTAL_QUBITS);
    for col in 0..3 {
        let a0 = NUM_DATA_QUBITS + 2 * col;
        let a1 = a0 + 1;
        c.reset(a0)
            .h(a0)
            .cnot(a0, data_qubit(0, col))
            .cnot(a0, data_qubit(1, col))
            .h(a0)
            .measure(a0);
        c.reset(a1)
            .h(a1)
            .cnot(a1, data_qubit(1, col))
            .cnot(a1, data_qubit(2, col))
            .h(a1)
            .measure(a1);
    }
    c
}

pub(crate) fn extract_gauges(outcomes: &HashMap<usize, u8>) -> [bool; 6] {
    let mut g = [false; 6];
    for (i, slot) in g.iter_mut().enumerate() {
        *slot = outcomes.get(&(NUM_DATA_QUBITS + i)).copied().unwrap_or(0) == 1;
    }
    g
}

/// Reconstructs the 2 commuting Z-stabilizers `(S_Z0, S_Z1)` from the 6
/// horizontal Z-gauge outcomes.
pub fn reconstruct_z_stabilizers(gauges: &[bool; 6]) -> (bool, bool) {
    let s0 = gauges[0] ^ gauges[2] ^ gauges[4];
    let s1 = gauges[1] ^ gauges[3] ^ gauges[5];
    (s0, s1)
}

/// Reconstructs the 2 commuting X-stabilizers `(S_X0, S_X1)` from the 6
/// vertical X-gauge outcomes.
pub fn reconstruct_x_stabilizers(gauges: &[bool; 6]) -> (bool, bool) {
    let s0 = gauges[0] ^ gauges[2] ^ gauges[4];
    let s1 = gauges[1] ^ gauges[3] ^ gauges[5];
    (s0, s1)
}

pub(crate) fn build_z_correction_from_outcomes(outcomes: &HashMap<usize, u8>) -> Circuit {
    let g = extract_gauges(outcomes);
    let (s0, s1) = reconstruct_z_stabilizers(&g);
    let mut c = Circuit::new(TOTAL_QUBITS);
    if let Some(col) = MajorityVoteDecoder3.decode(s0, s1) {
        c.x(data_qubit(0, col));
    }
    c
}

pub(crate) fn build_x_correction_from_outcomes(outcomes: &HashMap<usize, u8>) -> Circuit {
    let g = extract_gauges(outcomes);
    let (s0, s1) = reconstruct_x_stabilizers(&g);
    let mut c = Circuit::new(TOTAL_QUBITS);
    if let Some(row) = MajorityVoteDecoder3.decode(s0, s1) {
        c.z(data_qubit(row, 0));
    }
    c
}

pub(crate) fn build_readout_circuit() -> Circuit {
    let mut c = Circuit::new(TOTAL_QUBITS);
    for q in 0..NUM_DATA_QUBITS {
        c.measure(q);
    }
    c
}

pub(crate) fn decode_readout(outcomes: &HashMap<usize, u8>) -> bool {
    let mut col_parities = 0usize;
    for col in 0..3 {
        let parity = (0..3)
            .map(|r| outcomes.get(&data_qubit(r, col)).copied().unwrap_or(0))
            .fold(0u8, |acc, b| acc ^ b);
        if parity == 1 {
            col_parities += 1;
        }
    }
    col_parities >= 2
}

/// Majority-filtered stabilizer estimate from a `SyndromeTimeline`:
/// takes the majority vote over the last 3 rounds when at least 3 rounds
/// exist, suppressing transient single-round measurement blips.
fn filtered_final_syndrome(timeline: &SyndromeTimeline) -> (bool, bool) {
    let n = timeline.num_rounds();
    if n == 0 {
        return (false, false);
    }
    if n < 3 {
        let last = timeline.round(n - 1);
        let s0 = last.and_then(|r| r.get(&0)).copied().unwrap_or(false);
        let s1 = last.and_then(|r| r.get(&1)).copied().unwrap_or(false);
        return (s0, s1);
    }
    let mut c0 = 0usize;
    let mut c1 = 0usize;
    for i in (n - 3)..n {
        if timeline.round(i).and_then(|r| r.get(&0)).copied().unwrap_or(false) {
            c0 += 1;
        }
        if timeline.round(i).and_then(|r| r.get(&1)).copied().unwrap_or(false) {
            c1 += 1;
        }
    }
    (c0 >= 2, c1 >= 2)
}

fn count_detection_events(timeline: &SyndromeTimeline) -> usize {
    timeline.detection_events().iter().map(HashMap::len).sum()
}

/// Runs one single-cycle trial of Bacon-Shor \[\[9,1,3\]\] under independent
/// depolarizing data noise with probability `p`.
pub fn run_bacon_shor_trial(p: f64, rng: &mut impl Rng) -> BaconShorTrialResult {
    let device = crate::default_device(TOTAL_QUBITS);
    let noise = NoiseConfig::default();
    run_bacon_shor_trial_multiround_with_noise(p, 1, &device, &noise, rng)
}

pub fn run_bacon_shor_trial_with_noise(
    p: f64,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    rng: &mut impl Rng,
) -> BaconShorTrialResult {
    run_bacon_shor_trial_multiround_with_noise(p, 1, device, noise, rng)
}

/// Runs an interleaved multi-round Bacon-Shor \[\[9,1,3\]\] trial using
/// Aliferis-Cross gauge tracking across `rounds` alternating Z/X cycles.
pub fn run_bacon_shor_trial_multiround(
    p: f64,
    rounds: usize,
    rng: &mut impl Rng,
) -> BaconShorTrialResult {
    let device = crate::default_device(TOTAL_QUBITS);
    let noise = NoiseConfig::default();
    run_bacon_shor_trial_multiround_with_noise(p, rounds, &device, &noise, rng)
}

pub fn run_bacon_shor_trial_multiround_with_noise(
    p: f64,
    rounds: usize,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    rng: &mut impl Rng,
) -> BaconShorTrialResult {
    assert!((0.0..=1.0).contains(&p), "p must be in [0,1]");
    assert!(rounds >= 1, "rounds must be >= 1");

    let logical_bit_in = rng.gen_bool(0.5);
    let mut t = StabilizerTableau::new(TOTAL_QUBITS);
    // Encoding, two gauge circuits per round, correction and readout, plus the
    // data noise between rounds.
    let noise_circuits = if p > 0.0 { rounds - 1 } else { 0 };
    let mut shot = ShotState::for_trial(TOTAL_QUBITS, 3 + 2 * rounds + noise_circuits);

    let encode = build_encode_circuit(logical_bit_in, p, rng);
    execute_in_shot(&encode, device, noise, &mut shot, &mut t, rng);

    let mut z_timeline = SyndromeTimeline::new();
    let mut x_timeline = SyndromeTimeline::new();
    let mut z_syndromes = Vec::with_capacity(rounds);
    let mut x_syndromes = Vec::with_capacity(rounds);
    let mut z_gauge_rounds = Vec::with_capacity(rounds);
    let mut x_gauge_rounds = Vec::with_capacity(rounds);

    let z_circ = build_z_gauge_round();
    let x_circ = build_x_gauge_round();

    for round_idx in 0..rounds {
        if round_idx > 0 && p > 0.0 {
            let mut err_circ = Circuit::new(TOTAL_QUBITS);
            inject_depolarizing(&mut err_circ, p, rng);
            execute_in_shot(&err_circ, device, noise, &mut shot, &mut t, rng);
        }

        let z_circ = z_circ.clone().starting_round(round_idx);
        let z_out = last_outcomes(&execute_in_shot(&z_circ, device, noise, &mut shot, &mut t, rng));
        let zg = extract_gauges(&z_out);
        let zs = reconstruct_z_stabilizers(&zg);
        z_gauge_rounds.push(zg);
        z_syndromes.push(zs);
        z_timeline.push_round(HashMap::from([(0usize, zs.0), (1usize, zs.1)]));

        let x_out = last_outcomes(&execute_in_shot(&x_circ, device, noise, &mut shot, &mut t, rng));
        let xg = extract_gauges(&x_out);
        let xs = reconstruct_x_stabilizers(&xg);
        x_gauge_rounds.push(xg);
        x_syndromes.push(xs);
        x_timeline.push_round(HashMap::from([(0usize, xs.0), (1usize, xs.1)]));
    }

    let final_zs = filtered_final_syndrome(&z_timeline);
    let final_xs = filtered_final_syndrome(&x_timeline);
    let mut corr = Circuit::new(TOTAL_QUBITS);
    if let Some(col) = MajorityVoteDecoder3.decode(final_zs.0, final_zs.1) {
        corr.x(data_qubit(0, col));
    }
    if let Some(row) = MajorityVoteDecoder3.decode(final_xs.0, final_xs.1) {
        corr.z(data_qubit(row, 0));
    }
    execute_in_shot(&corr, device, noise, &mut shot, &mut t, rng);

    let readout_out = last_outcomes(&execute_in_shot(
        &build_readout_circuit(),
        device,
        noise,
        &mut shot,
        &mut t,
        rng,
    ));
    let logical_bit_out = decode_readout(&readout_out);
    shot.assert_complete();

    let measurement_blips =
        z_timeline.likely_measurement_errors().len() + x_timeline.likely_measurement_errors().len();

    BaconShorTrialResult {
        logical_bit_in,
        logical_bit_out,
        x_syndromes,
        z_syndromes,
        z_gauge_rounds,
        x_gauge_rounds,
        z_detection_events: count_detection_events(&z_timeline),
        x_detection_events: count_detection_events(&x_timeline),
        measurement_blips,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use riven_circuit::execute_on_tableau;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn noiseless_interleaved_rounds_preserve_stabilizers_despite_gauge_randomization() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut saw_nonzero_z_gauge = false;
        for _ in 0..20 {
            let r = run_bacon_shor_trial_multiround(0.0, 6, &mut rng);
            assert!(!r.logical_error());
            assert!(r.z_syndromes.iter().all(|&s| s == (false, false)));
            assert!(r.x_syndromes.iter().all(|&s| s == (false, false)));
            assert_eq!(r.z_detection_events, 0);
            assert_eq!(r.x_detection_events, 0);
            if r.z_gauge_rounds.iter().any(|g| g.iter().any(|&b| b)) {
                saw_nonzero_z_gauge = true;
            }
        }
        assert!(
            saw_nonzero_z_gauge,
            "expected non-commuting X-gauge measurements to randomize individual Z-gauge bits"
        );
    }

    #[test]
    fn single_x_and_z_errors_corrected_in_any_cell() {
        let device = crate::default_device(TOTAL_QUBITS);
        let noise = NoiseConfig::default();
        let mut rng = StdRng::seed_from_u64(77);

        for r in 0..3 {
            for c in 0..3 {
                let q = data_qubit(r, c);
                let mut t = StabilizerTableau::new(TOTAL_QUBITS);
                let mut enc = build_encode_circuit(false, 0.0, &mut rng);
                enc.x(q).z(q);
                execute_on_tableau(&enc, &device, &noise, &mut t, &mut rng);

                let z_out = last_outcomes(&execute_on_tableau(
                    &build_z_gauge_round(),
                    &device,
                    &noise,
                    &mut t,
                    &mut rng,
                ));
                let z_corr = build_z_correction_from_outcomes(&z_out);
                execute_on_tableau(&z_corr, &device, &noise, &mut t, &mut rng);

                let x_out = last_outcomes(&execute_on_tableau(
                    &build_x_gauge_round(),
                    &device,
                    &noise,
                    &mut t,
                    &mut rng,
                ));
                let (sx0, sx1) = reconstruct_x_stabilizers(&extract_gauges(&x_out));
                assert_eq!(
                    MajorityVoteDecoder3.decode(sx0, sx1),
                    Some(r),
                    "expected Z error row {r} at ({r},{c})"
                );
                let x_corr = build_x_correction_from_outcomes(&x_out);
                execute_on_tableau(&x_corr, &device, &noise, &mut t, &mut rng);

                let out = last_outcomes(&execute_on_tableau(
                    &build_readout_circuit(),
                    &device,
                    &noise,
                    &mut t,
                    &mut rng,
                ));
                assert!(!decode_readout(&out), "failed correcting error at ({r},{c})");
            }
        }
    }

    #[test]
    fn filtered_final_syndrome_suppresses_last_round_blip() {
        let mut tl_last = SyndromeTimeline::new();
        tl_last.push_round(HashMap::from([(0, false), (1, false)]));
        tl_last.push_round(HashMap::from([(0, false), (1, false)]));
        tl_last.push_round(HashMap::from([(0, true), (1, false)])); // final-round blip
        assert_eq!(filtered_final_syndrome(&tl_last), (false, false));

        let mut tl_mid = SyndromeTimeline::new();
        tl_mid.push_round(HashMap::from([(0, false), (1, false)]));
        tl_mid.push_round(HashMap::from([(0, true), (1, false)])); // mid-round blip
        tl_mid.push_round(HashMap::from([(0, false), (1, false)]));
        assert_eq!(tl_mid.likely_measurement_errors(), vec![(0, 1)]);
        assert_eq!(filtered_final_syndrome(&tl_mid), (false, false));

        let mut tl_persist = SyndromeTimeline::new();
        tl_persist.push_round(HashMap::from([(0, false), (1, false)]));
        tl_persist.push_round(HashMap::from([(0, true), (1, false)]));
        tl_persist.push_round(HashMap::from([(0, true), (1, false)]));
        assert_eq!(filtered_final_syndrome(&tl_persist), (true, false));
    }

    #[test]
    fn low_noise_single_round_beats_physical_rate() {
        let mut rng = StdRng::seed_from_u64(123);
        let p = 0.02;
        let trials = 2_000;
        let failures = (0..trials)
            .filter(|_| run_bacon_shor_trial(p, &mut rng).logical_error())
            .count();
        let empirical = failures as f64 / trials as f64;
        assert!(
            empirical < p,
            "expected Bacon-Shor [[9,1,3]] to suppress errors: empirical={empirical}, p={p}"
        );
    }
}
