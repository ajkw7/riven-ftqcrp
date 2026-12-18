//! Noise simulation engine for Clifford circuits.
//!
//! Non-Pauli effects (coherent over-rotation, crosstalk, pulse timing jitter)
//! are applied via the Pauli-twirl approximation: a small coherent rotation by
//! angle theta is replaced by a Pauli error firing with probability
//! sin^2(theta/2), matching the rotation's average fidelity.

use rand::Rng;
use riven_hardware::DeviceProfile;
use riven_stabilizer::StabilizerTableau;
use std::collections::HashMap;

use crate::ir::{Circuit, Instruction};
use crate::schedule::{detect_crosstalk, schedule, CrosstalkEvent};

#[derive(Debug, Clone)]
pub struct CorrelatedErrorGroup {
    pub qubits: Vec<usize>,
    pub probability: f64,
}

/// Every field defaults to "off" (0.0 / empty / false) so callers opt into
/// exactly the effects they want to study.
#[derive(Debug, Clone)]
pub struct NoiseConfig {
    /// Idle-time T1/T2 decay, converted to a Pauli channel via the standard
    /// twirled thermal-relaxation approximation.
    pub idle_decay: bool,
    /// Systematic over-rotation applied on top of every gate (radians).
    pub coherent_over_rotation_rad: f64,
    /// Probability a given qubit leaves the computational subspace on any
    /// gate that touches it. While leaked, gates on that qubit are no-ops
    /// and its measurements are erasures (randomized outcome).
    pub leakage_prob_per_gate: f64,
    /// Probability a leaked qubit is returned to the computational subspace
    /// at each `SyndromeRound` marker (leakage-reduction circuits / natural
    /// decay).
    pub leakage_reset_prob_per_round: f64,
    /// Random-walk standard deviation (per microsecond of elapsed idle
    /// time) applied multiplicatively to T1/T2, modeling slow calibration
    /// drift over the course of a shot.
    pub drift_sigma_per_us: f64,
    /// Groups of qubits that fail together (shared control line, shared
    /// resonator, etc.), checked once at the start of the shot and again at
    /// every syndrome round.
    pub correlated_error_groups: Vec<CorrelatedErrorGroup>,
    /// Effective rotation angle (radians) induced on a spectator qubit by a
    /// simultaneous two-qubit gate on a device-adjacent qubit pair.
    pub crosstalk_strength_rad: f64,
    /// Multiplier on the device's calibrated pulse timing jitter; 0 disables
    /// pulse-timing-error injection.
    pub pulse_jitter_scale: f64,
    /// Probability, per shot, of a cosmic-ray-style burst: a randomly
    /// chosen qubit and all of its device-connectivity neighbors take a
    /// simultaneous correlated error.
    pub cosmic_ray_rate_per_shot: f64,
}

impl Default for NoiseConfig {
    fn default() -> Self {
        Self {
            idle_decay: false,
            coherent_over_rotation_rad: 0.0,
            leakage_prob_per_gate: 0.0,
            leakage_reset_prob_per_round: 0.0,
            drift_sigma_per_us: 0.0,
            correlated_error_groups: Vec::new(),
            crosstalk_strength_rad: 0.0,
            pulse_jitter_scale: 0.0,
            cosmic_ray_rate_per_shot: 0.0,
        }
    }
}

impl NoiseConfig {
    /// Returns true when no noise channels or error groups are enabled.
    pub fn is_noop(&self) -> bool {
        !self.idle_decay
            && self.coherent_over_rotation_rad == 0.0
            && self.leakage_prob_per_gate == 0.0
            && self.leakage_reset_prob_per_round == 0.0
            && self.drift_sigma_per_us == 0.0
            && self.correlated_error_groups.is_empty()
            && self.crosstalk_strength_rad == 0.0
            && self.pulse_jitter_scale == 0.0
            && self.cosmic_ray_rate_per_shot == 0.0
    }
}

#[derive(Debug, Clone, Default)]
pub struct ExecutionResult {
    /// (qubit, outcome) in execution order (a qubit measured more than once
    /// appears more than once).
    pub measurements: Vec<(usize, u8)>,
    /// Final leakage state per qubit.
    pub leaked: Vec<bool>,
    /// Human-readable noise-event log, consumed by the syndrome
    /// engine/visualization for fault-chain and timeline views.
    pub events: Vec<String>,
}

pub fn twirl_rotation_to_pauli_prob(theta_rad: f64) -> f64 {
    (theta_rad / 2.0).sin().powi(2)
}

fn approx_standard_normal(rng: &mut impl Rng) -> f64 {
    // Irwin-Hall approximation: sum of 12 U(0,1) has mean 6, variance 1.
    (0..12).map(|_| rng.gen::<f64>()).sum::<f64>() - 6.0
}

fn advance_drift(state: f64, duration_ns: f64, sigma_per_us: f64, rng: &mut impl Rng) -> f64 {
    if sigma_per_us <= 0.0 || duration_ns <= 0.0 {
        return state;
    }
    let dt_us = duration_ns / 1000.0;
    let step = approx_standard_normal(rng) * sigma_per_us * dt_us.sqrt();
    (state + step).max(0.05)
}

/// Twirled thermal-relaxation Pauli probabilities for idling `t_us`
/// microseconds under T1/T2 (matches the same approximation used by
/// Qiskit-style Pauli-channel reductions of amplitude+phase damping).
fn idle_pauli_probs(t_us: f64, t1_us: f64, t2_us: f64) -> (f64, f64, f64) {
    if t_us <= 0.0 || t1_us <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let p_reset = 1.0 - (-t_us / t1_us).exp();
    let t2_eff = t2_us.min(2.0 * t1_us).max(1e-9);
    let p_dephase = 1.0 - (-t_us / t2_eff).exp();
    let px = p_reset / 4.0;
    let py = p_reset / 4.0;
    let pz = (p_dephase / 2.0 - p_reset / 4.0).max(0.0);
    (px, py, pz)
}

fn apply_random_pauli(
    t: &mut StabilizerTableau,
    q: usize,
    px: f64,
    py: f64,
    pz: f64,
    rng: &mut impl Rng,
) {
    let r: f64 = rng.gen();
    if r < px {
        t.x_gate(q);
    } else if r < px + py {
        t.y_gate(q);
    } else if r < px + py + pz {
        t.z_gate(q);
    }
}

fn apply_named_gate(t: &mut StabilizerTableau, name: &str, qubits: &[usize]) {
    match (name, qubits) {
        ("h", [a]) => t.h(*a),
        ("s", [a]) => t.s(*a),
        ("sdg", [a]) => t.sdg(*a),
        ("x", [a]) => t.x_gate(*a),
        ("y", [a]) => t.y_gate(*a),
        ("z", [a]) => t.z_gate(*a),
        ("cnot", [a, b]) => t.cnot(*a, *b),
        ("cz", [a, b]) => t.cz(*a, *b),
        ("swap", [a, b]) => t.swap(*a, *b),
        _ => panic!(
            "riven-circuit: unknown gate '{name}' for {} qubit(s)",
            qubits.len()
        ),
    }
}

fn apply_correlated_groups(
    groups: &[CorrelatedErrorGroup],
    num_qubits: usize,
    tableau: &mut StabilizerTableau,
    events: &mut Vec<String>,
    rng: &mut impl Rng,
) {
    for group in groups {
        let p = if group.probability.is_finite() {
            group.probability.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if p > 0.0 && rng.gen_bool(p) {
            for &q in &group.qubits {
                assert!(
                    q < num_qubits,
                    "correlated error qubit {q} out of range for {num_qubits}-qubit circuit"
                );
                tableau.z_gate(q);
            }
            events.push(format!("correlated_error qubits={:?}", group.qubits));
        }
    }
}

/// With probability `cosmic_ray_rate_per_shot`, a random qubit and its
/// in-circuit device-connectivity neighbors take a simultaneous Z error.
fn apply_cosmic_ray_burst(
    circuit: &Circuit,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    tableau: &mut StabilizerTableau,
    events: &mut Vec<String>,
    rng: &mut impl Rng,
) {
    if !noise.cosmic_ray_rate_per_shot.is_finite() || noise.cosmic_ray_rate_per_shot <= 0.0 {
        return;
    }
    let p = noise.cosmic_ray_rate_per_shot.clamp(0.0, 1.0);
    if !rng.gen_bool(p) {
        return;
    }
    let q = rng.gen_range(0..circuit.num_qubits);
    let mut affected: Vec<usize> = device
        .neighbors(q)
        .into_iter()
        .filter(|&a| a < circuit.num_qubits)
        .collect();
    affected.push(q);
    for &a in &affected {
        tableau.z_gate(a);
    }
    events.push(format!("cosmic_ray_burst qubits={affected:?}"));
}

fn apply_idle_window_for_qubit(
    qubit: usize,
    duration_ns: f64,
    drift_state: &mut f64,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    tableau: &mut StabilizerTableau,
    rng: &mut impl Rng,
) {
    if !noise.idle_decay || duration_ns <= 0.0 {
        return;
    }
    *drift_state = advance_drift(*drift_state, duration_ns, noise.drift_sigma_per_us, rng);
    let t1 = device.t1_us(qubit) * *drift_state;
    let t2 = device.t2_us(qubit) * *drift_state;
    let (px, py, pz) = idle_pauli_probs(duration_ns / 1000.0, t1, t2);
    apply_random_pauli(tableau, qubit, px, py, pz, rng);
}

/// Applies one scheduled gate plus every per-gate noise effect (leakage,
/// coherent over-rotation, pulse timing jitter). A no-op if any target
/// qubit is currently leaked.
#[allow(clippy::too_many_arguments)]
fn execute_gate(
    name: &str,
    qubits: &[usize],
    device: &DeviceProfile,
    noise: &NoiseConfig,
    op_duration_ns: f64,
    tableau: &mut StabilizerTableau,
    leaked: &mut [bool],
    events: &mut Vec<String>,
    rng: &mut impl Rng,
) {
    debug_assert!(!qubits.is_empty(), "a gate must target at least one qubit");
    if qubits.iter().any(|&q| leaked[q]) {
        return;
    }
    apply_named_gate(tableau, name, qubits);

    for &q in qubits {
        if noise.leakage_prob_per_gate.is_finite()
            && noise.leakage_prob_per_gate > 0.0
            && rng.gen_bool(noise.leakage_prob_per_gate.clamp(0.0, 1.0))
        {
            leaked[q] = true;
            events.push(format!("leakage qubit={q}"));
        }
    }
    if noise.coherent_over_rotation_rad.is_finite() && noise.coherent_over_rotation_rad != 0.0 {
        let p = twirl_rotation_to_pauli_prob(noise.coherent_over_rotation_rad).clamp(0.0, 1.0);
        if rng.gen_bool(p) {
            let q = qubits[rng.gen_range(0..qubits.len())];
            tableau.z_gate(q);
            events.push(format!("coherent_error qubit={q}"));
        }
    }
    if noise.pulse_jitter_scale.is_finite()
        && noise.pulse_jitter_scale != 0.0
        && device.pulse_timing_jitter_ns.is_finite()
        && device.pulse_timing_jitter_ns > 0.0
        && op_duration_ns.is_finite()
        && op_duration_ns > 0.0
    {
        let angle = (device.pulse_timing_jitter_ns * noise.pulse_jitter_scale / op_duration_ns)
            * std::f64::consts::PI;
        let p = twirl_rotation_to_pauli_prob(angle).clamp(0.0, 1.0);
        if rng.gen_bool(p) {
            let q = qubits[rng.gen_range(0..qubits.len())];
            tableau.x_gate(q);
            events.push(format!("pulse_error qubit={q}"));
        }
    }
}

/// A leaked qubit's measurement is an erasure (randomized outcome, not a
/// real readout); otherwise a normal Z-basis measurement.
fn execute_measure(
    qubit: usize,
    tableau: &mut StabilizerTableau,
    leaked: &[bool],
    events: &mut Vec<String>,
    rng: &mut impl Rng,
) -> u8 {
    if leaked[qubit] {
        events.push(format!("erasure_readout qubit={qubit}"));
        u8::from(rng.gen_bool(0.5))
    } else {
        tableau.measure(qubit, rng)
    }
}

fn execute_reset(
    qubit: usize,
    tableau: &mut StabilizerTableau,
    leaked: &mut [bool],
    rng: &mut impl Rng,
) {
    let outcome = tableau.measure(qubit, rng);
    if outcome == 1 {
        tableau.x_gate(qubit);
    }
    leaked[qubit] = false;
}

/// A `SyndromeRound` marker: logs the round, gives leaked qubits a chance
/// to be reset back to the computational subspace, and re-checks
/// correlated-error groups (in addition to the once-per-shot check at the
/// start of `execute_on_tableau`).
fn execute_syndrome_round_marker(
    round: usize,
    noise: &NoiseConfig,
    tableau: &mut StabilizerTableau,
    leaked: &mut [bool],
    events: &mut Vec<String>,
    rng: &mut impl Rng,
) {
    events.push(format!("syndrome_round {round}"));
    if noise.leakage_reset_prob_per_round.is_finite() && noise.leakage_reset_prob_per_round > 0.0
    {
        let p_reset = noise.leakage_reset_prob_per_round.clamp(0.0, 1.0);
        for leak in leaked.iter_mut() {
            if *leak && rng.gen_bool(p_reset) {
                *leak = false;
            }
        }
    }
    apply_correlated_groups(
        &noise.correlated_error_groups,
        tableau.num_qubits(),
        tableau,
        events,
        rng,
    );
}

fn apply_single_crosstalk_event(
    ev: &CrosstalkEvent,
    noise: &NoiseConfig,
    leaked: &[bool],
    tableau: &mut StabilizerTableau,
    events: &mut Vec<String>,
    rng: &mut impl Rng,
) {
    if noise.crosstalk_strength_rad == 0.0 || !noise.crosstalk_strength_rad.is_finite() {
        return;
    }
    let p = twirl_rotation_to_pauli_prob(noise.crosstalk_strength_rad).clamp(0.0, 1.0);
    if !leaked[ev.qubit_b] && rng.gen_bool(p) {
        tableau.z_gate(ev.qubit_b);
        events.push(format!(
            "crosstalk qubit_a={} qubit_b={}",
            ev.qubit_a, ev.qubit_b
        ));
    }
}

/// Schedules `circuit` against `device` and replays it onto `tableau`,
/// injecting every noise effect enabled in `noise`.
pub fn execute_on_tableau(
    circuit: &Circuit,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    tableau: &mut StabilizerTableau,
    rng: &mut impl Rng,
) -> ExecutionResult {
    assert!(
        circuit.num_qubits > 0,
        "circuit must have at least one qubit"
    );
    assert_eq!(
        tableau.num_qubits(),
        circuit.num_qubits,
        "tableau/circuit qubit-count mismatch"
    );

    if noise.is_noop() {
        let mut measurements = Vec::new();
        for instr in &circuit.instructions {
            match instr {
                Instruction::Gate { name, qubits } => apply_named_gate(tableau, name, qubits),
                Instruction::Measure { qubit } => {
                    measurements.push((*qubit, tableau.measure(*qubit, rng)));
                }
                Instruction::Reset { qubit } => {
                    if tableau.measure(*qubit, rng) == 1 {
                        tableau.x_gate(*qubit);
                    }
                }
                Instruction::Barrier { .. } | Instruction::SyndromeRound { .. } => {}
            }
        }
        return ExecutionResult {
            measurements,
            leaked: vec![false; circuit.num_qubits],
            events: Vec::new(),
        };
    }

    let sched = schedule(circuit, device);
    let mut crosstalk_events = detect_crosstalk(&sched, device);
    crosstalk_events.sort_by(|a, b| a.end_ns.total_cmp(&b.end_ns));

    let mut op_order: Vec<usize> = (0..sched.ops.len()).collect();
    op_order.sort_by(|&a, &b| {
        sched.ops[a]
            .start_ns
            .total_cmp(&sched.ops[b].start_ns)
            .then_with(|| a.cmp(&b))
    });

    let mut leaked = vec![false; circuit.num_qubits];
    let mut last_busy_ns = vec![0.0_f64; circuit.num_qubits];
    let mut drift_state = 1.0_f64;
    let mut xt_idx = 0usize;
    let mut measurements = Vec::new();
    let mut events = Vec::new();

    apply_cosmic_ray_burst(circuit, device, noise, tableau, &mut events, rng);
    apply_correlated_groups(
        &noise.correlated_error_groups,
        circuit.num_qubits,
        tableau,
        &mut events,
        rng,
    );

    for &op_idx in &op_order {
        let op = &sched.ops[op_idx];
        while xt_idx < crosstalk_events.len() && crosstalk_events[xt_idx].end_ns <= op.start_ns {
            apply_single_crosstalk_event(
                &crosstalk_events[xt_idx],
                noise,
                &leaked,
                tableau,
                &mut events,
                rng,
            );
            xt_idx += 1;
        }

        let op_qubits: Vec<usize> = match &op.instruction {
            Instruction::Barrier { qubits } if qubits.is_empty() => (0..circuit.num_qubits).collect(),
            other => other.qubits(),
        };
        for &q in &op_qubits {
            if !leaked[q] && op.start_ns > last_busy_ns[q] {
                apply_idle_window_for_qubit(
                    q,
                    op.start_ns - last_busy_ns[q],
                    &mut drift_state,
                    device,
                    noise,
                    tableau,
                    rng,
                );
            }
            last_busy_ns[q] = last_busy_ns[q].max(op.start_ns + op.duration_ns);
        }

        match &op.instruction {
            Instruction::Gate { name, qubits } => {
                execute_gate(
                    name,
                    qubits,
                    device,
                    noise,
                    op.duration_ns,
                    tableau,
                    &mut leaked,
                    &mut events,
                    rng,
                );
            }
            Instruction::Measure { qubit } => {
                let outcome = execute_measure(*qubit, tableau, &leaked, &mut events, rng);
                measurements.push((*qubit, outcome));
            }
            Instruction::Reset { qubit } => execute_reset(*qubit, tableau, &mut leaked, rng),
            Instruction::Barrier { .. } => {}
            Instruction::SyndromeRound { round } => {
                execute_syndrome_round_marker(
                    *round,
                    noise,
                    tableau,
                    &mut leaked,
                    &mut events,
                    rng,
                );
            }
        }
    }

    while xt_idx < crosstalk_events.len() {
        apply_single_crosstalk_event(
            &crosstalk_events[xt_idx],
            noise,
            &leaked,
            tableau,
            &mut events,
            rng,
        );
        xt_idx += 1;
    }

    for (q, &busy_until) in last_busy_ns.iter().enumerate() {
        if !leaked[q] && sched.total_duration_ns > busy_until {
            apply_idle_window_for_qubit(
                q,
                sched.total_duration_ns - busy_until,
                &mut drift_state,
                device,
                noise,
                tableau,
                rng,
            );
        }
    }

    ExecutionResult {
        measurements,
        leaked,
        events,
    }
}

/// Convenience: the last measured outcome for each qubit, e.g. for logical
/// readout parity checks over a known set of qubits.
pub fn last_outcomes(result: &ExecutionResult) -> HashMap<usize, u8> {
    let mut map = HashMap::new();
    for &(q, v) in &result.measurements {
        map.insert(q, v);
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn no_noise_reproduces_plain_tableau_behavior() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut circuit = Circuit::new(2);
        circuit.h(0).cnot(0, 1).measure(0).measure(1);
        let device = DeviceProfile::superconducting_transmon(1, 2);
        let noise = NoiseConfig::default();
        let mut tableau = StabilizerTableau::new(2);
        let result = execute_on_tableau(&circuit, &device, &noise, &mut tableau, &mut rng);
        let outcomes = last_outcomes(&result);
        assert_eq!(
            outcomes[&0], outcomes[&1],
            "Bell pair measurements should agree with no noise"
        );
        assert!(result.events.is_empty());
        assert!(result.leaked.iter().all(|&l| !l));
    }

    #[test]
    fn heavy_leakage_produces_erasure_events() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut circuit = Circuit::new(1);
        for _ in 0..20 {
            circuit.h(0);
        }
        circuit.measure(0);
        let device = DeviceProfile::superconducting_transmon(1, 1);
        let noise = NoiseConfig {
            leakage_prob_per_gate: 1.0,
            ..NoiseConfig::default()
        };
        let mut tableau = StabilizerTableau::new(1);
        let result = execute_on_tableau(&circuit, &device, &noise, &mut tableau, &mut rng);
        assert!(result.leaked[0]);
        assert!(result.events.iter().any(|e| e.starts_with("leakage")));
        assert!(result
            .events
            .iter()
            .any(|e| e.starts_with("erasure_readout")));
    }

    #[test]
    fn idle_decay_eventually_perturbs_a_long_wait() {
        let mut circuit = Circuit::new(2);
        circuit.h(0);
        // Long-running spectator qubit 1 idles the whole time; qubit 0 gets
        // many gates so the circuit (and hence qubit 1's idle window) is long.
        for _ in 0..5000 {
            circuit.h(0);
        }
        circuit.barrier(vec![0, 1]);
        circuit.measure(1);
        let mut device = DeviceProfile::superconducting_transmon(1, 2);
        device.t1_us = 0.001;
        device.t2_us = 0.001;
        let noise = NoiseConfig {
            idle_decay: true,
            ..NoiseConfig::default()
        };
        let mut saw_one = false;
        for seed in 0..20u64 {
            let mut rng2 = StdRng::seed_from_u64(seed);
            let mut t2 = StabilizerTableau::new(2);
            let r = execute_on_tableau(&circuit, &device, &noise, &mut t2, &mut rng2);
            if last_outcomes(&r)[&1] == 1 {
                saw_one = true;
                break;
            }
        }
        assert!(
            saw_one,
            "expected idle decay with T1=T2=1ns to flip a qubit idling for microseconds"
        );
    }

    #[test]
    fn cosmic_ray_burst_filters_neighbors_beyond_circuit_size() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut circuit = Circuit::new(2);
        circuit.measure(0).measure(1);
        let device = DeviceProfile::superconducting_transmon(2, 3);
        let noise = NoiseConfig {
            cosmic_ray_rate_per_shot: 1.0,
            ..NoiseConfig::default()
        };
        let mut tableau = StabilizerTableau::new(2);
        let result = execute_on_tableau(&circuit, &device, &noise, &mut tableau, &mut rng);
        assert!(result.events.iter().any(|e| e.starts_with("cosmic_ray_burst")));
    }

    #[test]
    fn crosstalk_affects_subsequent_measurement() {
        let mut circuit = Circuit::new(4);
        circuit.h(2).cnot(0, 1).cnot(2, 3).barrier(vec![]).h(2).measure(2);
        let device = DeviceProfile::superconducting_transmon(2, 2);
        let noise = NoiseConfig {
            crosstalk_strength_rad: std::f64::consts::PI,
            ..NoiseConfig::default()
        };
        let mut saw_crosstalk = false;
        for seed in 0..10u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut tableau = StabilizerTableau::new(4);
            let result = execute_on_tableau(&circuit, &device, &noise, &mut tableau, &mut rng);
            if result.events.iter().any(|e| e.starts_with("crosstalk")) {
                saw_crosstalk = true;
                break;
            }
        }
        assert!(saw_crosstalk, "expected crosstalk event before final measurement");
    }

    #[test]
    fn non_finite_noise_parameters_do_not_panic() {
        let mut rng = StdRng::seed_from_u64(11);
        let mut circuit = Circuit::new(1);
        circuit.h(0).syndrome_round(0).measure(0);
        let device = DeviceProfile::superconducting_transmon(1, 1);
        let noise = NoiseConfig {
            coherent_over_rotation_rad: f64::NAN,
            pulse_jitter_scale: f64::NAN,
            leakage_reset_prob_per_round: f64::NAN,
            leakage_prob_per_gate: f64::NAN,
            crosstalk_strength_rad: f64::NAN,
            cosmic_ray_rate_per_shot: f64::NAN,
            ..NoiseConfig::default()
        };
        let mut tableau = StabilizerTableau::new(1);
        let result = execute_on_tableau(&circuit, &device, &noise, &mut tableau, &mut rng);
        assert_eq!(result.measurements.len(), 1);
    }
}
