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
use crate::schedule::{
    detect_crosstalk, schedule, CrosstalkEvent, ScheduledOp, TWO_QUBIT_NATIVE_NAMES,
};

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
    /// decay). It comes back fully depolarized (a uniformly random I, X, Y or
    /// Z), because its state before the leak is lost.
    pub leakage_reset_prob_per_round: f64,
    /// Random-walk standard deviation (per microsecond of elapsed idle
    /// time) applied multiplicatively to T1/T2, modeling slow calibration
    /// drift over the course of a shot. Each qubit drifts on its own, with
    /// its own idle time.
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
    /// simultaneous correlated error. It strikes at the start of the shot's
    /// circuit, or of a randomly chosen one if there are several. All circuits
    /// are equally likely; weighting them by duration would be more physical.
    pub cosmic_ray_rate_per_shot: f64,
    /// Inject depolarizing Pauli errors derived from `DeviceProfile::gate_fidelities`.
    pub gate_fidelity_errors: bool,
    /// Flip measurement outcomes with probability `1 - DeviceProfile::measurement_fidelity`.
    pub readout_errors: bool,
    /// Apply post-reset X errors with probability `1 - DeviceProfile::reset_fidelity`.
    pub reset_errors: bool,
    /// Apply thermal excited-state population at reset using
    /// `DeviceProfile::frequency_ghz` and `DeviceProfile::temperature_mk`.
    pub thermal_excitation: bool,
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
            gate_fidelity_errors: false,
            readout_errors: false,
            reset_errors: false,
            thermal_excitation: false,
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
            && !self.gate_fidelity_errors
            && !self.readout_errors
            && !self.reset_errors
            && !self.thermal_excitation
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

/// Noise that outlives a single circuit: which qubits have leaked, how far
/// T1/T2 have drifted, and the noise drawn once per shot. A trial made of
/// several circuits shares one of these.
#[derive(Debug, Clone)]
pub struct ShotState {
    leaked: Vec<bool>,
    /// For each qubit, the factor on its T1 and T2.
    drift: Vec<f64>,
    circuits: usize,
    circuits_run: usize,
    /// Index of the circuit that this shot's cosmic-ray burst strikes, if any.
    burst_in: Option<usize>,
}

impl ShotState {
    /// A shot whose only cosmic-ray burst, if any, strikes the first circuit.
    pub fn new(num_qubits: usize) -> Self {
        Self::for_trial(num_qubits, 1)
    }

    /// A shot of exactly `circuits` circuits; a cosmic-ray burst strikes at the
    /// start of any of them with equal chance. Call `assert_complete` at the end.
    pub fn for_trial(num_qubits: usize, circuits: usize) -> Self {
        assert!(circuits > 0, "a shot needs at least one circuit");
        Self {
            leaked: vec![false; num_qubits],
            drift: vec![1.0; num_qubits],
            circuits,
            circuits_run: 0,
            burst_in: None,
        }
    }

    /// Checks the number of circuits given to `for_trial`: with a wrong one,
    /// bursts would be lost or never reach the last circuits.
    pub fn assert_complete(&self) {
        assert_eq!(
            self.circuits_run, self.circuits,
            "trial ran a different number of circuits than it announced"
        );
    }
}

pub fn twirl_rotation_to_pauli_prob(theta_rad: f64) -> f64 {
    (theta_rad / 2.0).sin().powi(2)
}

/// Thermal excited-state population `p_1 = 1 / (exp(h f / (k_B T)) + 1)`.
pub fn thermal_excited_population(freq_ghz: f64, temp_mk: f64) -> f64 {
    if !freq_ghz.is_finite() || !temp_mk.is_finite() || freq_ghz <= 0.0 || temp_mk <= 0.0 {
        return 0.0;
    }
    let x = 47.992_430_73 * freq_ghz / temp_mk;
    if x > 700.0 {
        0.0
    } else {
        1.0 / (x.exp() + 1.0)
    }
}

/// Looks up exact gate fidelity if calibrated, otherwise averages the device's
/// calibrated 1-qubit or 2-qubit native gate fidelities (defaulting to `1.0`).
pub fn effective_gate_fidelity(name: &str, num_qubits: usize, device: &DeviceProfile) -> f64 {
    if let Some(&f) = device.gate_fidelities.get(name) {
        return if f.is_finite() { f.clamp(0.0, 1.0) } else { 1.0 };
    }
    let want_two_qubit = num_qubits == 2;
    let matching: Vec<f64> = device
        .gate_fidelities
        .iter()
        .filter(|(g, &f)| {
            TWO_QUBIT_NATIVE_NAMES.contains(&g.as_str()) == want_two_qubit && f.is_finite()
        })
        .map(|(_, &f)| f.clamp(0.0, 1.0))
        .collect();
    if matching.is_empty() {
        1.0
    } else {
        matching.iter().sum::<f64>() / matching.len() as f64
    }
}

fn apply_depolarizing_pauli(tableau: &mut StabilizerTableau, qubits: &[usize], rng: &mut impl Rng) {
    match qubits {
        [q] => match rng.gen_range(0..3u8) {
            0 => tableau.x_gate(*q),
            1 => tableau.y_gate(*q),
            _ => tableau.z_gate(*q),
        },
        [a, b] => {
            // Uniform over the 15 non-identity two-qubit Paulis (1..=15).
            let idx = rng.gen_range(1..=15u8);
            match idx & 0b11 {
                1 => tableau.x_gate(*a),
                2 => tableau.y_gate(*a),
                3 => tableau.z_gate(*a),
                _ => {}
            }
            match (idx >> 2) & 0b11 {
                1 => tableau.x_gate(*b),
                2 => tableau.y_gate(*b),
                3 => tableau.z_gate(*b),
                _ => {}
            }
        }
        _ => {
            let q = qubits[rng.gen_range(0..qubits.len())];
            match rng.gen_range(0..3u8) {
                0 => tableau.x_gate(q),
                1 => tableau.y_gate(q),
                _ => tableau.z_gate(q),
            }
        }
    }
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

/// Which of a shot's circuits a cosmic-ray burst strikes: none, except with
/// probability `cosmic_ray_rate_per_shot`.
fn draw_cosmic_ray_burst(noise: &NoiseConfig, circuits: usize, rng: &mut impl Rng) -> Option<usize> {
    if !noise.cosmic_ray_rate_per_shot.is_finite() || noise.cosmic_ray_rate_per_shot <= 0.0 {
        return None;
    }
    if !rng.gen_bool(noise.cosmic_ray_rate_per_shot.clamp(0.0, 1.0)) {
        return None;
    }
    Some(if circuits == 1 { 0 } else { rng.gen_range(0..circuits) })
}

/// A random qubit and its in-circuit device-connectivity neighbors take a
/// simultaneous Z error.
fn apply_cosmic_ray_burst(
    circuit: &Circuit,
    device: &DeviceProfile,
    tableau: &mut StabilizerTableau,
    events: &mut Vec<String>,
    rng: &mut impl Rng,
) {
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
    if noise.gate_fidelity_errors {
        let p_err = (1.0 - effective_gate_fidelity(name, qubits.len(), device)).clamp(0.0, 1.0);
        if p_err > 0.0 && rng.gen_bool(p_err) {
            apply_depolarizing_pauli(tableau, qubits, rng);
            events.push(format!("gate_error gate={name} qubits={qubits:?}"));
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
/// real readout); otherwise a normal Z-basis measurement with optional
/// readout bit-flip error from `device.measurement_fidelity`.
fn execute_measure(
    qubit: usize,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    tableau: &mut StabilizerTableau,
    leaked: &[bool],
    events: &mut Vec<String>,
    rng: &mut impl Rng,
) -> u8 {
    if leaked[qubit] {
        events.push(format!("erasure_readout qubit={qubit}"));
        return u8::from(rng.gen_bool(0.5));
    }
    let mut outcome = tableau.measure(qubit, rng);
    if noise.readout_errors && device.measurement_fidelity.is_finite() {
        let p_ro = (1.0 - device.measurement_fidelity).clamp(0.0, 1.0);
        if p_ro > 0.0 && rng.gen_bool(p_ro) {
            outcome ^= 1;
            events.push(format!("readout_error qubit={qubit}"));
        }
    }
    outcome
}

fn execute_reset(
    qubit: usize,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    tableau: &mut StabilizerTableau,
    leaked: &mut [bool],
    events: &mut Vec<String>,
    rng: &mut impl Rng,
) {
    let outcome = tableau.measure(qubit, rng);
    if outcome == 1 {
        tableau.x_gate(qubit);
    }
    leaked[qubit] = false;
    if noise.reset_errors && device.reset_fidelity.is_finite() {
        let p_reset = (1.0 - device.reset_fidelity).clamp(0.0, 1.0);
        if p_reset > 0.0 && rng.gen_bool(p_reset) {
            tableau.x_gate(qubit);
            events.push(format!("reset_error qubit={qubit}"));
        }
    }
    if noise.thermal_excitation {
        let p_th = thermal_excited_population(device.frequency_ghz(qubit), device.temperature_mk);
        if p_th > 0.0 && rng.gen_bool(p_th) {
            tableau.x_gate(qubit);
            events.push(format!("thermal_excitation qubit={qubit}"));
        }
    }
}

/// A `SyndromeRound` marker: logs the round, gives leaked qubits a chance
/// to return, fully depolarized, to the computational subspace, and re-checks
/// correlated-error groups (in addition to the once-per-shot check at the
/// start of the shot's first circuit).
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
        for (q, leak) in leaked.iter_mut().enumerate() {
            if *leak && rng.gen_bool(p_reset) {
                *leak = false;
                match rng.gen_range(0..4u8) {
                    0 => {}
                    1 => tableau.x_gate(q),
                    2 => tableau.y_gate(q),
                    _ => tableau.z_gate(q),
                }
                events.push(format!("leakage_recovery qubit={q} depolarized"));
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

fn crosstalk_prob(ev: &CrosstalkEvent, device: &DeviceProfile, noise: &NoiseConfig) -> f64 {
    let df_ghz = (device.frequency_ghz(ev.qubit_a) - device.frequency_ghz(ev.qubit_b)).abs();
    let detuning_factor = 1.0 / (1.0 + (df_ghz / 0.1).powi(2));
    let eff_angle = noise.crosstalk_strength_rad * detuning_factor;
    twirl_rotation_to_pauli_prob(eff_angle).clamp(0.0, 1.0)
}

fn apply_single_crosstalk_event(
    ev: &CrosstalkEvent,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    leaked: &[bool],
    tableau: &mut StabilizerTableau,
    events: &mut Vec<String>,
    rng: &mut impl Rng,
) {
    if noise.crosstalk_strength_rad == 0.0 || !noise.crosstalk_strength_rad.is_finite() {
        return;
    }
    let p = crosstalk_prob(ev, device, noise);
    if !leaked[ev.qubit_b] && rng.gen_bool(p) {
        tableau.z_gate(ev.qubit_b);
        events.push(format!(
            "crosstalk qubit_a={} qubit_b={}",
            ev.qubit_a, ev.qubit_b
        ));
    }
}

/// Schedules `circuit` against `device` and replays it onto `tableau`,
/// injecting every noise effect enabled in `noise`. Starts with no qubit leaked
/// and no drift; for one circuit of a longer trial use `execute_in_shot`.
pub fn execute_on_tableau(
    circuit: &Circuit,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    tableau: &mut StabilizerTableau,
    rng: &mut impl Rng,
) -> ExecutionResult {
    let mut shot = ShotState::new(circuit.num_qubits);
    execute_in_shot(circuit, device, noise, &mut shot, tableau, rng)
}

/// As `execute_on_tableau`, with leakage and drift carried on from `shot`, and
/// the noise that occurs once per shot drawn in its first circuit only.
pub fn execute_in_shot(
    circuit: &Circuit,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    shot: &mut ShotState,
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
    let ShotState { leaked, drift, circuits, circuits_run, burst_in } = shot;
    let index = *circuits_run;
    *circuits_run += 1;
    assert_eq!(
        leaked.len(),
        circuit.num_qubits,
        "shot/circuit qubit-count mismatch"
    );

    if noise.is_noop() && !leaked.contains(&true) {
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

    let mut last_busy_ns = vec![0.0_f64; circuit.num_qubits];
    let mut xt_idx = 0usize;
    let mut measurements = Vec::new();
    let mut events = Vec::new();

    if index == 0 {
        *burst_in = draw_cosmic_ray_burst(noise, *circuits, rng);
    }
    if *burst_in == Some(index) {
        apply_cosmic_ray_burst(circuit, device, tableau, &mut events, rng);
    }
    if index == 0 {
        apply_correlated_groups(
            &noise.correlated_error_groups,
            circuit.num_qubits,
            tableau,
            &mut events,
            rng,
        );
    }

    for &op_idx in &op_order {
        let op = &sched.ops[op_idx];
        while xt_idx < crosstalk_events.len() && crosstalk_events[xt_idx].end_ns <= op.start_ns {
            apply_single_crosstalk_event(
                &crosstalk_events[xt_idx],
                device,
                noise,
                leaked,
                tableau,
                &mut events,
                rng,
            );
            xt_idx += 1;
        }

        let op_qubits: Vec<usize> = match &op.instruction {
            Instruction::Barrier { qubits } if qubits.is_empty() => (0..circuit.num_qubits).collect(),
            Instruction::SyndromeRound { .. } => (0..circuit.num_qubits).collect(),
            other => other.qubits(),
        };
        for &q in &op_qubits {
            if !leaked[q] && op.start_ns > last_busy_ns[q] {
                apply_idle_window_for_qubit(
                    q,
                    op.start_ns - last_busy_ns[q],
                    &mut drift[q],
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
                    leaked,
                    &mut events,
                    rng,
                );
            }
            Instruction::Measure { qubit } => {
                let outcome = execute_measure(*qubit, device, noise, tableau, leaked, &mut events, rng);
                measurements.push((*qubit, outcome));
            }
            Instruction::Reset { qubit } => {
                execute_reset(*qubit, device, noise, tableau, leaked, &mut events, rng);
            }
            Instruction::Barrier { .. } => {}
            Instruction::SyndromeRound { round } => {
                execute_syndrome_round_marker(
                    *round,
                    noise,
                    tableau,
                    leaked,
                    &mut events,
                    rng,
                );
            }
        }
    }

    while xt_idx < crosstalk_events.len() {
        apply_single_crosstalk_event(
            &crosstalk_events[xt_idx],
            device,
            noise,
            leaked,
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
                &mut drift[q],
                device,
                noise,
                tableau,
                rng,
            );
        }
    }

    ExecutionResult {
        measurements,
        leaked: leaked.clone(),
        events,
    }
}

/// Chances that noise flips a qubit's Z-basis value (`bit`) and its X-basis value (`phase`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlipRates {
    pub bit: f64,
    pub phase: f64,
}

impl FlipRates {
    /// Adds an independent source of flips. Two flips cancel out.
    fn add(&mut self, bit: f64, phase: f64) {
        let either = |a: f64, b: f64| a + b - 2.0 * a * b;
        self.bit = either(self.bit, bit.clamp(0.0, 0.5));
        self.phase = either(self.phase, phase.clamp(0.0, 0.5));
    }
}

/// Estimates, for each qubit, how likely the hardware noise of one run of `circuit` is to flip it:
/// up to its last measurement if it has one (including a misread), and otherwise up to the end.
/// A reset forgets what was before.
///
/// Counts the faults that strike the qubit itself, not those that two-qubit gates carry over from
/// others. Drift and cosmic-ray bursts are left out, and a leaked qubit counts as a random one.
pub fn estimate_flip_rates(
    circuit: &Circuit,
    device: &DeviceProfile,
    noise: &NoiseConfig,
) -> Vec<FlipRates> {
    estimate_flip_rates_at_gates(circuit, device, noise, |_, _| {})
}

/// As `estimate_flip_rates`. Also calls `at_gate` with the qubits of each two-qubit gate, in the
/// order in which they run, and the rates of all qubits just before it.
pub fn estimate_flip_rates_at_gates(
    circuit: &Circuit,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    mut at_gate: impl FnMut(&[usize], &[FlipRates]),
) -> Vec<FlipRates> {
    let mut rates = vec![FlipRates::default(); circuit.num_qubits];
    if noise.is_noop() {
        return rates;
    }
    let or_zero = |x: f64| if x.is_finite() { x } else { 0.0 };
    let leak = or_zero(noise.leakage_prob_per_gate).clamp(0.0, 1.0) / 2.0;
    let over_rotation = twirl_rotation_to_pauli_prob(or_zero(noise.coherent_over_rotation_rad));
    let jitter_ns = or_zero(device.pulse_timing_jitter_ns * noise.pulse_jitter_scale);

    let sched = schedule(circuit, device);
    let mut ops: Vec<&ScheduledOp> = sched.ops.iter().collect();
    ops.sort_by(|a, b| a.start_ns.total_cmp(&b.start_ns));
    let mut crosstalk = if noise.crosstalk_strength_rad.is_finite() && noise.crosstalk_strength_rad != 0.0 {
        detect_crosstalk(&sched, device)
    } else {
        Vec::new()
    };
    crosstalk.sort_by(|a, b| b.end_ns.total_cmp(&a.end_ns));

    let mut measured: Vec<Option<FlipRates>> = vec![None; circuit.num_qubits];
    let mut busy_until = vec![0.0_f64; circuit.num_qubits];
    let idle = |rate: &mut FlipRates, q: usize, ns: f64| {
        if noise.idle_decay && ns > 0.0 {
            let (px, py, pz) = idle_pauli_probs(ns / 1000.0, device.t1_us(q), device.t2_us(q));
            rate.add(px + py, py + pz);
        }
    };
    for op in ops {
        while let Some(ev) = crosstalk.pop_if(|ev| ev.end_ns <= op.start_ns) {
            rates[ev.qubit_b].add(0.0, crosstalk_prob(&ev, device, noise));
        }
        for q in op.instruction.qubits() {
            idle(&mut rates[q], q, op.start_ns - busy_until[q]);
            busy_until[q] = op.start_ns + op.duration_ns;
        }
        match &op.instruction {
            Instruction::Gate { name, qubits } => {
                let n = qubits.len();
                if n == 2 {
                    at_gate(qubits, &rates);
                }
                if name == "h" {
                    let rate = &mut rates[qubits[0]];
                    std::mem::swap(&mut rate.bit, &mut rate.phase);
                } else if name == "swap" {
                    rates.swap(qubits[0], qubits[1]);
                }
                // Of the 3 one-qubit Paulis 2 flip a given value, of the 15 two-qubit ones 8.
                let share = if n == 2 { 8.0 / 15.0 } else { 2.0 / 3.0 };
                let depolarize = if noise.gate_fidelity_errors {
                    (1.0 - effective_gate_fidelity(name, n, device)) * share
                } else {
                    0.0
                };
                let jitter = if op.duration_ns > 0.0 {
                    twirl_rotation_to_pauli_prob(jitter_ns / op.duration_ns * std::f64::consts::PI)
                } else {
                    0.0
                };
                for &q in qubits {
                    rates[q].add(leak, leak);
                    rates[q].add(depolarize, depolarize);
                    // These two strike one of the gate's qubits.
                    rates[q].add(jitter / n as f64, over_rotation / n as f64);
                }
            }
            Instruction::Measure { qubit } => {
                let mut rate = rates[*qubit];
                if noise.readout_errors {
                    rate.add(1.0 - or_perfect(device.measurement_fidelity), 0.0);
                }
                measured[*qubit] = Some(rate);
            }
            Instruction::Reset { qubit } => {
                let mut rate = FlipRates::default();
                if noise.reset_errors {
                    rate.add(1.0 - or_perfect(device.reset_fidelity), 0.0);
                }
                if noise.thermal_excitation {
                    let freq = device.frequency_ghz(*qubit);
                    rate.add(thermal_excited_population(freq, device.temperature_mk), 0.0);
                }
                rates[*qubit] = rate;
            }
            Instruction::Barrier { .. } => {}
            Instruction::SyndromeRound { .. } => {
                for group in &noise.correlated_error_groups {
                    for &q in group.qubits.iter().filter(|&&q| q < circuit.num_qubits) {
                        rates[q].add(0.0, or_zero(group.probability));
                    }
                }
            }
        }
    }
    for ev in &crosstalk {
        rates[ev.qubit_b].add(0.0, crosstalk_prob(ev, device, noise));
    }
    for (q, rate) in rates.iter_mut().enumerate() {
        idle(rate, q, sched.total_duration_ns - busy_until[q]);
        *rate = measured[q].unwrap_or(*rate);
    }
    rates
}

/// A fidelity that is not a number injects no errors.
fn or_perfect(fidelity: f64) -> f64 {
    if fidelity.is_finite() { fidelity } else { 1.0 }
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
    fn leakage_and_drift_last_for_the_whole_shot() {
        let device = DeviceProfile::superconducting_transmon(1, 3);
        let mut rng = StdRng::seed_from_u64(2);
        let mut tableau = StabilizerTableau::new(3);
        let mut shot = ShotState::new(3);
        let noise = NoiseConfig {
            leakage_prob_per_gate: 1.0,
            idle_decay: true,
            drift_sigma_per_us: 0.5,
            ..NoiseConfig::default()
        };
        let mut gate = Circuit::new(3);
        gate.x(0).measure(1); // qubit 2 idles
        assert!(execute_in_shot(&gate, &device, &noise, &mut shot, &mut tableau, &mut rng).leaked[0]);
        let drift = shot.drift.clone();
        assert_ne!(drift[2], 1.0);

        // Still leaked in the next circuit, even with no further noise.
        let mut read = Circuit::new(3);
        read.measure(0);
        let quiet = NoiseConfig::default();
        let r = execute_in_shot(&read, &device, &quiet, &mut shot, &mut tableau, &mut rng);
        assert_eq!(r.events, ["erasure_readout qubit=0"]);
        assert_eq!(shot.drift, drift);

        // A reset ends it.
        let mut reset = Circuit::new(3);
        reset.reset(0).measure(0);
        let r = execute_in_shot(&reset, &device, &quiet, &mut shot, &mut tableau, &mut rng);
        assert!(!r.leaked[0] && r.events.is_empty());
        assert_eq!(r.measurements, [(0, 0)]);
    }

    #[test]
    fn drift_does_not_depend_on_the_number_of_qubits() {
        let noise = NoiseConfig {
            idle_decay: true,
            drift_sigma_per_us: 0.05,
            ..NoiseConfig::default()
        };
        for n in [2, 17] {
            let device = DeviceProfile::superconducting_transmon(1, n);
            let mut circuit = Circuit::new(n);
            circuit.measure(0); // the others idle
            let idle_us = schedule(&circuit, &device).total_duration_ns / 1000.0;
            let mut rng = StdRng::seed_from_u64(5);
            let shots = 4000;
            let variance = (0..shots)
                .map(|_| {
                    let mut shot = ShotState::new(n);
                    let mut tableau = StabilizerTableau::new(n);
                    execute_in_shot(&circuit, &device, &noise, &mut shot, &mut tableau, &mut rng);
                    (shot.drift[n - 1] - 1.0).powi(2)
                })
                .sum::<f64>()
                / f64::from(shots);
            let expected = 0.05f64.powi(2) * idle_us;
            assert!((variance / expected - 1.0).abs() < 0.15, "{n} qubits: {variance} instead of {expected}");
        }
    }

    #[test]
    fn once_per_shot_noise_is_drawn_once_per_shot() {
        let device = DeviceProfile::superconducting_transmon(1, 3);
        let noise = NoiseConfig {
            cosmic_ray_rate_per_shot: 1.0,
            correlated_error_groups: vec![CorrelatedErrorGroup { qubits: vec![0], probability: 1.0 }],
            ..NoiseConfig::default()
        };
        let mut plain = Circuit::new(3);
        plain.h(0);
        let marked = plain.clone().starting_round(1);
        let mut struck = [0; 4];
        for seed in 0..200 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut tableau = StabilizerTableau::new(3);
            let mut shot = ShotState::for_trial(3, 4);
            let mut groups = [0; 4];
            for (i, circuit) in [&plain, &plain, &marked, &plain].into_iter().enumerate() {
                let r = execute_in_shot(circuit, &device, &noise, &mut shot, &mut tableau, &mut rng);
                struck[i] += r.events.iter().filter(|e| e.starts_with("cosmic_ray_burst")).count();
                groups[i] = r.events.iter().filter(|e| e.starts_with("correlated_error")).count();
            }
            shot.assert_complete();
            // At the start of the shot and at the round marker.
            assert_eq!(groups, [1, 0, 1, 0]);
        }
        assert_eq!(struck.iter().sum::<usize>(), 200);
        assert!(struck.iter().all(|&n| n > 20), "{struck:?}");
    }

    #[test]
    fn a_single_circuit_draws_its_noise_in_the_same_order_as_before() {
        // Recorded before bursts and groups were tied to the shot.
        let device = DeviceProfile::superconducting_transmon(2, 3);
        let noise = NoiseConfig {
            cosmic_ray_rate_per_shot: 0.5,
            correlated_error_groups: vec![CorrelatedErrorGroup { qubits: vec![0, 4], probability: 0.5 }],
            coherent_over_rotation_rad: 1.0,
            leakage_prob_per_gate: 0.05,
            ..NoiseConfig::default()
        };
        let mut circuit = Circuit::new(6);
        for q in 0..6 {
            circuit.h(q);
        }
        circuit.syndrome_round(0).cnot(0, 1).cnot(2, 3).cnot(4, 5);
        for q in 0..6 {
            circuit.h(q).measure(q);
        }
        let mut hash = 0xcbf2_9ce4_8422_2325_u64; // FNV-1a
        for seed in 0..300 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut tableau = StabilizerTableau::new(6);
            let r = execute_on_tableau(&circuit, &device, &noise, &mut tableau, &mut rng);
            for byte in format!("{:?}{:?}{:?}", r.measurements, r.leaked, r.events).bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
        assert_eq!(hash, 17_086_293_400_540_422_503);
    }

    #[test]
    fn a_recovered_qubit_is_random_but_a_reset_one_is_not() {
        let device = DeviceProfile::superconducting_transmon(1, 1);
        let leak = NoiseConfig { leakage_prob_per_gate: 1.0, ..NoiseConfig::default() };
        let recover = NoiseConfig { leakage_reset_prob_per_round: 1.0, ..NoiseConfig::default() };
        let mut flip = Circuit::new(1);
        flip.x(0);
        // Outcomes in the Z and in the X basis of a qubit that leaked in |1>.
        for x_basis in [false, true] {
            let mut read = Circuit::new(1);
            read.syndrome_round(0);
            if x_basis {
                read.h(0);
            }
            read.measure(0);
            let mut reset = Circuit::new(1);
            reset.reset(0).syndrome_round(0).measure(0);
            let mut ones = 0;
            for seed in 0..1000 {
                let mut rng = StdRng::seed_from_u64(seed);
                let mut tableau = StabilizerTableau::new(1);
                let mut shot = ShotState::for_trial(1, 2);
                if x_basis {
                    tableau.h(0); // the flip leaves |+> alone
                }
                execute_in_shot(&flip, &device, &leak, &mut shot, &mut tableau, &mut rng);
                let (mut shot2, mut tableau2) = (shot.clone(), tableau.clone());
                let r = execute_in_shot(&read, &device, &recover, &mut shot, &mut tableau, &mut rng);
                assert_eq!(r.events, ["syndrome_round 0", "leakage_recovery qubit=0 depolarized"]);
                ones += usize::from(r.measurements[0].1);
                let r = execute_in_shot(&reset, &device, &recover, &mut shot2, &mut tableau2, &mut rng);
                assert_eq!((r.events.len(), r.measurements[0]), (1, (0, 0)));
            }
            assert!((400..600).contains(&ones), "x_basis={x_basis}: {ones}");
        }
    }

    #[test]
    fn a_marker_acts_between_the_gates_around_it() {
        // Qubit 1 leaks in the CNOT before the marker and is read out after it.
        let device = DeviceProfile::superconducting_transmon(1, 2);
        let noise = NoiseConfig {
            leakage_prob_per_gate: 1.0,
            leakage_reset_prob_per_round: 1.0,
            ..NoiseConfig::default()
        };
        let mut circuit = Circuit::new(2);
        circuit.cnot(0, 1).syndrome_round(0).measure(1);
        let mut tableau = StabilizerTableau::new(2);
        let mut rng = StdRng::seed_from_u64(4);
        let r = execute_on_tableau(&circuit, &device, &noise, &mut tableau, &mut rng);
        let kinds: Vec<&str> = r.events.iter().filter_map(|e| e.split(' ').next()).collect();
        assert_eq!(kinds, ["leakage", "leakage", "syndrome_round", "leakage_recovery", "leakage_recovery"]);
        assert_eq!(r.leaked, [false, false]);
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

    #[test]
    fn device_fidelity_fields_inject_gate_readout_reset_and_thermal_errors() {
        let mut device = DeviceProfile::superconducting_transmon(1, 1);
        device.gate_fidelities.insert("x".into(), 0.0);
        device.measurement_fidelity = 0.0;
        device.reset_fidelity = 0.0;
        device.temperature_mk = 10_000.0;
        device.frequency_ghz = 0.1;

        let mut circuit = Circuit::new(1);
        circuit.reset(0).x(0).measure(0);
        let noise = NoiseConfig {
            gate_fidelity_errors: true,
            readout_errors: true,
            reset_errors: true,
            thermal_excitation: true,
            ..NoiseConfig::default()
        };
        let mut rng = StdRng::seed_from_u64(3);
        let mut tableau = StabilizerTableau::new(1);
        let result = execute_on_tableau(&circuit, &device, &noise, &mut tableau, &mut rng);
        assert!(result.events.iter().any(|e| e.starts_with("gate_error")));
        assert!(result.events.iter().any(|e| e.starts_with("readout_error")));
        assert!(result.events.iter().any(|e| e.starts_with("reset_error")));
        assert!(thermal_excited_population(5.0, 15.0) < 1e-6);
        assert!(thermal_excited_population(5.0, 500.0) > 0.1);
    }

    /// Compares the estimate with how often qubits that should read 0 read 1.
    #[test]
    fn estimated_flip_rates_match_the_simulation() {
        let mut device = DeviceProfile::superconducting_transmon(1, 3);
        device.gate_fidelities.insert("cx".into(), 0.95);
        device.gate_fidelities.insert("sx".into(), 0.97);
        device.reset_fidelity = 0.93;
        device.temperature_mk = 120.0;
        device.t1_us = 20.0;
        device.t2_us = 15.0;
        device.pulse_timing_jitter_ns = 2.0;
        let quiet = NoiseConfig::default;
        let noises = [
            quiet(),
            NoiseConfig { gate_fidelity_errors: true, ..quiet() },
            NoiseConfig { readout_errors: true, ..quiet() },
            NoiseConfig { reset_errors: true, ..quiet() },
            NoiseConfig { thermal_excitation: true, ..quiet() },
            NoiseConfig { idle_decay: true, ..quiet() },
            NoiseConfig { coherent_over_rotation_rad: 0.4, ..quiet() },
            NoiseConfig { pulse_jitter_scale: 1.0, ..quiet() },
            NoiseConfig { leakage_prob_per_gate: 0.03, ..quiet() },
            NoiseConfig {
                correlated_error_groups: vec![CorrelatedErrorGroup { qubits: vec![1], probability: 0.1 }],
                ..quiet()
            },
        ];
        // One Z-basis and one X-basis measurement. Only the qubit itself is noisy in the
        // estimate, so no gate may carry an error over: the second one acts on fresh qubits.
        let mut z = Circuit::new(3);
        z.reset(1).syndrome_round(1).cnot(1, 0).measure(1);
        let mut x = Circuit::new(3);
        x.reset(1).h(1).syndrome_round(1).h(1).measure(1);
        let shots = 20_000;
        for noise in &noises {
            for circuit in [&z, &x] {
                let mut rng = StdRng::seed_from_u64(11);
                let ones = (0..shots)
                    .filter(|_| {
                        let mut tableau = StabilizerTableau::new(3);
                        let run = execute_on_tableau(circuit, &device, noise, &mut tableau, &mut rng);
                        run.measurements[0].1 == 1
                    })
                    .count();
                let (seen, want) = (ones as f64 / shots as f64, estimate_flip_rates(circuit, &device, noise)[1].bit);
                assert!((seen - want).abs() < 0.008, "{noise:?}: {seen} {want}");
            }
        }
    }

    #[test]
    fn frequency_detuning_suppresses_crosstalk() {
        let mut device = DeviceProfile::superconducting_transmon(2, 2);
        device.frequency_ghz = 5.0;
        device.frequency_ghz_overrides.insert(1, 5.0);
        device.frequency_ghz_overrides.insert(2, 7.0); // 2 GHz detuned
        device.frequency_ghz_overrides.insert(3, 7.0); // detune (1, 3) pair too
        let mut circuit = Circuit::new(4);
        circuit.h(2).cnot(0, 1).cnot(2, 3).barrier(vec![]).measure(2);
        let noise = NoiseConfig {
            crosstalk_strength_rad: std::f64::consts::PI,
            ..NoiseConfig::default()
        };
        let mut hits = 0usize;
        for seed in 0..40u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut tableau = StabilizerTableau::new(4);
            let r = execute_on_tableau(&circuit, &device, &noise, &mut tableau, &mut rng);
            hits += r.events.iter().filter(|e| e.starts_with("crosstalk")).count();
        }
        assert!(hits < 10, "expected strong frequency detuning to suppress crosstalk, got {hits}");
    }
}
