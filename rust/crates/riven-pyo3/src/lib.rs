//! PyO3 bindings exposing the Rust core (stabilizer simulation, QEC codes,
//! decoders, hardware profiles, experiment orchestration) to Python as
//! `riven_rust`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;
use riven_stabilizer::StabilizerTableau;

/// One (gate_name, qubits) pair per instruction, for `circuit_diagram`.
type CircuitInstructions = Vec<(String, Vec<usize>)>;

fn validate_probability(p: f64, name: &str) -> PyResult<()> {
    if !(0.0..=1.0).contains(&p) {
        return Err(PyValueError::new_err(format!(
            "{name}: probability must be in [0, 1], got {p}"
        )));
    }
    Ok(())
}

fn validate_probabilities(ps: &[f64], name: &str) -> PyResult<()> {
    for &p in ps {
        validate_probability(p, name)?;
    }
    Ok(())
}

fn validate_positive(val: usize, name: &str) -> PyResult<()> {
    if val == 0 {
        return Err(PyValueError::new_err(format!("{name} must be > 0")));
    }
    Ok(())
}

fn parse_decoder(s: &str) -> PyResult<riven_qec::DecoderChoice> {
    match s {
        "mwpm" => Ok(riven_qec::DecoderChoice::Mwpm),
        "union_find" => Ok(riven_qec::DecoderChoice::UnionFind),
        "belief_propagation" => Ok(riven_qec::DecoderChoice::BeliefPropagation),
        other => Err(PyValueError::new_err(format!(
            "unknown decoder '{other}' (expected 'mwpm', 'union_find', or 'belief_propagation')"
        ))),
    }
}

fn parse_code_kind(code: &str, distance: usize, decoder: &str) -> PyResult<riven_experiments::CodeKind> {
    match code {
        "bit_flip" => Ok(riven_experiments::CodeKind::BitFlipRepetition),
        "phase_flip" => Ok(riven_experiments::CodeKind::PhaseFlipRepetition),
        "shor9" => Ok(riven_experiments::CodeKind::Shor9),
        "steane7" => Ok(riven_experiments::CodeKind::Steane7),
        "surface" => {
            if distance < 2 {
                return Err(PyValueError::new_err(
                    "surface code distance must be >= 2",
                ));
            }
            Ok(riven_experiments::CodeKind::Surface {
                distance,
                decoder: parse_decoder(decoder)?,
            })
        }
        other => Err(PyValueError::new_err(format!("unknown code '{other}'"))),
    }
}

#[pyclass(name = "StabilizerTableau")]
struct PyStabilizerTableau {
    inner: StabilizerTableau,
    rng: StdRng,
}

#[pymethods]
impl PyStabilizerTableau {
    #[new]
    #[pyo3(signature = (num_qubits, seed=0))]
    fn new(num_qubits: usize, seed: u64) -> Self {
        Self {
            inner: StabilizerTableau::new(num_qubits),
            rng: StdRng::seed_from_u64(seed),
        }
    }

    fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    fn check_q(&self, q: usize) -> PyResult<()> {
        if q >= self.inner.num_qubits() {
            return Err(PyValueError::new_err(format!(
                "qubit index {q} out of range for {}-qubit tableau",
                self.inner.num_qubits()
            )));
        }
        Ok(())
    }

    fn h(&mut self, q: usize) -> PyResult<()> {
        self.check_q(q)?;
        self.inner.h(q);
        Ok(())
    }
    fn s(&mut self, q: usize) -> PyResult<()> {
        self.check_q(q)?;
        self.inner.s(q);
        Ok(())
    }
    fn sdg(&mut self, q: usize) -> PyResult<()> {
        self.check_q(q)?;
        self.inner.sdg(q);
        Ok(())
    }
    fn cnot(&mut self, control: usize, target: usize) -> PyResult<()> {
        self.check_q(control)?;
        self.check_q(target)?;
        if control == target {
            return Err(PyValueError::new_err("CNOT control and target must differ"));
        }
        self.inner.cnot(control, target);
        Ok(())
    }
    fn cz(&mut self, a: usize, b: usize) -> PyResult<()> {
        self.check_q(a)?;
        self.check_q(b)?;
        if a == b {
            return Err(PyValueError::new_err("CZ qubits must differ"));
        }
        self.inner.cz(a, b);
        Ok(())
    }
    fn swap(&mut self, a: usize, b: usize) -> PyResult<()> {
        self.check_q(a)?;
        self.check_q(b)?;
        self.inner.swap(a, b);
        Ok(())
    }
    fn x(&mut self, q: usize) -> PyResult<()> {
        self.check_q(q)?;
        self.inner.x_gate(q);
        Ok(())
    }
    fn y(&mut self, q: usize) -> PyResult<()> {
        self.check_q(q)?;
        self.inner.y_gate(q);
        Ok(())
    }
    fn z(&mut self, q: usize) -> PyResult<()> {
        self.check_q(q)?;
        self.inner.z_gate(q);
        Ok(())
    }
    fn measure(&mut self, q: usize) -> PyResult<u8> {
        self.check_q(q)?;
        Ok(self.inner.measure(q, &mut self.rng))
    }
    fn stabilizers(&self) -> Vec<String> {
        self.inner.stabilizers()
    }
}

#[pyclass(name = "TrialResult", skip_from_py_object)]
#[derive(Clone)]
struct PyTrialResult {
    #[pyo3(get)]
    logical_bit_in: bool,
    #[pyo3(get)]
    logical_bit_out: bool,
    #[pyo3(get)]
    syndrome: (bool, bool),
    #[pyo3(get)]
    correction: Option<usize>,
    #[pyo3(get)]
    logical_error: bool,
}

#[pyfunction]
fn run_bit_flip_trial(p: f64, seed: u64) -> PyResult<PyTrialResult> {
    validate_probability(p, "run_bit_flip_trial")?;
    let mut rng = StdRng::seed_from_u64(seed);
    let r = riven_qec::run_bit_flip_trial(p, &mut rng);
    Ok(PyTrialResult {
        logical_bit_in: r.logical_bit_in,
        logical_bit_out: r.logical_bit_out,
        syndrome: r.syndrome,
        correction: r.correction,
        logical_error: r.logical_error(),
    })
}

#[pyfunction]
fn run_phase_flip_trial(p: f64, seed: u64) -> PyResult<PyTrialResult> {
    validate_probability(p, "run_phase_flip_trial")?;
    let mut rng = StdRng::seed_from_u64(seed);
    let r = riven_qec::run_phase_flip_trial(p, &mut rng);
    Ok(PyTrialResult {
        logical_bit_in: r.logical_bit_in,
        logical_bit_out: r.logical_bit_out,
        syndrome: r.syndrome,
        correction: r.correction,
        logical_error: r.logical_error(),
    })
}

#[pyclass(name = "ShorTrialResult", skip_from_py_object)]
#[derive(Clone)]
struct PyShorTrialResult {
    #[pyo3(get)]
    logical_bit_in: bool,
    #[pyo3(get)]
    logical_bit_out: bool,
    #[pyo3(get)]
    logical_error: bool,
    #[pyo3(get)]
    outer_syndrome: (bool, bool),
    #[pyo3(get)]
    inner_syndromes: Vec<(bool, bool)>,
}

#[pyfunction]
fn run_shor_trial(p: f64, seed: u64) -> PyResult<PyShorTrialResult> {
    validate_probability(p, "run_shor_trial")?;
    let mut rng = StdRng::seed_from_u64(seed);
    let r = riven_qec::run_shor_trial(p, &mut rng);
    Ok(PyShorTrialResult {
        logical_bit_in: r.logical_bit_in,
        logical_bit_out: r.logical_bit_out,
        logical_error: r.logical_error(),
        outer_syndrome: r.outer_syndrome,
        inner_syndromes: r.inner_syndromes.to_vec(),
    })
}

#[pyclass(name = "SteaneTrialResult", skip_from_py_object)]
#[derive(Clone)]
struct PySteaneTrialResult {
    #[pyo3(get)]
    logical_bit_in: bool,
    #[pyo3(get)]
    logical_bit_out: bool,
    #[pyo3(get)]
    logical_error: bool,
    #[pyo3(get)]
    x_syndrome: [bool; 3],
    #[pyo3(get)]
    z_syndrome: [bool; 3],
}

#[pyfunction]
fn run_steane_trial(p: f64, seed: u64) -> PyResult<PySteaneTrialResult> {
    validate_probability(p, "run_steane_trial")?;
    let mut rng = StdRng::seed_from_u64(seed);
    let r = riven_qec::run_steane_trial(p, &mut rng);
    Ok(PySteaneTrialResult {
        logical_bit_in: r.logical_bit_in,
        logical_bit_out: r.logical_bit_out,
        logical_error: r.logical_error(),
        x_syndrome: r.x_syndrome.into(),
        z_syndrome: r.z_syndrome.into(),
    })
}

#[pyclass(name = "SweepPoint", skip_from_py_object)]
#[derive(Clone)]
struct PySweepPoint {
    #[pyo3(get)]
    physical_error_rate: f64,
    #[pyo3(get)]
    trials: usize,
    #[pyo3(get)]
    logical_failures: usize,
    #[pyo3(get)]
    logical_error_rate: f64,
    #[pyo3(get)]
    analytic_logical_error_rate: f64,
}

#[pyfunction]
fn run_bit_flip_threshold_sweep(
    physical_error_rates: Vec<f64>,
    trials_per_point: usize,
    seed: u64,
) -> PyResult<Vec<PySweepPoint>> {
    validate_probabilities(&physical_error_rates, "run_bit_flip_threshold_sweep")?;
    validate_positive(trials_per_point, "trials_per_point")?;
    Ok(
        riven_experiments::run_bit_flip_threshold_sweep(&physical_error_rates, trials_per_point, seed)
            .into_iter()
            .map(|p| PySweepPoint {
                physical_error_rate: p.physical_error_rate,
                trials: p.trials,
                logical_failures: p.logical_failures,
                logical_error_rate: p.logical_error_rate,
                analytic_logical_error_rate: p.analytic_logical_error_rate,
            })
            .collect(),
    )
}

#[pyfunction]
fn analytic_logical_error_rate(p: f64) -> f64 {
    riven_qec::analytic_logical_error_rate(p)
}

#[pyclass(name = "GenericSweepPoint", skip_from_py_object)]
#[derive(Clone)]
struct PyGenericSweepPoint {
    #[pyo3(get)]
    code: String,
    #[pyo3(get)]
    physical_error_rate: f64,
    #[pyo3(get)]
    trials: usize,
    #[pyo3(get)]
    logical_failures: usize,
    #[pyo3(get)]
    logical_error_rate: f64,
    #[pyo3(get)]
    analytic_logical_error_rate: Option<f64>,
}

impl From<riven_experiments::GenericSweepPoint> for PyGenericSweepPoint {
    fn from(p: riven_experiments::GenericSweepPoint) -> Self {
        Self {
            code: p.code,
            physical_error_rate: p.physical_error_rate,
            trials: p.trials,
            logical_failures: p.logical_failures,
            logical_error_rate: p.logical_error_rate,
            analytic_logical_error_rate: p.analytic_logical_error_rate,
        }
    }
}

/// `code` is one of "bit_flip", "phase_flip", "shor9", "steane7", "surface"
/// (the latter using `distance`/`decoder`); `decoder` is "mwpm",
/// "union_find", or "belief_propagation".
#[pyfunction]
#[pyo3(signature = (code, physical_error_rates, trials_per_point, seed, distance=3, decoder="union_find"))]
fn run_code_sweep(
    code: &str,
    physical_error_rates: Vec<f64>,
    trials_per_point: usize,
    seed: u64,
    distance: usize,
    decoder: &str,
) -> PyResult<Vec<PyGenericSweepPoint>> {
    validate_probabilities(&physical_error_rates, "run_code_sweep")?;
    validate_positive(trials_per_point, "trials_per_point")?;
    let kind = parse_code_kind(code, distance, decoder)?;
    Ok(
        riven_experiments::run_code_sweep(&kind, &physical_error_rates, trials_per_point, seed)
            .into_iter()
            .map(Into::into)
            .collect(),
    )
}

#[pyfunction]
#[pyo3(signature = (distances, physical_error_rates, trials_per_point, seed, decoder="union_find"))]
fn run_surface_distance_sweep(
    distances: Vec<usize>,
    physical_error_rates: Vec<f64>,
    trials_per_point: usize,
    seed: u64,
    decoder: &str,
) -> PyResult<Vec<PyGenericSweepPoint>> {
    validate_probabilities(&physical_error_rates, "run_surface_distance_sweep")?;
    validate_positive(trials_per_point, "trials_per_point")?;
    for &d in &distances {
        if d < 2 {
            return Err(PyValueError::new_err(
                "surface code distance must be >= 2",
            ));
        }
    }
    let dec = parse_decoder(decoder)?;
    Ok(riven_experiments::run_surface_distance_sweep(
        &distances,
        &physical_error_rates,
        trials_per_point,
        dec,
        seed,
    )
    .into_iter()
    .map(Into::into)
    .collect())
}

#[pyfunction]
#[pyo3(signature = (distance, rounds, physical_error_rates, trials_per_point, seed, decoder="union_find"))]
fn run_surface_multiround_sweep(
    distance: usize,
    rounds: usize,
    physical_error_rates: Vec<f64>,
    trials_per_point: usize,
    seed: u64,
    decoder: &str,
) -> PyResult<Vec<PyGenericSweepPoint>> {
    if distance < 2 {
        return Err(PyValueError::new_err("surface code distance must be >= 2"));
    }
    validate_positive(rounds, "rounds")?;
    validate_probabilities(&physical_error_rates, "run_surface_multiround_sweep")?;
    validate_positive(trials_per_point, "trials_per_point")?;
    let dec = parse_decoder(decoder)?;
    Ok(riven_experiments::run_surface_multiround_sweep(
        distance,
        dec,
        rounds,
        &physical_error_rates,
        trials_per_point,
        seed,
    )
    .into_iter()
    .map(Into::into)
    .collect())
}

#[pyclass(name = "SurfaceTrialResult", skip_from_py_object)]
#[derive(Clone)]
struct PySurfaceTrialResult {
    #[pyo3(get)]
    distance: usize,
    #[pyo3(get)]
    logical_bit_in: bool,
    #[pyo3(get)]
    logical_bit_out: bool,
    #[pyo3(get)]
    logical_error: bool,
    #[pyo3(get)]
    num_x_defects: usize,
    #[pyo3(get)]
    num_z_defects: usize,
    #[pyo3(get)]
    rounds: usize,
    #[pyo3(get)]
    num_measurement_blips: usize,
    #[pyo3(get)]
    x_defect_history: Vec<Vec<usize>>,
    #[pyo3(get)]
    z_defect_history: Vec<Vec<usize>>,
    /// (ancilla_a, ancilla_b_or_none) pairs: the X-check decoder's actual
    /// matching from the final decode round, for drawing decoder-decision
    /// edges on the lattice. `ancilla_b_or_none` is `None` for a match to
    /// the virtual boundary.
    #[pyo3(get)]
    x_matched_pairs: Vec<(usize, Option<usize>)>,
    #[pyo3(get)]
    z_matched_pairs: Vec<(usize, Option<usize>)>,
}

impl From<riven_qec::SurfaceTrialResult> for PySurfaceTrialResult {
    fn from(r: riven_qec::SurfaceTrialResult) -> Self {
        Self {
            distance: r.distance,
            logical_bit_in: r.logical_bit_in,
            logical_bit_out: r.logical_bit_out,
            logical_error: r.logical_error(),
            num_x_defects: r.num_x_defects,
            num_z_defects: r.num_z_defects,
            rounds: r.rounds,
            num_measurement_blips: r.num_measurement_blips,
            x_defect_history: r.x_defect_history,
            z_defect_history: r.z_defect_history,
            x_matched_pairs: r.x_matched_pairs,
            z_matched_pairs: r.z_matched_pairs,
        }
    }
}

/// A distance-`d` rotated surface code lattice with its decoding graphs
/// pre-built, so repeated `run_trial` calls (e.g. across a whole Monte
/// Carlo sweep, or one-at-a-time from the UI) don't pay lattice/graph
/// construction cost every time. Also exposes the raw check layout for
/// visualization (lattice diagrams, syndrome overlays).
#[pyclass(name = "SurfaceCodeLattice")]
struct PySurfaceLattice {
    ctx: riven_qec::SurfaceCodeContext,
}

#[pymethods]
impl PySurfaceLattice {
    #[new]
    fn new(distance: usize) -> PyResult<Self> {
        if distance < 2 {
            return Err(PyValueError::new_err(
                "surface code distance must be >= 2",
            ));
        }
        Ok(Self {
            ctx: riven_qec::SurfaceCodeContext::new(distance),
        })
    }

    #[getter]
    fn distance(&self) -> usize {
        self.ctx.lattice.distance
    }
    #[getter]
    fn num_data(&self) -> usize {
        self.ctx.lattice.num_data
    }
    #[getter]
    fn num_ancilla(&self) -> usize {
        self.ctx.lattice.num_ancilla
    }
    #[getter]
    fn logical_x(&self) -> Vec<usize> {
        self.ctx.lattice.logical_x.clone()
    }
    #[getter]
    fn logical_z(&self) -> Vec<usize> {
        self.ctx.lattice.logical_z.clone()
    }

    /// One (kind, ancilla_qubit, data_qubits, row, col) tuple per
    /// stabilizer check, for drawing the lattice.
    fn checks(&self) -> Vec<(String, usize, Vec<usize>, i32, i32)> {
        self.ctx
            .lattice
            .checks
            .iter()
            .map(|c| {
                let kind = match c.kind {
                    riven_qec::CheckKind::X => "X",
                    riven_qec::CheckKind::Z => "Z",
                };
                (
                    kind.to_string(),
                    c.ancilla,
                    c.data_qubits.clone(),
                    c.position.0,
                    c.position.1,
                )
            })
            .collect()
    }

    #[pyo3(signature = (p, seed, decoder="union_find"))]
    fn run_trial(&self, p: f64, seed: u64, decoder: &str) -> PyResult<PySurfaceTrialResult> {
        validate_probability(p, "run_trial")?;
        let dec = parse_decoder(decoder)?;
        let mut rng = StdRng::seed_from_u64(seed);
        Ok(riven_qec::run_surface_code_trial(&self.ctx, p, dec, &mut rng).into())
    }

    #[pyo3(signature = (p, seed, rounds, decoder="union_find"))]
    fn run_multiround_trial(
        &self,
        p: f64,
        seed: u64,
        rounds: usize,
        decoder: &str,
    ) -> PyResult<PySurfaceTrialResult> {
        validate_probability(p, "run_multiround_trial")?;
        validate_positive(rounds, "rounds")?;
        let dec = parse_decoder(decoder)?;
        let mut rng = StdRng::seed_from_u64(seed);
        Ok(
            riven_qec::run_surface_code_trial_multiround(&self.ctx, p, dec, rounds, &mut rng)
                .into(),
        )
    }
}

#[pyclass(name = "DeviceProfile", skip_from_py_object)]
#[derive(Clone)]
struct PyDeviceProfile {
    inner: riven_hardware::DeviceProfile,
}

#[pymethods]
impl PyDeviceProfile {
    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }
    #[getter]
    fn num_qubits(&self) -> usize {
        self.inner.num_qubits
    }
    #[getter]
    fn t1_us(&self) -> f64 {
        self.inner.t1_us
    }
    #[getter]
    fn t2_us(&self) -> f64 {
        self.inner.t2_us
    }
    #[getter]
    fn frequency_ghz(&self) -> f64 {
        self.inner.frequency_ghz
    }
    #[getter]
    fn measurement_fidelity(&self) -> f64 {
        self.inner.measurement_fidelity
    }
    #[getter]
    fn reset_fidelity(&self) -> f64 {
        self.inner.reset_fidelity
    }
    #[getter]
    fn temperature_mk(&self) -> f64 {
        self.inner.temperature_mk
    }
    #[getter]
    fn native_gate_set(&self) -> Vec<String> {
        self.inner.native_gate_set.clone()
    }
    #[getter]
    fn connectivity(&self) -> Vec<(usize, usize)> {
        self.inner.connectivity.clone()
    }
    #[getter]
    fn pulse_timing_jitter_ns(&self) -> f64 {
        self.inner.pulse_timing_jitter_ns
    }
    #[getter]
    fn readout_duration_ns(&self) -> f64 {
        self.inner.readout_duration_ns
    }

    fn gate_duration_ns(&self, gate: &str) -> f64 {
        self.inner.gate_duration_ns(gate)
    }
    fn gate_fidelity(&self, gate: &str) -> f64 {
        self.inner.gate_fidelity(gate)
    }
    fn neighbors(&self, qubit: usize) -> Vec<usize> {
        self.inner.neighbors(qubit)
    }
}

#[pyclass(name = "NoiseConfig", skip_from_py_object)]
#[derive(Clone)]
struct PyNoiseConfig {
    inner: riven_circuit::NoiseConfig,
}

#[pymethods]
impl PyNoiseConfig {
    #[new]
    #[pyo3(signature = (
        idle_decay=false,
        coherent_over_rotation_rad=0.0,
        leakage_prob_per_gate=0.0,
        leakage_reset_prob_per_round=0.0,
        drift_sigma_per_us=0.0,
        correlated_error_groups=Vec::new(),
        crosstalk_strength_rad=0.0,
        pulse_jitter_scale=0.0,
        cosmic_ray_rate_per_shot=0.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        idle_decay: bool,
        coherent_over_rotation_rad: f64,
        leakage_prob_per_gate: f64,
        leakage_reset_prob_per_round: f64,
        drift_sigma_per_us: f64,
        correlated_error_groups: Vec<(Vec<usize>, f64)>,
        crosstalk_strength_rad: f64,
        pulse_jitter_scale: f64,
        cosmic_ray_rate_per_shot: f64,
    ) -> Self {
        Self {
            inner: riven_circuit::NoiseConfig {
                idle_decay,
                coherent_over_rotation_rad,
                leakage_prob_per_gate,
                leakage_reset_prob_per_round,
                drift_sigma_per_us,
                correlated_error_groups: correlated_error_groups
                    .into_iter()
                    .map(
                        |(qubits, probability)| riven_circuit::CorrelatedErrorGroup {
                            qubits,
                            probability,
                        },
                    )
                    .collect(),
                crosstalk_strength_rad,
                pulse_jitter_scale,
                cosmic_ray_rate_per_shot,
            },
        }
    }

    #[getter]
    fn idle_decay(&self) -> bool {
        self.inner.idle_decay
    }
    #[getter]
    fn coherent_over_rotation_rad(&self) -> f64 {
        self.inner.coherent_over_rotation_rad
    }
    #[getter]
    fn leakage_prob_per_gate(&self) -> f64 {
        self.inner.leakage_prob_per_gate
    }
    #[getter]
    fn leakage_reset_prob_per_round(&self) -> f64 {
        self.inner.leakage_reset_prob_per_round
    }
    #[getter]
    fn drift_sigma_per_us(&self) -> f64 {
        self.inner.drift_sigma_per_us
    }
    #[getter]
    fn crosstalk_strength_rad(&self) -> f64 {
        self.inner.crosstalk_strength_rad
    }
    #[getter]
    fn pulse_jitter_scale(&self) -> f64 {
        self.inner.pulse_jitter_scale
    }
    #[getter]
    fn cosmic_ray_rate_per_shot(&self) -> f64 {
        self.inner.cosmic_ray_rate_per_shot
    }
    #[getter]
    fn correlated_error_groups(&self) -> Vec<(Vec<usize>, f64)> {
        self.inner
            .correlated_error_groups
            .iter()
            .map(|g| (g.qubits.clone(), g.probability))
            .collect()
    }
}

/// `code` is one of "bit_flip", "phase_flip", "shor9", "steane7", "surface"
/// (the latter using `distance`/`decoder`); `decoder` is "mwpm",
/// "union_find", or "belief_propagation". `device` must have at least as many qubits as the code
/// needs (5 / 5 / 17 / 13 / `2*distance^2 - 1`).
#[pyfunction]
#[pyo3(signature = (code, physical_error_rates, trials_per_point, seed, device, noise, distance=3, decoder="union_find"))]
#[allow(clippy::too_many_arguments)]
fn run_code_sweep_with_noise(
    code: &str,
    physical_error_rates: Vec<f64>,
    trials_per_point: usize,
    seed: u64,
    device: PyRef<'_, PyDeviceProfile>,
    noise: PyRef<'_, PyNoiseConfig>,
    distance: usize,
    decoder: &str,
) -> PyResult<Vec<PyGenericSweepPoint>> {
    validate_probabilities(&physical_error_rates, "run_code_sweep_with_noise")?;
    validate_positive(trials_per_point, "trials_per_point")?;
    let kind = parse_code_kind(code, distance, decoder)?;
    let needed = match &kind {
        riven_experiments::CodeKind::BitFlipRepetition
        | riven_experiments::CodeKind::PhaseFlipRepetition => 5,
        riven_experiments::CodeKind::Shor9 => 17,
        riven_experiments::CodeKind::Steane7 => 13,
        riven_experiments::CodeKind::Surface { distance, .. } => 2 * distance * distance - 1,
    };
    if device.inner.num_qubits < needed {
        return Err(PyValueError::new_err(format!(
            "device has {} qubits, {} needs {needed}",
            device.inner.num_qubits, code
        )));
    }
    Ok(riven_experiments::run_code_sweep_with_noise(
        &kind,
        &physical_error_rates,
        trials_per_point,
        seed,
        &device.inner,
        &noise.inner,
    )
    .into_iter()
    .map(Into::into)
    .collect())
}

/// Fixed deterministic circuit spanning every phase of `code`'s trial
/// (with all-zero syndrome for correction rounds): `(num_qubits, [(gate_name, qubits), ...])`.
#[pyfunction]
#[pyo3(signature = (code, distance=3, decoder="union_find"))]
fn circuit_diagram(
    code: &str,
    distance: usize,
    decoder: &str,
) -> PyResult<(usize, CircuitInstructions)> {
    let circuit = match code {
        "bit_flip" => {
            riven_qec::logical_qubit::representative_circuit(&riven_qec::BitFlipCode, 0.0)
        }
        "phase_flip" => {
            riven_qec::logical_qubit::representative_circuit(&riven_qec::PhaseFlipCode, 0.0)
        }
        "shor9" => riven_qec::logical_qubit::representative_circuit(&riven_qec::ShorCode, 0.0),
        "steane7" => riven_qec::logical_qubit::representative_circuit(&riven_qec::SteaneCode, 0.0),
        "surface" => {
            if distance < 2 {
                return Err(PyValueError::new_err(
                    "surface code distance must be >= 2",
                ));
            }
            let ctx = riven_qec::SurfaceCodeContext::new(distance);
            let surface_code = riven_qec::SurfaceCode {
                ctx: &ctx,
                decoder: parse_decoder(decoder)?,
            };
            riven_qec::logical_qubit::representative_circuit(&surface_code, 0.0)
        }
        other => return Err(PyValueError::new_err(format!("unknown code '{other}'"))),
    };
    let described = circuit.instructions.iter().map(|i| i.describe()).collect();
    Ok((circuit.num_qubits, described))
}

#[pyfunction]
fn superconducting_transmon(rows: usize, cols: usize) -> PyResult<PyDeviceProfile> {
    validate_positive(rows, "rows")?;
    validate_positive(cols, "cols")?;
    Ok(PyDeviceProfile {
        inner: riven_hardware::DeviceProfile::superconducting_transmon(rows, cols),
    })
}
#[pyfunction]
fn trapped_ion(n: usize) -> PyResult<PyDeviceProfile> {
    validate_positive(n, "n")?;
    Ok(PyDeviceProfile {
        inner: riven_hardware::DeviceProfile::trapped_ion(n),
    })
}
#[pyfunction]
fn neutral_atom(n: usize) -> PyResult<PyDeviceProfile> {
    validate_positive(n, "n")?;
    Ok(PyDeviceProfile {
        inner: riven_hardware::DeviceProfile::neutral_atom(n),
    })
}
#[pyfunction]
fn spin_qubit(n: usize) -> PyResult<PyDeviceProfile> {
    validate_positive(n, "n")?;
    Ok(PyDeviceProfile {
        inner: riven_hardware::DeviceProfile::spin_qubit(n),
    })
}
#[pyfunction]
fn photonic_device(n: usize) -> PyResult<PyDeviceProfile> {
    validate_positive(n, "n")?;
    Ok(PyDeviceProfile {
        inner: riven_hardware::DeviceProfile::photonic(n),
    })
}

#[pymodule]
fn riven_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStabilizerTableau>()?;
    m.add_class::<PyTrialResult>()?;
    m.add_class::<PyShorTrialResult>()?;
    m.add_class::<PySteaneTrialResult>()?;
    m.add_class::<PySweepPoint>()?;
    m.add_class::<PyGenericSweepPoint>()?;
    m.add_class::<PySurfaceTrialResult>()?;
    m.add_class::<PySurfaceLattice>()?;
    m.add_class::<PyDeviceProfile>()?;
    m.add_class::<PyNoiseConfig>()?;
    m.add_function(wrap_pyfunction!(run_bit_flip_trial, m)?)?;
    m.add_function(wrap_pyfunction!(run_phase_flip_trial, m)?)?;
    m.add_function(wrap_pyfunction!(run_shor_trial, m)?)?;
    m.add_function(wrap_pyfunction!(run_steane_trial, m)?)?;
    m.add_function(wrap_pyfunction!(run_bit_flip_threshold_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(run_code_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(run_code_sweep_with_noise, m)?)?;
    m.add_function(wrap_pyfunction!(run_surface_distance_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(run_surface_multiround_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(circuit_diagram, m)?)?;
    m.add_function(wrap_pyfunction!(analytic_logical_error_rate, m)?)?;
    m.add_function(wrap_pyfunction!(superconducting_transmon, m)?)?;
    m.add_function(wrap_pyfunction!(trapped_ion, m)?)?;
    m.add_function(wrap_pyfunction!(neutral_atom, m)?)?;
    m.add_function(wrap_pyfunction!(spin_qubit, m)?)?;
    m.add_function(wrap_pyfunction!(photonic_device, m)?)?;
    Ok(())
}
