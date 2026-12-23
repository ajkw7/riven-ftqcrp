//! Bindings for general CSS codes, circuit simulation, fault propagation, and
//! computing with logical qubits. Results are plain dicts and lists.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::rngs::StdRng;
use rand::SeedableRng;
use riven_circuit::{Circuit, Instruction};
use riven_experiments::CssDecoder;
use riven_logical::spacetime::FaultModel;
use riven_logical::{braid, circuit_level, magic, patch, resources, spacetime};
use riven_qec::CssCode;
use riven_sim::{run_circuit, trace_circuit, Backend, BackendChoice, MpsOptions, SimOptions};
use riven_syndrome::fault_prop::{Pauli, PropagatedFault};
use riven_syndrome::{CircuitNoise, ExtractionExperiment};

use crate::decoding::PyFaultModel;
use crate::{no_panic, validate_positive, validate_probabilities, validate_probability, CircuitInstructions, PyGenericSweepPoint};

fn err(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

/// `size` is the distance, or the torus side for the toric code; the qLDPC codes have a fixed size.
fn css_code(name: &str, size: usize) -> PyResult<CssCode> {
    let need = |ok: bool, what: &str| if ok { Ok(()) } else { Err(err(format!("{name}: size must be {what}, got {size}"))) };
    Ok(match name {
        "rotated_surface" | "xzzx" | "toric" => {
            need((2..=15).contains(&size), "between 2 and 15")?;
            match name {
                "xzzx" => CssCode::xzzx(size),
                "toric" => CssCode::toric(size),
                _ => CssCode::rotated_surface(size),
            }
        }
        "color_666" => {
            need((3..=15).contains(&size) && size % 2 == 1, "odd and between 3 and 15")?;
            CssCode::color_666(size)
        }
        "hypergraph_product" => CssCode::hamming_product(),
        "bivariate_bicycle" => CssCode::bb_72(),
        _ => return Err(err(format!("unknown CSS code '{name}'"))),
    })
}

#[pyfunction]
#[pyo3(signature = (code, size=3))]
fn css_code_info<'py>(py: Python<'py>, code: &str, size: usize) -> PyResult<Bound<'py, PyDict>> {
    let c = css_code(code, size)?;
    let d = PyDict::new(py);
    d.set_item("name", &c.name)?;
    d.set_item("num_qubits", c.num_qubits)?;
    d.set_item("num_logical", c.num_logical())?;
    d.set_item("x_checks", &c.x_checks)?;
    d.set_item("z_checks", &c.z_checks)?;
    d.set_item("logical_x", &c.logical_x)?;
    d.set_item("logical_z", &c.logical_z)?;
    Ok(d)
}

/// The tensor network enumerates logical classes and the neural decoder learns
/// one output per check, so both are limited to small codes.
#[pyfunction]
#[pyo3(signature = (code, physical_error_rates, trials_per_point, seed, size=3, decoder="bp_osd", bias=0.5))]
#[allow(clippy::too_many_arguments)]
fn run_css_sweep(
    py: Python<'_>,
    code: &str,
    physical_error_rates: Vec<f64>,
    trials_per_point: usize,
    seed: u64,
    size: usize,
    decoder: &str,
    bias: f64,
) -> PyResult<Vec<PyGenericSweepPoint>> {
    validate_probabilities(&physical_error_rates, "run_css_sweep")?;
    validate_positive(trials_per_point, "trials_per_point")?;
    if bias.is_nan() || bias < 0.0 {
        return Err(err("bias must be >= 0"));
    }
    let c = css_code(code, size)?;
    let decoder = match decoder {
        "bp_osd" => CssDecoder::BpOsd,
        "tensor_network" => CssDecoder::TensorNetwork,
        "neural" => CssDecoder::Neural,
        other => return Err(err(format!("unknown decoder '{other}' (expected 'bp_osd', 'tensor_network', or 'neural')"))),
    };
    if decoder != CssDecoder::BpOsd && (c.num_logical() > 4 || c.num_qubits > 60) {
        return Err(err(format!("{} is too large for this decoder; use 'bp_osd'", c.name)));
    }
    let points = no_panic(|| py.detach(|| riven_experiments::run_css_sweep(&c, decoder, bias, &physical_error_rates, trials_per_point, seed)))?;
    Ok(points.into_iter().map(Into::into).collect())
}

/// Circuit-level error rates `(one_qubit, two_qubit, idle, reset, measurement, data)`.
/// `None` stands for the swept rate.
type NoiseRates = (Option<f64>, Option<f64>, Option<f64>, Option<f64>, Option<f64>, f64);

fn circuit_noise(p: f64, rates: NoiseRates, bell: f64) -> PyResult<CircuitNoise> {
    let (one_qubit, two_qubit, idle, reset, measurement, data) = rates;
    let noise = CircuitNoise {
        data,
        one_qubit: one_qubit.unwrap_or(p),
        two_qubit: two_qubit.unwrap_or(p),
        idle: idle.unwrap_or(p),
        reset: reset.unwrap_or(p),
        measurement: measurement.unwrap_or(p),
        bell,
    };
    noise.validate().map_err(err)?;
    Ok(noise)
}

const MAX_ROUNDS: usize = 50;

/// `rounds` rounds of noisy syndrome extraction of a CSS code, decoded with BP+OSD.
#[pyfunction]
#[pyo3(signature = (code, physical_error_rates, trials_per_point, seed, size=3, rounds=3, noise=(None, None, None, None, None, 0.0)))]
#[allow(clippy::too_many_arguments)]
fn run_css_circuit_sweep(
    py: Python<'_>,
    code: &str,
    physical_error_rates: Vec<f64>,
    trials_per_point: usize,
    seed: u64,
    size: usize,
    rounds: usize,
    noise: NoiseRates,
) -> PyResult<Vec<PyGenericSweepPoint>> {
    validate_probabilities(&physical_error_rates, "run_css_circuit_sweep")?;
    validate_positive(trials_per_point, "trials_per_point")?;
    if !(1..=MAX_ROUNDS).contains(&rounds) {
        return Err(err(format!("rounds must be between 1 and {MAX_ROUNDS}")));
    }
    let c = css_code(code, size)?;
    let points = physical_error_rates.iter().map(|&p| Ok((p, circuit_noise(p, noise, 0.0)?))).collect::<PyResult<Vec<_>>>()?;
    let points = no_panic(|| py.detach(|| riven_experiments::run_css_circuit_sweep(&c, rounds, &points, trials_per_point, seed)))?;
    Ok(points.into_iter().map(Into::into).collect())
}

fn parse_circuit(num_qubits: usize, instructions: CircuitInstructions) -> PyResult<Circuit> {
    let mut circuit = Circuit::new(num_qubits);
    for (i, (name, qubits)) in instructions.into_iter().enumerate() {
        circuit.instructions.push(match (name.as_str(), qubits.as_slice()) {
            ("measure", [q]) => Instruction::Measure { qubit: *q },
            ("reset", [q]) => Instruction::Reset { qubit: *q },
            ("measure" | "reset", _) => return Err(err(format!("instruction {i}: '{name}' takes one qubit"))),
            ("barrier", _) => Instruction::Barrier { qubits },
            _ if name.starts_with("syndrome_round_") => Instruction::SyndromeRound { round: name[15..].parse().unwrap_or(0) },
            _ => Instruction::Gate { name, qubits },
        });
    }
    Ok(circuit)
}

/// Bond dimensions double cost quickly and dense states double memory, so both are capped.
fn sim_options(backend: &str, max_bond: usize) -> PyResult<SimOptions> {
    if !(1..=1024).contains(&max_bond) {
        return Err(err("max_bond must be between 1 and 1024"));
    }
    let backend = match backend {
        "auto" => BackendChoice::Auto,
        "stabilizer" => BackendChoice::Force(Backend::Stabilizer),
        "statevector" => BackendChoice::Force(Backend::StateVector),
        "mps" => BackendChoice::Force(Backend::Mps),
        other => return Err(err(format!("unknown backend '{other}' (expected 'auto', 'stabilizer', 'statevector', or 'mps')"))),
    };
    Ok(SimOptions { backend, mps: MpsOptions { max_bond, ..Default::default() }, ..Default::default() })
}

#[pyfunction]
#[pyo3(signature = (num_qubits, instructions, seed=0, shots=1, backend="auto", max_bond=64))]
fn simulate_circuit<'py>(
    py: Python<'py>,
    num_qubits: usize,
    instructions: CircuitInstructions,
    seed: u64,
    shots: usize,
    backend: &str,
    max_bond: usize,
) -> PyResult<Bound<'py, PyDict>> {
    validate_positive(shots, "shots")?;
    let circuit = parse_circuit(num_qubits, instructions)?;
    let opts = sim_options(backend, max_bond)?;
    let runs = py
        .detach(|| {
            let mut rng = StdRng::seed_from_u64(seed);
            (0..shots).map(|_| run_circuit(&circuit, &opts, &mut rng)).collect::<Result<Vec<_>, _>>()
        })
        .map_err(err)?;
    let d = PyDict::new(py);
    d.set_item(
        "backend",
        match runs[0].backend {
            Backend::Stabilizer => "stabilizer",
            Backend::StateVector => "statevector",
            Backend::Mps => "mps",
        },
    )?;
    d.set_item("measured_qubits", runs[0].measurements.iter().map(|m| m.0).collect::<Vec<_>>())?;
    d.set_item("outcomes", runs.iter().map(|r| r.measurements.iter().map(|m| u32::from(m.1)).collect::<Vec<_>>()).collect::<Vec<_>>())?;
    d.set_item("truncation_error", runs.iter().map(|r| r.truncation_error).fold(0.0, f64::max))?;
    d.set_item("max_bond_dim", runs.iter().map(|r| r.max_bond_dim).max())?;
    Ok(d)
}

/// `[(bloch_vectors, outcome_or_none), ...]`, starting with the initial state.
#[pyfunction]
#[pyo3(signature = (num_qubits, instructions, seed=0, max_bond=64))]
#[allow(clippy::type_complexity)]
fn trace_circuit_steps(
    py: Python<'_>,
    num_qubits: usize,
    instructions: CircuitInstructions,
    seed: u64,
    max_bond: usize,
) -> PyResult<Vec<(Vec<[f64; 3]>, Option<u32>)>> {
    let circuit = parse_circuit(num_qubits, instructions)?;
    let opts = sim_options("auto", max_bond)?;
    let steps = py.detach(|| trace_circuit(&circuit, &opts, &mut StdRng::seed_from_u64(seed))).map_err(err)?;
    Ok(steps.into_iter().map(|s| (s.bloch, s.outcome.map(u32::from))).collect())
}

fn pauli_string(paulis: &[(usize, Pauli)]) -> String {
    paulis.iter().map(|(q, p)| format!("{p:?}{q}")).collect::<Vec<_>>().join(" ")
}

/// Every single fault in one round of syndrome extraction of a CSS code.
#[pyfunction]
#[pyo3(signature = (code, size=3))]
fn analyze_syndrome_faults<'py>(py: Python<'py>, code: &str, size: usize) -> PyResult<Bound<'py, PyDict>> {
    let c = css_code(code, size)?;
    let report = py.detach(|| c.fault_report());
    let rows = |faults: &[PropagatedFault]| -> PyResult<Vec<Bound<'py, PyDict>>> {
        faults
            .iter()
            .map(|f| {
                let d = PyDict::new(py);
                d.set_item("instruction", f.location.instruction_index)?;
                d.set_item("gate", &f.location.gate_name)?;
                d.set_item("fault", pauli_string(&f.location.fault))?;
                d.set_item("data_error", pauli_string(&f.final_data_paulis))?;
                d.set_item("data_weight", f.data_weight)?;
                d.set_item("triggered", &f.triggered_measurements)?;
                Ok(d)
            })
            .collect()
    };
    let mut by_weight = std::collections::BTreeMap::new();
    for f in &report.faults {
        *by_weight.entry(f.data_weight).or_insert(0usize) += 1;
    }
    let d = PyDict::new(py);
    d.set_item("code", &c.name)?;
    d.set_item("total_faults", report.total_faults)?;
    d.set_item("faults_by_data_weight", by_weight)?;
    d.set_item("undetected_this_round", report.faults.iter().filter(|f| f.data_weight > 0 && f.triggered_measurements.is_empty()).count())?;
    d.set_item("hook_errors", rows(&report.hook_errors)?)?;
    d.set_item("undetected_logical_faults", rows(&report.undetected_logical_faults)?)?;
    Ok(d)
}

/// Seed for the `i`th error rate of a sweep. Adding `i` instead would give seed
/// `s + 1` the trials that seed `s` used one point further on.
fn point_seed(seed: u64, i: usize) -> u64 {
    seed ^ (i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
}

fn check_operation(operation: &str, distance: usize, rounds: usize, bell_error: f64) -> PyResult<()> {
    validate_probability(bell_error, "bell_error")?;
    if !(2..=11).contains(&distance) || !(1..=MAX_ROUNDS).contains(&rounds) {
        return Err(err(format!("distance must be between 2 and 11 and rounds between 1 and {MAX_ROUNDS}")));
    }
    if !matches!(operation, "memory" | "lattice_surgery" | "movement" | "distributed_memory") {
        return Err(err(format!("unknown logical operation '{operation}'")));
    }
    if bell_error != 0.0 && operation != "distributed_memory" {
        return Err(err("bell_error applies only to 'distributed_memory'"));
    }
    Ok(())
}

/// `operation` must have passed [`check_operation`].
fn phenomenological_models(operation: &str, distance: usize, rounds: usize, p: f64, q: f64, bell_error: f64) -> [FaultModel; 2] {
    match operation {
        "memory" => spacetime::memory(distance, rounds, p, q),
        "lattice_surgery" => spacetime::lattice_surgery(distance, rounds, p, q),
        "movement" => spacetime::movement(distance, distance + 1, rounds, p, q),
        _ => spacetime::distributed_memory(distance, rounds, p, q, bell_error),
    }
}

/// `operation` must have passed [`check_operation`].
fn operation_circuit(operation: &str, distance: usize, rounds: usize) -> ExtractionExperiment {
    match operation {
        "memory" => circuit_level::memory(distance, rounds),
        "lattice_surgery" => circuit_level::lattice_surgery(distance, rounds),
        "movement" => circuit_level::movement(distance, distance + 1, rounds),
        _ => circuit_level::distributed_memory(distance, rounds),
    }
}

fn rate_point(code: String, p: f64, trials: usize, rate: f64) -> PyGenericSweepPoint {
    PyGenericSweepPoint {
        code,
        physical_error_rate: p,
        trials,
        logical_failures: (rate * trials as f64).round() as usize,
        logical_error_rate: rate,
        analytic_logical_error_rate: None,
        union_find_trials: None,
    }
}

/// Logical failure rate of `operation` ("memory", "lattice_surgery", "movement",
/// or "distributed_memory") for each data error rate. `measurement_error`
/// defaults to the data error rate.
#[pyfunction]
#[pyo3(signature = (operation, physical_error_rates, trials_per_point, seed, distance=3, rounds=None, measurement_error=None, bell_error=0.0))]
#[allow(clippy::too_many_arguments)]
fn run_logical_operation_sweep(
    py: Python<'_>,
    operation: &str,
    physical_error_rates: Vec<f64>,
    trials_per_point: usize,
    seed: u64,
    distance: usize,
    rounds: Option<usize>,
    measurement_error: Option<f64>,
    bell_error: f64,
) -> PyResult<Vec<PyGenericSweepPoint>> {
    validate_probabilities(&physical_error_rates, operation)?;
    validate_probability(measurement_error.unwrap_or(0.0), "measurement_error")?;
    validate_positive(trials_per_point, "trials_per_point")?;
    let rounds = rounds.unwrap_or(distance);
    check_operation(operation, distance, rounds, bell_error)?;
    no_panic(|| py.detach(|| {
        physical_error_rates
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let models = phenomenological_models(operation, distance, rounds, p, measurement_error.unwrap_or(p), bell_error);
                let rate = spacetime::failure_rate(&models, trials_per_point, point_seed(seed, i));
                rate_point(format!("{operation}_d{distance}"), p, trials_per_point, rate)
            })
            .collect()
    }))
}

/// As [`run_logical_operation_sweep`], with faults in every gate of the syndrome extraction circuit.
#[pyfunction]
#[pyo3(signature = (operation, physical_error_rates, trials_per_point, seed, distance=3, rounds=None, noise=(None, None, None, None, None, 0.0), bell_error=0.0))]
#[allow(clippy::too_many_arguments)]
fn run_logical_operation_circuit_sweep(
    py: Python<'_>,
    operation: &str,
    physical_error_rates: Vec<f64>,
    trials_per_point: usize,
    seed: u64,
    distance: usize,
    rounds: Option<usize>,
    noise: NoiseRates,
    bell_error: f64,
) -> PyResult<Vec<PyGenericSweepPoint>> {
    validate_probabilities(&physical_error_rates, operation)?;
    validate_positive(trials_per_point, "trials_per_point")?;
    let rounds = rounds.unwrap_or(distance);
    check_operation(operation, distance, rounds, bell_error)?;
    let noises = physical_error_rates.iter().map(|&p| circuit_noise(p, noise, bell_error)).collect::<PyResult<Vec<_>>>()?;
    no_panic(|| py.detach(|| {
        let circuit = operation_circuit(operation, distance, rounds);
        noises
            .iter()
            .zip(&physical_error_rates)
            .enumerate()
            .map(|(i, (noise, &p))| {
                let rate = circuit_level::failure_rate(&circuit, noise, trials_per_point, point_seed(seed, i));
                rate_point(format!("{operation}_circuit_d{distance}"), p, trials_per_point, rate)
            })
            .collect()
    }))
}

/// The two fault models of `operation` that the sweeps sample and decode: errors
/// seen by the X checks, then by the Z checks. Phenomenological, or circuit-level if `noise` is given.
#[pyfunction]
#[pyo3(signature = (operation, physical_error_rate, distance=3, rounds=None, measurement_error=None, bell_error=0.0, noise=None))]
#[allow(clippy::too_many_arguments)]
fn logical_fault_models(
    py: Python<'_>,
    operation: &str,
    physical_error_rate: f64,
    distance: usize,
    rounds: Option<usize>,
    measurement_error: Option<f64>,
    bell_error: f64,
    noise: Option<NoiseRates>,
) -> PyResult<(PyFaultModel, PyFaultModel)> {
    let p = physical_error_rate;
    validate_probability(p, "physical_error_rate")?;
    validate_probability(measurement_error.unwrap_or(0.0), "measurement_error")?;
    let rounds = rounds.unwrap_or(distance);
    check_operation(operation, distance, rounds, bell_error)?;
    if noise.is_some() && measurement_error.is_some() {
        return Err(err("with circuit noise, set the measurement error in the noise instead"));
    }
    let noise = noise.map(|rates| circuit_noise(p, rates, bell_error)).transpose()?;
    let [x, z] = no_panic(|| py.detach(|| match &noise {
        Some(noise) => circuit_level::fault_models(&operation_circuit(operation, distance, rounds).noisy(noise)),
        None => phenomenological_models(operation, distance, rounds, p, measurement_error.unwrap_or(p), bell_error),
    }))?;
    Ok((PyFaultModel { inner: x }, PyFaultModel { inner: z }))
}

/// Heisenberg action `[X_c, Z_c, X_t, Z_t] -> products` of a logical CNOT done by
/// "lattice_surgery" or "braiding", worked out from the measurements performed.
#[pyfunction]
#[pyo3(signature = (method, distance=3))]
fn logical_cnot_action(method: &str, distance: usize) -> PyResult<Vec<Vec<&'static str>>> {
    let action = match method {
        "lattice_surgery" if (2..=9).contains(&distance) => patch::surgery_cnot(distance),
        "lattice_surgery" => return Err(err("distance must be between 2 and 9")),
        "braiding" => braid::braid(true),
        other => return Err(err(format!("unknown method '{other}' (expected 'lattice_surgery' or 'braiding')"))),
    };
    Ok(action.map_err(err)?.to_vec())
}

/// `(acceptance probability, output error rate)` of one 15-to-1 round.
#[pyfunction]
fn distill_15_to_1(p: f64) -> PyResult<(f64, f64)> {
    validate_probability(p, "distill_15_to_1")?;
    let d = magic::distill_15_to_1(p);
    Ok((d.accept, d.output_error))
}

fn validate_angles(theta: f64, phi: f64) -> PyResult<()> {
    if theta.is_finite() && phi.is_finite() {
        Ok(())
    } else {
        Err(err("theta and phi must be finite"))
    }
}

/// Fidelity of one T gate by injection on the state with Bloch angles
/// `(theta, phi)`. `faulty` puts a Z error on the magic state; `seed` decides
/// the measurement outcome, which the correction makes irrelevant.
#[pyfunction]
#[pyo3(signature = (theta, phi, faulty=false, seed=0))]
fn inject_t(theta: f64, phi: f64, faulty: bool, seed: u64) -> PyResult<f64> {
    validate_angles(theta, phi)?;
    no_panic(|| magic::inject_t(theta, phi, faulty, &mut StdRng::seed_from_u64(seed)))
}

/// Mean fidelity of T gates by injection with magic states of error rate `p`.
#[pyfunction]
#[pyo3(signature = (theta, phi, p, trials, seed=0))]
fn simulate_t_injection(py: Python<'_>, theta: f64, phi: f64, p: f64, trials: usize, seed: u64) -> PyResult<f64> {
    validate_angles(theta, phi)?;
    validate_probability(p, "simulate_t_injection")?;
    validate_positive(trials, "trials")?;
    no_panic(|| py.detach(|| magic::simulate_t_injection(theta, phi, p, trials, seed)))
}

#[pyfunction]
#[pyo3(signature = (
    logical_qubits, t_gates, toffoli_gates=0, physical_error=1e-3, threshold=1e-2,
    cycle_seconds=1e-6, data_block="compact", factories=1, failure_budget=0.01,
))]
#[allow(clippy::too_many_arguments)]
fn estimate_resources<'py>(
    py: Python<'py>,
    logical_qubits: usize,
    t_gates: u64,
    toffoli_gates: u64,
    physical_error: f64,
    threshold: f64,
    cycle_seconds: f64,
    data_block: &str,
    factories: usize,
    failure_budget: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let block = match data_block {
        "compact" => resources::DataBlock::Compact,
        "intermediate" => resources::DataBlock::Intermediate,
        "fast" => resources::DataBlock::Fast,
        other => return Err(err(format!("unknown data block '{other}' (expected 'compact', 'intermediate', or 'fast')"))),
    };
    let e = resources::estimate(
        &resources::Algorithm { logical_qubits, t_gates, toffoli_gates },
        &resources::Machine { physical_error, threshold, cycle_seconds, block, factories, failure_budget },
    )
    .map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("distance", e.distance)?;
    d.set_item("distillation_levels", e.distillation_levels)?;
    d.set_item("t_state_error", e.t_state_error)?;
    d.set_item("tiles", e.tiles)?;
    d.set_item("physical_qubits", e.physical_qubits)?;
    d.set_item("code_cycles", e.code_cycles)?;
    d.set_item("seconds", e.seconds)?;
    d.set_item("failure_probability", e.failure_probability)?;
    Ok(d)
}

/// Bell pairs per round for a patch split between two modules.
#[pyfunction]
fn bell_pairs_per_round(distance: usize) -> PyResult<usize> {
    if !(2..=101).contains(&distance) {
        return Err(err("distance must be between 2 and 101"));
    }
    Ok(spacetime::bell_pairs_per_round(distance))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(css_code_info, m)?)?;
    m.add_function(wrap_pyfunction!(run_css_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(run_css_circuit_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(run_logical_operation_circuit_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(logical_fault_models, m)?)?;
    m.add_function(wrap_pyfunction!(inject_t, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_t_injection, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_circuit, m)?)?;
    m.add_function(wrap_pyfunction!(trace_circuit_steps, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_syndrome_faults, m)?)?;
    m.add_function(wrap_pyfunction!(run_logical_operation_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(logical_cnot_action, m)?)?;
    m.add_function(wrap_pyfunction!(distill_15_to_1, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_resources, m)?)?;
    m.add_function(wrap_pyfunction!(bell_pairs_per_round, m)?)?;
    Ok(())
}
