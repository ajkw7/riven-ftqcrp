//! Picks a backend for a circuit and runs it.
//!
//! Clifford-only circuits go to the stabilizer tableau (polynomial and exact).
//! Otherwise circuits up to `statevector_limit` qubits use the dense state
//! vector (exact), and larger ones the MPS, whose `truncation_error` reports
//! whether the bond cap made the result approximate.

use std::collections::HashMap;

use crate::gates::{is_clifford, one_qubit, two_qubit};
use crate::{Mps, MpsOptions, StateVector};
use rand::Rng;
use riven_circuit::{Circuit, Instruction};
use riven_stabilizer::StabilizerTableau;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Stabilizer,
    StateVector,
    Mps,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendChoice {
    #[default]
    Auto,
    Force(Backend),
}

#[derive(Debug, Clone, Copy)]
pub struct SimOptions {
    pub backend: BackendChoice,
    pub statevector_limit: usize,
    pub mps: MpsOptions,
}

impl Default for SimOptions {
    fn default() -> Self {
        Self { backend: BackendChoice::Auto, statevector_limit: 16, mps: MpsOptions::default() }
    }
}

#[derive(Debug, Clone)]
pub struct RunResult {
    pub backend: Backend,
    /// `(qubit, outcome)` in execution order.
    pub measurements: Vec<(usize, u8)>,
    /// Zero for the exact backends.
    pub truncation_error: f64,
    pub max_bond_dim: usize,
}

impl RunResult {
    /// Last outcome recorded for each measured qubit.
    pub fn last_outcomes(&self) -> HashMap<usize, u8> {
        self.measurements.iter().copied().collect()
    }
}

/// Checks gate names, arity, and qubit indices.
pub fn validate(circuit: &Circuit) -> Result<(), String> {
    for (i, instr) in circuit.instructions.iter().enumerate() {
        if let Some(q) = instr.qubits().into_iter().find(|&q| q >= circuit.num_qubits) {
            return Err(format!("instruction {i}: qubit {q} out of range for {} qubits", circuit.num_qubits));
        }
        if let Instruction::Gate { name, qubits } = instr {
            let ok = match qubits.as_slice() {
                [_] => one_qubit(name).is_some(),
                [a, b] => a != b && two_qubit(name).is_some(),
                _ => false,
            };
            if !ok {
                return Err(format!("instruction {i}: unsupported gate '{name}' on qubits {qubits:?}"));
            }
        }
    }
    Ok(())
}

pub fn select_backend(circuit: &Circuit, opts: &SimOptions) -> Backend {
    if let BackendChoice::Force(b) = opts.backend {
        return b;
    }
    let clifford = circuit
        .instructions
        .iter()
        .all(|i| !matches!(i, Instruction::Gate { name, .. } if !is_clifford(name)));
    if clifford {
        Backend::Stabilizer
    } else if circuit.num_qubits <= opts.statevector_limit.min(crate::statevector::MAX_QUBITS) {
        Backend::StateVector
    } else {
        Backend::Mps
    }
}

/// The operations the dispatcher needs from every backend.
trait Engine {
    fn gate(&mut self, name: &str, qubits: &[usize]) -> Result<(), String>;
    fn measure(&mut self, q: usize, rng: &mut dyn rand::RngCore) -> u8;
}

impl Engine for StabilizerTableau {
    fn gate(&mut self, name: &str, qubits: &[usize]) -> Result<(), String> {
        match (name, qubits) {
            ("h", [q]) => self.h(*q),
            ("s", [q]) => self.s(*q),
            ("sdg", [q]) => self.sdg(*q),
            ("x", [q]) => self.x_gate(*q),
            ("y", [q]) => self.y_gate(*q),
            ("z", [q]) => self.z_gate(*q),
            ("cnot", [a, b]) => self.cnot(*a, *b),
            ("cz", [a, b]) => self.cz(*a, *b),
            ("swap", [a, b]) => self.swap(*a, *b),
            _ => return Err(format!("gate '{name}' is not Clifford; the stabilizer backend cannot run it")),
        }
        Ok(())
    }
    fn measure(&mut self, q: usize, mut rng: &mut dyn rand::RngCore) -> u8 {
        StabilizerTableau::measure(self, q, &mut rng)
    }
}

macro_rules! dense_engine {
    ($t:ty) => {
        impl Engine for $t {
            fn gate(&mut self, name: &str, qubits: &[usize]) -> Result<(), String> {
                match qubits {
                    [q] => self.apply_1q(*q, &one_qubit(name).ok_or("unknown gate")?),
                    [a, b] => self.apply_2q(*a, *b, &two_qubit(name).ok_or("unknown gate")?),
                    _ => return Err("unsupported arity".into()),
                }
                Ok(())
            }
            fn measure(&mut self, q: usize, mut rng: &mut dyn rand::RngCore) -> u8 {
                <$t>::measure(self, q, &mut rng)
            }
        }
    };
}
dense_engine!(StateVector);
dense_engine!(Mps);

fn drive(engine: &mut dyn Engine, circuit: &Circuit, rng: &mut dyn rand::RngCore) -> Result<Vec<(usize, u8)>, String> {
    let mut out = Vec::new();
    for instr in &circuit.instructions {
        match instr {
            Instruction::Gate { name, qubits } => engine.gate(name, qubits)?,
            Instruction::Measure { qubit } => out.push((*qubit, engine.measure(*qubit, rng))),
            Instruction::Reset { qubit } => {
                if engine.measure(*qubit, rng) == 1 {
                    engine.gate("x", &[*qubit])?;
                }
            }
            Instruction::Barrier { .. } | Instruction::SyndromeRound { .. } => {}
        }
    }
    Ok(out)
}

/// Runs `circuit` once from `|0...0>` on the selected backend.
pub fn run_circuit(circuit: &Circuit, opts: &SimOptions, rng: &mut impl Rng) -> Result<RunResult, String> {
    if circuit.num_qubits == 0 {
        return Err("circuit has no qubits".into());
    }
    validate(circuit)?;
    let backend = select_backend(circuit, opts);
    let n = circuit.num_qubits;
    let (measurements, truncation_error, max_bond_dim) = match backend {
        Backend::Stabilizer => (drive(&mut StabilizerTableau::new(n), circuit, rng)?, 0.0, 0),
        Backend::StateVector => {
            if n > crate::statevector::MAX_QUBITS {
                return Err(format!("state vector limited to {} qubits, got {n}", crate::statevector::MAX_QUBITS));
            }
            (drive(&mut StateVector::new(n), circuit, rng)?, 0.0, 0)
        }
        Backend::Mps => {
            let mut m = Mps::new(n, opts.mps);
            let out = drive(&mut m, circuit, rng)?;
            (out, m.truncation_error(), m.max_bond_dim())
        }
    };
    Ok(RunResult { backend, measurements, truncation_error, max_bond_dim })
}

/// State of the register after one instruction.
#[derive(Debug, Clone)]
pub struct Step {
    /// Bloch vector of each qubit's reduced state; shorter than 1 when entangled.
    pub bloch: Vec<[f64; 3]>,
    /// Result, if the instruction was a measurement.
    pub outcome: Option<u8>,
}

/// Runs `circuit` once, recording every qubit after each instruction (index 0
/// is the initial state). The tableau has no Bloch vectors, so this always uses
/// the state vector, or the MPS above `statevector_limit` qubits.
pub fn trace_circuit(circuit: &Circuit, opts: &SimOptions, rng: &mut impl Rng) -> Result<Vec<Step>, String> {
    if circuit.num_qubits == 0 {
        return Err("circuit has no qubits".into());
    }
    validate(circuit)?;
    let n = circuit.num_qubits;
    fn run<E: Engine>(mut engine: E, bloch: impl Fn(&mut E, usize) -> [f64; 3], circuit: &Circuit, rng: &mut dyn rand::RngCore) -> Result<Vec<Step>, String> {
        let snapshot = |e: &mut E, outcome| Step { bloch: (0..circuit.num_qubits).map(|q| bloch(e, q)).collect(), outcome };
        let mut steps = vec![snapshot(&mut engine, None)];
        for instr in &circuit.instructions {
            let one = Circuit { num_qubits: circuit.num_qubits, instructions: vec![instr.clone()] };
            let outcome = drive(&mut engine, &one, rng)?.first().map(|m| m.1);
            steps.push(snapshot(&mut engine, outcome));
        }
        Ok(steps)
    }
    if n <= opts.statevector_limit.min(crate::statevector::MAX_QUBITS) {
        run(StateVector::new(n), |s, q| s.bloch(q), circuit, rng)
    } else {
        run(Mps::new(n, opts.mps), |s, q| s.bloch(q), circuit, rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn random_circuit(n: usize, depth: usize, rng: &mut StdRng) -> Circuit {
        let mut c = Circuit::new(n);
        for _ in 0..depth {
            let q = rng.gen_range(0..n);
            let r = (q + rng.gen_range(1..n)) % n;
            let (name, qubits) = match rng.gen_range(0..7) {
                0 => ("h", vec![q]),
                1 => ("t", vec![q]),
                2 => ("s", vec![q]),
                3 => ("tdg", vec![q]),
                4 => ("cz", vec![q, r]),
                5 => ("swap", vec![q, r]),
                _ => ("cnot", vec![q, r]),
            };
            c.instructions.push(Instruction::Gate { name: name.into(), qubits });
        }
        c
    }

    #[test]
    fn mps_matches_state_vector_on_random_clifford_t_circuits() {
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..12 {
            let n = 6;
            let c = random_circuit(n, 60, &mut rng);
            let (mut sv, mut mps) = (StateVector::new(n), Mps::new(n, MpsOptions::default()));
            drive(&mut sv, &c, &mut rng).unwrap();
            drive(&mut mps, &c, &mut rng).unwrap();
            assert!(mps.truncation_error() < 1e-10);
            for (i, a) in sv.amplitudes().iter().enumerate() {
                let bits: Vec<bool> = (0..n).map(|q| i >> (n - 1 - q) & 1 == 1).collect();
                assert!((mps.amplitude(&bits) - a).norm() < 1e-9);
            }
            for q in 0..n {
                assert!((mps.prob_one(q) - sv.prob_one(q)).abs() < 1e-9);
                let (a, b) = (mps.bloch(q), sv.bloch(q));
                assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9));
            }
        }
    }

    #[test]
    fn truncation_is_reported_when_the_bond_cap_binds() {
        let mut rng = StdRng::seed_from_u64(8);
        let c = random_circuit(10, 300, &mut rng);
        let mut m = Mps::new(10, MpsOptions { max_bond: 2, cutoff: 0.0 });
        drive(&mut m, &c, &mut rng).unwrap();
        assert!(m.truncation_error() > 1e-3);
        assert!(m.max_bond_dim() <= 2);
    }

    #[test]
    fn dispatch_rules() {
        let opts = SimOptions::default();
        let mut c = Circuit::new(40);
        c.h(0).cnot(0, 39);
        assert_eq!(select_backend(&c, &opts), Backend::Stabilizer);
        c.instructions.push(Instruction::Gate { name: "t".into(), qubits: vec![0] });
        assert_eq!(select_backend(&c, &opts), Backend::Mps);
        c.num_qubits = 10;
        assert_eq!(select_backend(&c, &opts), Backend::StateVector);
    }

    #[test]
    fn backends_agree_on_a_long_ghz_chain() {
        for backend in [Backend::Stabilizer, Backend::Mps] {
            let mut c = Circuit::new(50);
            c.h(0);
            for q in 1..50 {
                c.cnot(q - 1, q);
            }
            for q in 0..50 {
                c.measure(q);
            }
            let opts = SimOptions { backend: BackendChoice::Force(backend), ..Default::default() };
            let mut ones = 0;
            for seed in 0..40 {
                let r = run_circuit(&c, &opts, &mut StdRng::seed_from_u64(seed)).unwrap();
                let first = r.measurements[0].1;
                assert!(r.measurements.iter().all(|&(_, b)| b == first));
                ones += u32::from(first);
            }
            assert!((8..=32).contains(&ones), "{backend:?}: {ones}/40");
        }
    }

    #[test]
    fn entropy_of_a_bell_pair_is_one_bit() {
        let mut m = Mps::new(2, MpsOptions::default());
        m.apply_1q(0, &one_qubit("h").unwrap());
        m.apply_2q(0, 1, &two_qubit("cnot").unwrap());
        assert!((m.entanglement_entropy(0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn bad_circuits_are_errors_not_panics() {
        let mut rng = StdRng::seed_from_u64(0);
        let mut c = Circuit::new(2);
        c.cnot(0, 5);
        assert!(run_circuit(&c, &SimOptions::default(), &mut rng).is_err());
        let mut c = Circuit::new(2);
        c.instructions.push(Instruction::Gate { name: "t".into(), qubits: vec![0] });
        let opts = SimOptions { backend: BackendChoice::Force(Backend::Stabilizer), ..Default::default() };
        assert!(run_circuit(&c, &opts, &mut rng).is_err());
    }

    #[test]
    fn trace_shows_entanglement_and_collapse() {
        let mut c = Circuit::new(2);
        c.h(0).cnot(0, 1).measure(0);
        for limit in [16, 1] {
            let opts = SimOptions { statevector_limit: limit, ..Default::default() };
            let steps = trace_circuit(&c, &opts, &mut StdRng::seed_from_u64(1)).unwrap();
            let near = |v: [f64; 3], w: [f64; 3]| v.iter().zip(w).all(|(a, b)| (a - b).abs() < 1e-9);
            assert_eq!(steps.len(), 4);
            assert!(near(steps[1].bloch[0], [1.0, 0.0, 0.0]));
            assert!(near(steps[2].bloch[0], [0.0; 3]) && near(steps[2].bloch[1], [0.0; 3]));
            let bit = steps[3].outcome.unwrap();
            let z = 1.0 - 2.0 * f64::from(bit);
            assert!(near(steps[3].bloch[0], [0.0, 0.0, z]) && near(steps[3].bloch[1], [0.0, 0.0, z]));
        }
    }
}
