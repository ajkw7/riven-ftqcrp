//! Pauli fault-propagation analysis for syndrome extraction circuits.
//!
//! Propagates single- and two-qubit Pauli faults forward through Clifford
//! syndrome extraction circuits to detect hook errors, measure data-qubit
//! error weight, compute triggered measurement syndromes, and identify
//! undetected logical faults.

use std::collections::{BTreeMap, BTreeSet};

use riven_circuit::{Circuit, Instruction};

/// Single-qubit Pauli operator (modulo global phase).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pauli {
    I,
    X,
    Y,
    Z,
}

impl Pauli {
    pub fn from_xz(x: bool, z: bool) -> Self {
        match (x, z) {
            (false, false) => Self::I,
            (true, false) => Self::X,
            (true, true) => Self::Y,
            (false, true) => Self::Z,
        }
    }

    pub fn to_xz(self) -> (bool, bool) {
        match self {
            Self::I => (false, false),
            Self::X => (true, false),
            Self::Y => (true, true),
            Self::Z => (false, true),
        }
    }

    pub fn is_identity(self) -> bool {
        self == Self::I
    }

    /// Pauli product modulo global phase.
    pub fn compose(self, other: Self) -> Self {
        let (x1, z1) = self.to_xz();
        let (x2, z2) = other.to_xz();
        Self::from_xz(x1 ^ x2, z1 ^ z2)
    }

    /// Returns true iff `self` and `other` commute.
    pub fn commutes_with(self, other: Self) -> bool {
        let (x1, z1) = self.to_xz();
        let (x2, z2) = other.to_xz();
        !((x1 && z2) ^ (z1 && x2))
    }
}

/// Multi-qubit Pauli frame for iterative forward propagation through a `Circuit`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PauliFrame {
    paulis: Vec<Pauli>,
}

impl PauliFrame {
    pub fn new(num_qubits: usize) -> Self {
        Self {
            paulis: vec![Pauli::I; num_qubits],
        }
    }

    pub fn len(&self) -> usize {
        self.paulis.len()
    }

    pub fn is_empty(&self) -> bool {
        self.paulis.is_empty()
    }

    pub fn get(&self, qubit: usize) -> Pauli {
        self.paulis.get(qubit).copied().unwrap_or(Pauli::I)
    }

    pub fn set(&mut self, qubit: usize, pauli: Pauli) {
        if let Some(slot) = self.paulis.get_mut(qubit) {
            *slot = pauli;
        }
    }

    pub fn apply_pauli(&mut self, qubit: usize, pauli: Pauli) {
        if let Some(slot) = self.paulis.get_mut(qubit) {
            *slot = slot.compose(pauli);
        }
    }

    /// Propagates the frame through a single circuit instruction.
    ///
    /// Returns `Some(qubit)` if a Z-basis `Measure` on `qubit` is flipped
    /// (i.e. carries an `X` or `Y` error). Clears the error on `Reset`.
    pub fn propagate_instruction(&mut self, instr: &Instruction) -> Option<usize> {
        match instr {
            Instruction::Gate { name, qubits } => {
                self.propagate_gate(name, qubits);
                None
            }
            Instruction::Measure { qubit } => {
                let (x, _z) = self.get(*qubit).to_xz();
                x.then_some(*qubit)
            }
            Instruction::Reset { qubit } => {
                self.set(*qubit, Pauli::I);
                None
            }
            Instruction::Barrier { .. } | Instruction::SyndromeRound { .. } => None,
        }
    }

    fn propagate_gate(&mut self, name: &str, qubits: &[usize]) {
        match (name, qubits) {
            ("h", [q]) => {
                let (x, z) = self.get(*q).to_xz();
                self.set(*q, Pauli::from_xz(z, x));
            }
            ("s" | "sdg", [q]) => {
                let (x, z) = self.get(*q).to_xz();
                self.set(*q, Pauli::from_xz(x, z ^ x));
            }
            ("cnot", [c, t]) => {
                let (xc, zc) = self.get(*c).to_xz();
                let (xt, zt) = self.get(*t).to_xz();
                self.set(*c, Pauli::from_xz(xc, zc ^ zt));
                self.set(*t, Pauli::from_xz(xt ^ xc, zt));
            }
            ("cz", [a, b]) => {
                let (xa, za) = self.get(*a).to_xz();
                let (xb, zb) = self.get(*b).to_xz();
                self.set(*a, Pauli::from_xz(xa, za ^ xb));
                self.set(*b, Pauli::from_xz(xb, zb ^ xa));
            }
            ("swap", [a, b]) => {
                let pa = self.get(*a);
                let pb = self.get(*b);
                self.set(*a, pb);
                self.set(*b, pa);
            }
            _ => {
                // Pauli gates ("x", "y", "z") commute with the frame modulo global phase.
            }
        }
    }
}

/// Identifies where a fault was injected in a circuit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaultLocation {
    pub instruction_index: usize,
    pub gate_name: String,
    pub fault: Vec<(usize, Pauli)>,
}

/// Result of propagating one fault to the end of a circuit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropagatedFault {
    pub location: FaultLocation,
    pub final_data_paulis: Vec<(usize, Pauli)>,
    pub data_weight: usize,
    pub triggered_measurements: Vec<usize>,
    pub is_hook_error: bool,
    pub flipped_logicals: Vec<usize>,
}

/// Aggregated fault-propagation report across all single-location faults.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaultAnalysisReport {
    pub total_faults: usize,
    pub hook_errors: Vec<PropagatedFault>,
    pub undetected_logical_faults: Vec<PropagatedFault>,
    pub min_undetected_logical_weight: Option<usize>,
    pub faults: Vec<PropagatedFault>,
}

fn anticommutes_with_operator(paulis: &[(usize, Pauli)], logical_op: &[(usize, Pauli)]) -> bool {
    let op_map: BTreeMap<usize, Pauli> = logical_op.iter().copied().collect();
    let mut anticommute_count = 0usize;
    for &(q, p) in paulis {
        if let Some(&lp) = op_map.get(&q) {
            if !p.commutes_with(lp) {
                anticommute_count += 1;
            }
        }
    }
    anticommute_count % 2 == 1
}

fn evaluate_frame(
    circuit: &Circuit,
    start_after_index: usize,
    location: FaultLocation,
    data_qubits: &[usize],
    ancilla_set: &BTreeSet<usize>,
    logical_operators: &[Vec<(usize, Pauli)>],
) -> PropagatedFault {
    let mut frame = PauliFrame::new(circuit.num_qubits);
    let mut touched_ancilla = false;
    for &(q, p) in &location.fault {
        if !p.is_identity() {
            frame.apply_pauli(q, p);
            if ancilla_set.contains(&q) {
                touched_ancilla = true;
            }
        }
    }

    let mut triggered = Vec::new();
    for instr in circuit.instructions.iter().skip(start_after_index) {
        if let Some(q) = frame.propagate_instruction(instr) {
            triggered.push(q);
        }
    }

    let mut final_data_paulis = Vec::new();
    for &q in data_qubits {
        let p = frame.get(q);
        if !p.is_identity() {
            final_data_paulis.push((q, p));
        }
    }
    final_data_paulis.sort_unstable_by_key(|&(q, _)| q);
    let data_weight = final_data_paulis.len();
    let is_hook_error = touched_ancilla && data_weight >= 2;

    let mut flipped_logicals = Vec::new();
    for (idx, logical_op) in logical_operators.iter().enumerate() {
        if anticommutes_with_operator(&final_data_paulis, logical_op) {
            flipped_logicals.push(idx);
        }
    }

    PropagatedFault {
        location,
        final_data_paulis,
        data_weight,
        triggered_measurements: triggered,
        is_hook_error,
        flipped_logicals,
    }
}

/// Propagates a single fault injected immediately after `after_instruction`.
pub fn propagate_fault(
    circuit: &Circuit,
    after_instruction: usize,
    fault: &[(usize, Pauli)],
    data_qubits: &[usize],
    logical_operators: &[Vec<(usize, Pauli)>],
) -> PropagatedFault {
    let start_idx = (after_instruction + 1).min(circuit.instructions.len());
    let gate_name = circuit
        .instructions
        .get(after_instruction)
        .map(|i| i.describe().0)
        .unwrap_or_else(|| "init".to_string());
    let data_set: BTreeSet<usize> = data_qubits.iter().copied().collect();
    let ancilla_set: BTreeSet<usize> = (0..circuit.num_qubits)
        .filter(|q| !data_set.contains(q))
        .collect();
    let location = FaultLocation {
        instruction_index: after_instruction,
        gate_name,
        fault: fault.to_vec(),
    };
    evaluate_frame(
        circuit,
        start_idx,
        location,
        data_qubits,
        &ancilla_set,
        logical_operators,
    )
}

fn single_gate_faults(instr: &Instruction) -> Vec<(String, Vec<(usize, Pauli)>)> {
    let non_id = [Pauli::X, Pauli::Y, Pauli::Z];
    match instr {
        Instruction::Gate { name, qubits } => match qubits.as_slice() {
            [q] => non_id
                .iter()
                .map(|&p| (name.clone(), vec![(*q, p)]))
                .collect(),
            [a, b] => {
                let all = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];
                let mut out = Vec::with_capacity(15);
                for &pa in &all {
                    for &pb in &all {
                        if pa.is_identity() && pb.is_identity() {
                            continue;
                        }
                        let mut v = Vec::with_capacity(2);
                        if !pa.is_identity() {
                            v.push((*a, pa));
                        }
                        if !pb.is_identity() {
                            v.push((*b, pb));
                        }
                        out.push((name.clone(), v));
                    }
                }
                out
            }
            _ => Vec::new(),
        },
        Instruction::Reset { qubit } => non_id
            .iter()
            .map(|&p| ("reset".to_string(), vec![(*qubit, p)]))
            .collect(),
        Instruction::Measure { .. } | Instruction::Barrier { .. } | Instruction::SyndromeRound { .. } => {
            Vec::new()
        }
    }
}

/// Enumerates and propagates every single-location Pauli fault after each
/// 1-qubit gate, 2-qubit gate, and reset in `circuit`.
pub fn analyze_circuit_faults(
    circuit: &Circuit,
    data_qubits: &[usize],
    ancilla_qubits: &[usize],
    logical_operators: &[Vec<(usize, Pauli)>],
) -> FaultAnalysisReport {
    let ancilla_set: BTreeSet<usize> = ancilla_qubits.iter().copied().collect();
    let mut faults = Vec::new();
    let mut hook_errors = Vec::new();
    let mut undetected_logical_faults = Vec::new();

    for (idx, instr) in circuit.instructions.iter().enumerate() {
        for (gate_name, fault_vec) in single_gate_faults(instr) {
            let loc = FaultLocation {
                instruction_index: idx,
                gate_name,
                fault: fault_vec,
            };
            let prop = evaluate_frame(
                circuit,
                idx + 1,
                loc,
                data_qubits,
                &ancilla_set,
                logical_operators,
            );
            if prop.is_hook_error {
                hook_errors.push(prop.clone());
            }
            if prop.triggered_measurements.is_empty() && !prop.flipped_logicals.is_empty() {
                undetected_logical_faults.push(prop.clone());
            }
            faults.push(prop);
        }
    }

    let min_undetected_logical_weight = undetected_logical_faults
        .iter()
        .map(|f| f.location.fault.len())
        .min();

    FaultAnalysisReport {
        total_faults: faults.len(),
        hook_errors,
        undetected_logical_faults,
        min_undetected_logical_weight,
        faults,
    }
}

/// Fewest qubits touched by `error` times any product of the `stabilizers`
/// that overlap it (at most `MAX_REDUCERS` of them, so an upper bound for
/// errors spread over more checks than that).
fn weight_modulo_stabilizers(error: &[(usize, Pauli)], stabilizers: &[Vec<(usize, Pauli)>]) -> usize {
    const MAX_REDUCERS: usize = 12;
    let near: Vec<_> = stabilizers
        .iter()
        .filter(|s| s.iter().any(|(q, _)| error.iter().any(|(e, _)| e == q)))
        .take(MAX_REDUCERS)
        .collect();
    (0..1usize << near.len())
        .map(|subset| {
            let mut product: BTreeMap<usize, Pauli> = error.iter().copied().collect();
            for (_, s) in near.iter().enumerate().filter(|(i, _)| subset >> i & 1 == 1) {
                for &(q, p) in *s {
                    let slot = product.entry(q).or_insert(Pauli::I);
                    *slot = slot.compose(p);
                }
            }
            product.values().filter(|p| !p.is_identity()).count()
        })
        .min()
        .unwrap_or(0)
}

/// Like [`analyze_circuit_faults`], for a syndrome round of a known code.
///
/// Three differences: misread measurements are included as faults; errors that
/// are equal up to a stabilizer count as the same error, so `data_weight` and
/// `is_hook_error` describe its lightest form (a hook covering a whole check is
/// harmless); and a logical fault counts as undetected only if it also escapes
/// a perfect measurement of every stabilizer afterwards.
pub fn analyze_syndrome_round(
    circuit: &Circuit,
    data_qubits: &[usize],
    ancilla_qubits: &[usize],
    stabilizers: &[Vec<(usize, Pauli)>],
    logical_operators: &[Vec<(usize, Pauli)>],
) -> FaultAnalysisReport {
    let mut faults = analyze_circuit_faults(circuit, data_qubits, ancilla_qubits, logical_operators).faults;
    for f in &mut faults {
        f.data_weight = weight_modulo_stabilizers(&f.final_data_paulis, stabilizers);
        f.is_hook_error &= f.data_weight >= 2;
    }
    for (idx, instr) in circuit.instructions.iter().enumerate() {
        if let Instruction::Measure { qubit } = instr {
            faults.push(PropagatedFault {
                location: FaultLocation {
                    instruction_index: idx,
                    gate_name: "measure".to_string(),
                    fault: Vec::new(),
                },
                final_data_paulis: Vec::new(),
                data_weight: 0,
                triggered_measurements: vec![*qubit],
                is_hook_error: false,
                flipped_logicals: Vec::new(),
            });
        }
    }
    faults.sort_by_key(|f| f.location.instruction_index);

    let undetected_logical_faults: Vec<_> = faults
        .iter()
        .filter(|f| {
            f.triggered_measurements.is_empty()
                && !f.flipped_logicals.is_empty()
                && !stabilizers.iter().any(|s| anticommutes_with_operator(&f.final_data_paulis, s))
        })
        .cloned()
        .collect();
    FaultAnalysisReport {
        total_faults: faults.len(),
        hook_errors: faults.iter().filter(|f| f.is_hook_error).cloned().collect(),
        min_undetected_logical_weight: undetected_logical_faults.iter().map(|f| f.location.fault.len()).min(),
        undetected_logical_faults,
        faults,
    }
}

/// Returns the minimum single-location fault weight that produces an
/// undetected logical flip, if any exists in `report`.
pub fn circuit_fault_distance_upper_bound(report: &FaultAnalysisReport) -> Option<usize> {
    report.min_undetected_logical_weight
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clifford_propagation_identities_hold() {
        // CNOT: X_c -> X_c X_t, Z_t -> Z_c Z_t, X_t -> X_t, Z_c -> Z_c.
        let mut f = PauliFrame::new(2);
        f.set(0, Pauli::X);
        f.propagate_instruction(&Instruction::Gate {
            name: "cnot".to_string(),
            qubits: vec![0, 1],
        });
        assert_eq!((f.get(0), f.get(1)), (Pauli::X, Pauli::X));

        let mut f = PauliFrame::new(2);
        f.set(1, Pauli::Z);
        f.propagate_instruction(&Instruction::Gate {
            name: "cnot".to_string(),
            qubits: vec![0, 1],
        });
        assert_eq!((f.get(0), f.get(1)), (Pauli::Z, Pauli::Z));

        // CZ: X_a -> X_a Z_b, Z_a -> Z_a.
        let mut f = PauliFrame::new(2);
        f.set(0, Pauli::X);
        f.propagate_instruction(&Instruction::Gate {
            name: "cz".to_string(),
            qubits: vec![0, 1],
        });
        assert_eq!((f.get(0), f.get(1)), (Pauli::X, Pauli::Z));

        // H: X <-> Z, S: X <-> Y.
        let mut f = PauliFrame::new(1);
        f.set(0, Pauli::X);
        f.propagate_instruction(&Instruction::Gate {
            name: "s".to_string(),
            qubits: vec![0],
        });
        assert_eq!(f.get(0), Pauli::Y);
        f.propagate_instruction(&Instruction::Gate {
            name: "h".to_string(),
            qubits: vec![0],
        });
        assert_eq!(f.get(0), Pauli::Y);
    }

    #[test]
    fn bit_flip_syndrome_circuit_detects_single_data_x_without_hooks() {
        let mut c = Circuit::new(5);
        c.cnot(0, 3).cnot(1, 3).cnot(1, 4).cnot(2, 4);
        c.measure(3).measure(4);

        let logical_x = vec![(0, Pauli::X), (1, Pauli::X), (2, Pauli::X)];
        let logical_z = vec![(0, Pauli::Z)];
        let report = analyze_circuit_faults(&c, &[0, 1, 2], &[3, 4], &[logical_x, logical_z]);
        assert!(report.total_faults > 0);
        // No single-qubit ancilla fault produces a weight-2+ data hook error on a weight-2 check.
        assert!(report
            .hook_errors
            .iter()
            .all(|f| f.location.fault.len() > 1));

        let prop = propagate_fault(&c, 0, &[(1, Pauli::X)], &[0, 1, 2], &[]);
        assert_eq!(prop.triggered_measurements, vec![3, 4]);
    }

    #[test]
    fn weight4_x_plaquette_flags_mid_round_hook_error() {
        // X-check plaquette on data 0,1,2,3 with ancilla 4.
        let mut c = Circuit::new(5);
        c.reset(4)
            .h(4)
            .cnot(4, 0)
            .cnot(4, 1)
            .cnot(4, 2)
            .cnot(4, 3)
            .h(4)
            .measure(4);

        // Inject X on ancilla 4 right after the second CNOT (instruction index 3).
        let prop = propagate_fault(&c, 3, &[(4, Pauli::X)], &[0, 1, 2, 3], &[]);
        assert!(prop.is_hook_error);
        assert_eq!(prop.data_weight, 2);
        assert_eq!(prop.final_data_paulis, vec![(2, Pauli::X), (3, Pauli::X)]);

        let report = analyze_circuit_faults(&c, &[0, 1, 2, 3], &[4], &[]);
        assert!(!report.hook_errors.is_empty());
    }

    #[test]
    fn detects_undetected_logical_fault_in_unprotected_circuit() {
        let mut c = Circuit::new(2);
        c.h(0).cnot(0, 1).measure(1);
        // Logical Z on qubit 0 is anticommuted by X on qubit 0, and if X hits after CNOT it's undetected.
        let logical_z = vec![(0, Pauli::Z)];
        let report = analyze_circuit_faults(&c, &[0], &[1], &[logical_z]);
        assert!(!report.undetected_logical_faults.is_empty());
        assert_eq!(circuit_fault_distance_upper_bound(&report), Some(1));
    }

    #[test]
    fn syndrome_round_reduces_hooks_by_stabilizers_and_counts_misreads() {
        let mut c = Circuit::new(5);
        c.reset(4).h(4).cnot(4, 0).cnot(4, 1).cnot(4, 2).cnot(4, 3).h(4).measure(4);
        let check: Vec<_> = (0..4).map(|q| (q, Pauli::X)).collect();
        let report = analyze_syndrome_round(&c, &[0, 1, 2, 3], &[4], &[check], &[]);
        // An X on the ancilla after one CNOT leaves XXX, which is one X up to the check.
        let after = |i: usize| {
            report.faults.iter().find(|f| f.location.instruction_index == i && f.location.fault == [(4, Pauli::X)]).unwrap()
        };
        assert_eq!((after(2).final_data_paulis.len(), after(2).data_weight), (3, 1));
        assert_eq!((after(3).data_weight, after(3).is_hook_error), (2, true));
        assert_eq!((after(1).data_weight, after(1).is_hook_error), (0, false));
        assert_eq!(report.faults.iter().filter(|f| f.location.gate_name == "measure").count(), 1);
    }
}
