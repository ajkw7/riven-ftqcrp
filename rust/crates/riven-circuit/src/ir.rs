//! Circuit intermediate representation: the input to the scheduler.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Instruction {
    /// A named gate acting on one or more qubits. `name` must match a
    /// `riven_stabilizer::StabilizerTableau` primitive (h, s, sdg, x, y, z,
    /// cnot, cz, swap) when lowered to the stabilizer backend.
    Gate {
        name: String,
        qubits: Vec<usize>,
    },
    Measure {
        qubit: usize,
    },
    Reset {
        qubit: usize,
    },
    /// Synchronizes the listed qubits (or all qubits if empty) to the same
    /// point in time before anything after the barrier is scheduled.
    Barrier {
        qubits: Vec<usize>,
    },
    /// Marks a full stabilizer round boundary in the circuit.
    SyndromeRound {
        round: usize,
    },
}

impl Instruction {
    pub fn qubits(&self) -> Vec<usize> {
        match self {
            Instruction::Gate { qubits, .. } => qubits.clone(),
            Instruction::Measure { qubit } | Instruction::Reset { qubit } => vec![*qubit],
            Instruction::Barrier { qubits } => qubits.clone(),
            Instruction::SyndromeRound { .. } => vec![],
        }
    }

    /// A (label, qubits) pair for diagram rendering / other
    /// backend-agnostic introspection.
    pub fn describe(&self) -> (String, Vec<usize>) {
        match self {
            Instruction::Gate { name, qubits } => (name.clone(), qubits.clone()),
            Instruction::Measure { qubit } => ("measure".to_string(), vec![*qubit]),
            Instruction::Reset { qubit } => ("reset".to_string(), vec![*qubit]),
            Instruction::Barrier { qubits } => ("barrier".to_string(), qubits.clone()),
            Instruction::SyndromeRound { round } => (format!("syndrome_round_{round}"), vec![]),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Circuit {
    pub num_qubits: usize,
    pub instructions: Vec<Instruction>,
}

impl Circuit {
    pub fn new(num_qubits: usize) -> Self {
        Self {
            num_qubits,
            instructions: Vec::new(),
        }
    }

    fn push_gate(&mut self, name: &str, qubits: Vec<usize>) -> &mut Self {
        self.instructions.push(Instruction::Gate {
            name: name.to_string(),
            qubits,
        });
        self
    }

    pub fn h(&mut self, q: usize) -> &mut Self {
        self.push_gate("h", vec![q])
    }
    pub fn s(&mut self, q: usize) -> &mut Self {
        self.push_gate("s", vec![q])
    }
    pub fn sdg(&mut self, q: usize) -> &mut Self {
        self.push_gate("sdg", vec![q])
    }
    pub fn x(&mut self, q: usize) -> &mut Self {
        self.push_gate("x", vec![q])
    }
    pub fn y(&mut self, q: usize) -> &mut Self {
        self.push_gate("y", vec![q])
    }
    pub fn z(&mut self, q: usize) -> &mut Self {
        self.push_gate("z", vec![q])
    }
    pub fn cnot(&mut self, control: usize, target: usize) -> &mut Self {
        self.push_gate("cnot", vec![control, target])
    }
    pub fn cz(&mut self, a: usize, b: usize) -> &mut Self {
        self.push_gate("cz", vec![a, b])
    }
    pub fn swap(&mut self, a: usize, b: usize) -> &mut Self {
        self.push_gate("swap", vec![a, b])
    }
    pub fn measure(&mut self, q: usize) -> &mut Self {
        self.instructions.push(Instruction::Measure { qubit: q });
        self
    }
    pub fn reset(&mut self, q: usize) -> &mut Self {
        self.instructions.push(Instruction::Reset { qubit: q });
        self
    }
    pub fn barrier(&mut self, qubits: Vec<usize>) -> &mut Self {
        self.instructions.push(Instruction::Barrier { qubits });
        self
    }
    pub fn syndrome_round(&mut self, round: usize) -> &mut Self {
        self.instructions.push(Instruction::SyndromeRound { round });
        self
    }

    /// This circuit with a [`Instruction::SyndromeRound`] marker in front.
    pub fn starting_round(mut self, round: usize) -> Self {
        self.instructions.insert(0, Instruction::SyndromeRound { round });
        self
    }

    pub fn is_two_qubit(instr: &Instruction) -> bool {
        matches!(instr, Instruction::Gate { qubits, .. } if qubits.len() == 2)
    }
}
