//! Stabilizers and logical operators under Pauli measurements.
//!
//! Signs are not tracked: a random outcome only changes which Pauli has to be
//! applied (or remembered) afterwards, not which logical gate was performed.

use riven_decoders::gf2::BitMatrix;

/// A Pauli operator modulo phase; `x` and `z` are sorted qubit lists.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Op {
    pub x: Vec<usize>,
    pub z: Vec<usize>,
}

fn xor(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out: Vec<usize> = a.iter().filter(|q| !b.contains(q)).chain(b.iter().filter(|q| !a.contains(q))).copied().collect();
    out.sort_unstable();
    out
}

fn odd_overlap(a: &[usize], b: &[usize]) -> bool {
    a.iter().filter(|q| b.contains(q)).count() % 2 == 1
}

impl Op {
    /// Product of X on `qubits`; a qubit listed twice cancels.
    pub fn x(qubits: &[usize]) -> Self {
        Self { x: qubits.iter().fold(Vec::new(), |a, &q| xor(&a, &[q])), z: Vec::new() }
    }

    pub fn z(qubits: &[usize]) -> Self {
        Self { z: Self::x(qubits).x, x: Vec::new() }
    }

    pub fn times(&self, other: &Op) -> Op {
        Op { x: xor(&self.x, &other.x), z: xor(&self.z, &other.z) }
    }

    pub fn commutes(&self, other: &Op) -> bool {
        odd_overlap(&self.x, &other.z) == odd_overlap(&self.z, &other.x)
    }

    fn row(&self, n: usize) -> Vec<usize> {
        self.x.iter().copied().chain(self.z.iter().map(|q| q + n)).collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// Already fixed by the stabilizers.
    Determined,
    /// 50/50, and projects the state.
    Random,
}

/// A stabilizer code together with the logical operators it carries.
#[derive(Debug, Clone)]
pub struct CodeFrame {
    n: usize,
    stabilizers: Vec<Op>,
    logicals: Vec<Op>,
}

impl CodeFrame {
    /// `n` qubits, all in |0>, and no logical qubits.
    pub fn zeros(n: usize) -> Self {
        Self { n, stabilizers: (0..n).map(|q| Op::z(&[q])).collect(), logicals: Vec::new() }
    }

    pub fn stabilizers(&self) -> &[Op] {
        &self.stabilizers
    }

    /// Turns the stabilizer `z` into a logical degree of freedom: `z` becomes the
    /// logical Z and `x` the logical X. Returns the index of the logical X; Z follows it.
    pub fn free_logical(&mut self, x: Op, z: Op) -> Result<usize, String> {
        if x.commutes(&z) {
            return Err("logical X and Z must anticommute".into());
        }
        if !self.contains(&z) {
            return Err("logical Z is not a stabilizer yet".into());
        }
        // Make every other generator commute with X; what remains anticommuting is dropped.
        let pivot = self.stabilizers.iter().position(|s| !s.commutes(&x)).expect("z is in the group and anticommutes with x");
        let p = self.stabilizers.swap_remove(pivot);
        for s in &mut self.stabilizers {
            if !s.commutes(&x) {
                *s = s.times(&p);
            }
        }
        if let Some(l) = self.logicals.iter().position(|l| !l.commutes(&x) || !l.commutes(&z)) {
            return Err(format!("operator clashes with logical {l}"));
        }
        self.logicals.extend([x, z]);
        Ok(self.logicals.len() - 2)
    }

    pub fn logical(&self, i: usize) -> &Op {
        &self.logicals[i]
    }

    /// Projects onto an eigenstate of `op`. Fails, leaving the frame unchanged,
    /// if that would reveal logical information.
    pub fn measure(&mut self, op: &Op) -> Result<Outcome, String> {
        match self.stabilizers.iter().position(|s| !s.commutes(op)) {
            Some(i) => {
                let pivot = std::mem::replace(&mut self.stabilizers[i], op.clone());
                for s in self.stabilizers.iter_mut().chain(&mut self.logicals) {
                    if !s.commutes(op) {
                        *s = s.times(&pivot);
                    }
                }
                Ok(Outcome::Random)
            }
            None if self.logicals.iter().any(|l| !l.commutes(op)) => Err(format!("measuring {op:?} would collapse a logical qubit")),
            None if self.contains(op) => Ok(Outcome::Determined),
            None => {
                self.stabilizers.push(op.clone());
                Ok(Outcome::Random)
            }
        }
    }

    pub fn measure_all<'a>(&mut self, ops: impl IntoIterator<Item = &'a Op>) -> Result<(), String> {
        ops.into_iter().try_for_each(|o| self.measure(o).map(drop))
    }

    /// True if `op` is a product of stabilizers.
    pub fn contains(&self, op: &Op) -> bool {
        let rows: Vec<Vec<usize>> = self.stabilizers.iter().map(|s| s.row(self.n)).collect();
        let mut m = BitMatrix::from_supports(2 * self.n, &rows);
        let rank = m.rank();
        m.push_support(&op.row(self.n));
        m.rank() == rank
    }

    /// True if `a` and `b` act identically on the code space.
    pub fn equivalent(&self, a: &Op, b: &Op) -> bool {
        self.contains(&a.times(b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teleportation_moves_a_qubit() {
        // Qubit 0 carries the state; 1 and 2 become a Bell pair, then 0-1 is Bell-measured.
        let mut f = CodeFrame::zeros(3);
        let l = f.free_logical(Op::x(&[0]), Op::z(&[0])).unwrap();
        f.measure_all(&[Op::x(&[1, 2]), Op::z(&[1, 2])]).unwrap();
        f.measure_all(&[Op::x(&[0, 1]), Op::z(&[0, 1])]).unwrap();
        assert!(f.equivalent(f.logical(l), &Op::x(&[2])));
        assert!(f.equivalent(f.logical(l + 1), &Op::z(&[2])));
    }

    #[test]
    fn measuring_logical_information_is_refused() {
        let mut f = CodeFrame::zeros(2);
        f.free_logical(Op::x(&[0, 1]), Op::z(&[0])).unwrap();
        assert!(f.measure(&Op::z(&[0])).is_err());
        assert_eq!(f.measure(&Op::z(&[0, 1])), Ok(Outcome::Determined));
    }
}
