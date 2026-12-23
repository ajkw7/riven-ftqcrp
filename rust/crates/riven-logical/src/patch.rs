//! Rotated surface-code patches on a shared grid of data qubits.
//!
//! Every plaquette has a type fixed by its position on the grid (X on even
//! `row + col`, Z on odd), so patches that share the grid can be merged by
//! measuring the checks of their union. Patches have X boundaries at the top
//! and bottom and Z boundaries at the sides: logical X is a column and logical
//! Z a row. Merging side by side measures `X_a X_b`, merging vertically `Z_a Z_b`.

use crate::frame::{CodeFrame, Op};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub row: usize,
    pub col: usize,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    X,
    Z,
}

#[derive(Debug, Clone, Copy)]
pub struct Grid {
    pub rows: usize,
    pub cols: usize,
}

/// A check: its basis and the grid coordinates it covers.
pub type PatchCheck = (Basis, Vec<(usize, usize)>);

impl Region {
    pub fn square(row: usize, col: usize, d: usize) -> Self {
        Self { row, col, rows: d, cols: d }
    }

    pub fn cells(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (self.row..self.row + self.rows).flat_map(move |r| (self.col..self.col + self.cols).map(move |c| (r, c)))
    }

    pub fn contains(&self, (r, c): (usize, usize)) -> bool {
        (self.row..self.row + self.rows).contains(&r) && (self.col..self.col + self.cols).contains(&c)
    }

    /// Checks of the patch: all bulk plaquettes, X pairs along the top and
    /// bottom, and Z pairs along the sides.
    pub fn checks(&self) -> Vec<PatchCheck> {
        let mut out = Vec::new();
        for r in self.row..=self.row + self.rows {
            for c in self.col..=self.col + self.cols {
                let basis = if (r + c) % 2 == 0 { Basis::X } else { Basis::Z };
                let cells: Vec<_> = [(1, 1), (1, 0), (0, 1), (0, 0)]
                    .iter()
                    .filter(|&&(dr, dc)| r >= dr && c >= dc)
                    .map(|&(dr, dc)| (r - dr, c - dc))
                    .filter(|&q| self.contains(q))
                    .collect();
                let on_top_or_bottom = r == self.row || r == self.row + self.rows;
                let keep = match cells.len() {
                    4 => true,
                    2 => on_top_or_bottom == (basis == Basis::X),
                    _ => false,
                };
                if keep {
                    out.push((basis, cells));
                }
            }
        }
        out
    }

    fn union(&self, other: &Region) -> Region {
        let (row, col) = (self.row.min(other.row), self.col.min(other.col));
        let end = |a: usize, b: usize, c: usize, d: usize| (a + b).max(c + d);
        Region {
            row,
            col,
            rows: end(self.row, self.rows, other.row, other.rows) - row,
            cols: end(self.col, self.cols, other.col, other.cols) - col,
        }
    }
}

impl Grid {
    pub fn num_qubits(&self) -> usize {
        self.rows * self.cols
    }

    pub fn index(&self, (r, c): (usize, usize)) -> usize {
        assert!(r < self.rows && c < self.cols, "({r}, {c}) is outside the grid");
        r * self.cols + c
    }

    fn op(&self, basis: Basis, cells: &[(usize, usize)]) -> Op {
        let q: Vec<usize> = cells.iter().map(|&c| self.index(c)).collect();
        match basis {
            Basis::X => Op::x(&q),
            Basis::Z => Op::z(&q),
        }
    }

    pub fn logical_x(&self, r: &Region) -> Op {
        let cells: Vec<_> = r.cells().filter(|c| c.1 == r.col).collect();
        self.op(Basis::X, &cells)
    }

    pub fn logical_z(&self, r: &Region) -> Op {
        let cells: Vec<_> = r.cells().filter(|c| c.0 == r.row).collect();
        self.op(Basis::Z, &cells)
    }

    fn check_ops(&self, r: &Region) -> Vec<Op> {
        r.checks().iter().map(|(b, cells)| self.op(*b, cells)).collect()
    }

    /// Encodes a patch out of physical qubits prepared in `basis`, leaving its
    /// logical qubit in the +1 state of that basis.
    pub fn prepare(&self, f: &mut CodeFrame, r: &Region, basis: Basis) -> Result<(), String> {
        for q in r.cells() {
            f.measure(&self.op(basis, &[q]))?;
        }
        f.measure_all(&self.check_ops(r))
    }

    /// Encodes a patch holding an unknown state; returns its logical index in `f`.
    pub fn encode(&self, f: &mut CodeFrame, r: &Region) -> Result<usize, String> {
        self.prepare(f, r, Basis::Z)?;
        f.free_logical(self.logical_x(r), self.logical_z(r))
    }

    /// Fuses two patches separated by a seam of free qubits and splits them
    /// again. Side by side this measures `X_a X_b`, stacked `Z_a Z_b`.
    pub fn joint_measurement(&self, f: &mut CodeFrame, a: &Region, b: &Region) -> Result<Basis, String> {
        let merged = a.union(b);
        let (measured, seam_basis) = if a.row == b.row && a.rows == b.rows {
            (Basis::X, Basis::Z)
        } else if a.col == b.col && a.cols == b.cols {
            (Basis::Z, Basis::X)
        } else {
            return Err("patches must be aligned side by side or on top of each other".into());
        };
        let seam: Vec<_> = merged.cells().filter(|&q| !a.contains(q) && !b.contains(q)).collect();
        if seam.is_empty() {
            return Err("patches need at least one row or column of qubits between them".into());
        }
        for &q in &seam {
            f.measure(&self.op(seam_basis, &[q]))?;
        }
        f.measure_all(&self.check_ops(&merged))?;
        for &q in &seam {
            f.measure(&self.op(seam_basis, &[q]))?;
        }
        f.measure_all(&self.check_ops(a))?;
        f.measure_all(&self.check_ops(b))?;
        Ok(measured)
    }

    /// Moves a patch by growing it over the destination and releasing the origin.
    pub fn move_patch(&self, f: &mut CodeFrame, from: &Region, to: &Region) -> Result<(), String> {
        let basis = match (from.row == to.row, from.col == to.col) {
            (true, _) => Basis::Z,
            (_, true) => Basis::X,
            _ => return Err("move along one axis at a time".into()),
        };
        if (from.rows, from.cols) != (to.rows, to.cols) {
            return Err("a move keeps the patch size".into());
        }
        let grown = from.union(to);
        for q in grown.cells().filter(|&q| !from.contains(q)) {
            f.measure(&self.op(basis, &[q]))?;
        }
        f.measure_all(&self.check_ops(&grown))?;
        for q in grown.cells().filter(|&q| !to.contains(q)) {
            f.measure(&self.op(basis, &[q]))?;
        }
        f.measure_all(&self.check_ops(to))
    }
}

/// What a logical two-qubit gate did to `[X_c, Z_c, X_t, Z_t]`: for each, which
/// of the four it is multiplied out of afterwards.
pub type GateAction = [Vec<&'static str>; 4];

pub(crate) fn action_of(f: &CodeFrame, before: &[Op; 4]) -> Option<GateAction> {
    let names = ["Xc", "Zc", "Xt", "Zt"];
    let find = |i: usize| {
        (0..16u32).find_map(|mask| {
            let product = (0..4).filter(|j| mask >> j & 1 == 1).fold(Op::default(), |a, j| a.times(&before[j]));
            f.equivalent(f.logical(i), &product).then(|| (0..4).filter(|j| mask >> j & 1 == 1).map(|j| names[j]).collect())
        })
    };
    Some([find(0)?, find(1)?, find(2)?, find(3)?])
}

/// The action every CNOT must have.
pub fn cnot_action() -> GateAction {
    [vec!["Xc", "Xt"], vec!["Zc"], vec!["Xt"], vec!["Zc", "Zt"]]
}

/// Lattice-surgery CNOT between two distance-`d` patches through a |+> ancilla
/// patch. Returns the gate's measured action on the logical operators.
pub fn surgery_cnot(d: usize) -> Result<GateAction, String> {
    if d < 2 {
        return Err("distance must be >= 2".into());
    }
    let step = d + 1 + (d + 1) % 2; // an even offset keeps every patch's check pattern alike
    let grid = Grid { rows: step + d, cols: step + d };
    let control = Region::square(0, 0, d);
    let ancilla = Region::square(step, 0, d);
    let target = Region::square(step, step, d);
    let mut f = CodeFrame::zeros(grid.num_qubits());
    grid.encode(&mut f, &control)?;
    grid.encode(&mut f, &target)?;
    let before = [grid.logical_x(&control), grid.logical_z(&control), grid.logical_x(&target), grid.logical_z(&target)];
    grid.prepare(&mut f, &ancilla, Basis::X)?;
    grid.joint_measurement(&mut f, &control, &ancilla)?; // ZZ
    grid.joint_measurement(&mut f, &ancilla, &target)?; // XX
    for q in ancilla.cells() {
        f.measure(&grid.op(Basis::Z, &[q]))?;
    }
    action_of(&f, &before).ok_or_else(|| "logical operators left the code".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::Outcome;

    #[test]
    fn patches_of_any_shape_encode_one_qubit() {
        for (rows, cols) in [(3, 3), (3, 4), (4, 3), (5, 5), (3, 7), (2, 2)] {
            for (row, col) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let r = Region { row, col, rows, cols };
                assert_eq!(r.checks().len(), rows * cols - 1, "{r:?}");
                let g = Grid { rows: row + rows, cols: col + cols };
                g.encode(&mut CodeFrame::zeros(g.num_qubits()), &r).unwrap();
            }
        }
    }

    #[test]
    fn surgery_on_product_states_makes_a_bell_pair() {
        let g = Grid { rows: 3, cols: 7 };
        let (a, b) = (Region::square(0, 0, 3), Region::square(0, 4, 3));
        let mut f = CodeFrame::zeros(g.num_qubits());
        g.prepare(&mut f, &a, Basis::Z).unwrap();
        g.prepare(&mut f, &b, Basis::Z).unwrap();
        let (xx, zz) = (g.logical_x(&a).times(&g.logical_x(&b)), g.logical_z(&a).times(&g.logical_z(&b)));
        assert!(!f.contains(&xx));
        assert_eq!(g.joint_measurement(&mut f, &a, &b), Ok(Basis::X));
        assert!(f.contains(&xx) && f.contains(&zz));
        assert_eq!(f.measure(&g.logical_z(&a)), Ok(Outcome::Random));
    }

    #[test]
    fn surgery_implements_a_cnot() {
        for d in [2, 3, 4, 5] {
            assert_eq!(surgery_cnot(d).unwrap(), cnot_action(), "d = {d}");
        }
    }

    #[test]
    fn moving_a_patch_carries_the_logical_qubit() {
        let g = Grid { rows: 8, cols: 8 };
        let (a, b, c) = (Region::square(0, 0, 3), Region::square(0, 5, 3), Region::square(4, 5, 3));
        let mut f = CodeFrame::zeros(g.num_qubits());
        let l = g.encode(&mut f, &a).unwrap();
        for (from, to) in [(a, b), (b, c)] {
            g.move_patch(&mut f, &from, &to).unwrap();
            assert!(f.equivalent(f.logical(l), &g.logical_x(&to)));
            assert!(f.equivalent(f.logical(l + 1), &g.logical_z(&to)));
        }
        assert!(g.move_patch(&mut f, &c, &a).is_err(), "diagonal moves need two steps");
    }
}
