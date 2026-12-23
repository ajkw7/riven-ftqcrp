//! Defect qubits in a planar code and a CNOT by braiding.
//!
//! Qubits live on the edges of a square lattice, with an X check on every
//! vertex and a Z check on every face. Switching off two faces leaves one
//! logical qubit (a "face pair": logical Z is a loop around one hole, logical X
//! a chain joining the holes); two switched-off vertices do the same with X and
//! Z exchanged. Dragging a hole of a face pair around a hole of a vertex pair
//! performs a CNOT controlled by the face pair.

use crate::frame::{CodeFrame, Op};
use crate::patch::{action_of, GateAction};

/// Lattice of `rows x cols` faces, `(rows + 1) x (cols + 1)` vertices.
#[derive(Debug, Clone, Copy)]
pub struct EdgeLattice {
    pub rows: usize,
    pub cols: usize,
}

type Site = (usize, usize);

impl EdgeLattice {
    pub fn num_qubits(&self) -> usize {
        (self.rows + 1) * self.cols + self.rows * (self.cols + 1)
    }

    /// Edge from vertex `(r, c)` to `(r, c + 1)`.
    fn horizontal(&self, r: usize, c: usize) -> usize {
        r * self.cols + c
    }

    /// Edge from vertex `(r, c)` to `(r + 1, c)`.
    fn vertical(&self, r: usize, c: usize) -> usize {
        (self.rows + 1) * self.cols + r * (self.cols + 1) + c
    }

    fn face(&self, (r, c): Site) -> Op {
        Op::z(&[self.horizontal(r, c), self.horizontal(r + 1, c), self.vertical(r, c), self.vertical(r, c + 1)])
    }

    fn vertex(&self, (r, c): Site) -> Op {
        let mut q = Vec::new();
        if c > 0 {
            q.push(self.horizontal(r, c - 1));
        }
        if c < self.cols {
            q.push(self.horizontal(r, c));
        }
        if r > 0 {
            q.push(self.vertical(r - 1, c));
        }
        if r < self.rows {
            q.push(self.vertical(r, c));
        }
        Op::x(&q)
    }

    /// Edge shared by two neighbouring faces.
    fn between_faces(&self, a: Site, b: Site) -> Option<usize> {
        match (a.0.abs_diff(b.0), a.1.abs_diff(b.1)) {
            (0, 1) => Some(self.vertical(a.0, a.1.max(b.1))),
            (1, 0) => Some(self.horizontal(a.0.max(b.0), a.1)),
            _ => None,
        }
    }

    /// Edge joining two neighbouring vertices.
    fn between_vertices(&self, a: Site, b: Site) -> Option<usize> {
        match (a.0.abs_diff(b.0), a.1.abs_diff(b.1)) {
            (0, 1) => Some(self.horizontal(a.0, a.1.min(b.1))),
            (1, 0) => Some(self.vertical(a.0.min(b.0), a.1)),
            _ => None,
        }
    }

    fn chain(&self, path: &[Site], edge: impl Fn(&Self, Site, Site) -> Option<usize>) -> Result<Vec<usize>, String> {
        path.windows(2).map(|w| edge(self, w[0], w[1]).ok_or_else(|| format!("{:?} and {:?} are not neighbours", w[0], w[1]))).collect()
    }
}

/// A planar code with a face pair (control) and a vertex pair (target).
pub struct DefectCode {
    lattice: EdgeLattice,
    frame: CodeFrame,
    faces: [Site; 2],
    start: [Op; 4],
}

impl DefectCode {
    /// Holes are given as straight or bent paths; only their end points are switched off.
    pub fn new(lattice: EdgeLattice, face_path: &[Site], vertex_path: &[Site]) -> Result<Self, String> {
        let (Some(&f0), Some(&f1), Some(&v0), Some(&v1)) = (face_path.first(), face_path.last(), vertex_path.first(), vertex_path.last()) else {
            return Err("each pair needs a path".into());
        };
        if f0 == f1 || v0 == v1 {
            return Err("the two holes of a pair must differ".into());
        }
        let mut frame = CodeFrame::zeros(lattice.num_qubits());
        for r in 0..=lattice.rows {
            for c in 0..=lattice.cols {
                if (r, c) != v0 && (r, c) != v1 {
                    frame.measure(&lattice.vertex((r, c)))?;
                }
            }
        }
        // All faces are +1 on |0...0>, so the face pair starts as a product of stabilizers.
        let (xc, zc) = (Op::x(&lattice.chain(face_path, EdgeLattice::between_faces)?), lattice.face(f0));
        let (xt, zt) = (lattice.vertex(v0), Op::z(&lattice.chain(vertex_path, EdgeLattice::between_vertices)?));
        frame.free_logical(xc.clone(), zc.clone())?;
        frame.free_logical(xt.clone(), zt.clone())?;
        Ok(Self { lattice, frame, faces: [f0, f1], start: [xc, zc, xt, zt] })
    }

    /// Moves a hole of the face pair one step: the edge into the next face is
    /// measured out, then the vacated face is switched back on.
    pub fn step(&mut self, hole: usize, to: Site) -> Result<(), String> {
        let from = self.faces[hole];
        let edge = self.lattice.between_faces(from, to).ok_or_else(|| format!("{from:?} and {to:?} are not neighbours"))?;
        if to == self.faces[1 - hole] {
            return Err("the two holes of the pair would touch".into());
        }
        self.frame.measure(&Op::x(&[edge]))?;
        self.frame.measure(&self.lattice.face(from))?;
        self.faces[hole] = to;
        Ok(())
    }

    /// Current logical operators expressed in the original ones, if the holes are back home.
    pub fn action(&self) -> Option<GateAction> {
        action_of(&self.frame, &self.start)
    }
}

/// Braids one hole of a face pair around one hole of a vertex pair, or along an
/// equally long loop that encloses nothing. Returns the gate it performs.
pub fn braid(enclose: bool) -> Result<GateAction, String> {
    let lattice = EdgeLattice { rows: 6, cols: 7 };
    let face_path = [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5)];
    // The loop below runs through faces (1..=3, 1..=3) and encloses the vertices (2..=3, 2..=3).
    let vertex_path: &[Site] = if enclose { &[(3, 3), (4, 3), (5, 3)] } else { &[(4, 5), (5, 5)] };
    let mut code = DefectCode::new(lattice, &face_path, vertex_path)?;
    for to in [(2, 1), (3, 1), (3, 2), (3, 3), (2, 3), (1, 3), (1, 2), (1, 1)] {
        code.step(0, to)?;
    }
    code.action().ok_or_else(|| "logical operators left the code".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patch::cnot_action;

    #[test]
    fn braiding_is_a_cnot_and_an_empty_loop_is_the_identity() {
        assert_eq!(braid(true).unwrap(), cnot_action());
        assert_eq!(braid(false).unwrap(), [vec!["Xc"], vec!["Zc"], vec!["Xt"], vec!["Zt"]]);
    }

    #[test]
    fn holes_cannot_jump_or_collide() {
        let lattice = EdgeLattice { rows: 4, cols: 5 };
        let mut code = DefectCode::new(lattice, &[(1, 1), (1, 2)], &[(3, 3), (3, 4)]).unwrap();
        assert!(code.step(0, (3, 3)).is_err());
        assert!(code.step(0, (1, 2)).is_err());
    }
}
