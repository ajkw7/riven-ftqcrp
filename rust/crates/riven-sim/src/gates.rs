//! Unitary matrices for the circuit IR's gate names.

use crate::C64;

pub type Gate1 = [[C64; 2]; 2];
/// Row-major 4x4 over basis `|q0 q1>` with the first listed qubit most significant.
pub type Gate2 = [[C64; 4]; 4];

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

/// Matrix of a named one-qubit gate, or `None` if the name is unknown.
pub fn one_qubit(name: &str) -> Option<Gate1> {
    let (o, l) = (c(0.0, 0.0), c(1.0, 0.0));
    let r = std::f64::consts::FRAC_1_SQRT_2;
    Some(match name {
        "h" => [[c(r, 0.0), c(r, 0.0)], [c(r, 0.0), c(-r, 0.0)]],
        "x" => [[o, l], [l, o]],
        "y" => [[o, c(0.0, -1.0)], [c(0.0, 1.0), o]],
        "z" => [[l, o], [o, c(-1.0, 0.0)]],
        "s" => [[l, o], [o, c(0.0, 1.0)]],
        "sdg" => [[l, o], [o, c(0.0, -1.0)]],
        "t" => [[l, o], [o, c(r, r)]],
        "tdg" => [[l, o], [o, c(r, -r)]],
        _ => return None,
    })
}

/// Matrix of a named two-qubit gate, or `None` if the name is unknown.
pub fn two_qubit(name: &str) -> Option<Gate2> {
    let perm: [usize; 4] = match name {
        "cnot" => [0, 1, 3, 2],
        "swap" => [0, 2, 1, 3],
        "cz" => [0, 1, 2, 3],
        _ => return None,
    };
    let mut m = [[c(0.0, 0.0); 4]; 4];
    for (col, &row) in perm.iter().enumerate() {
        m[row][col] = c(1.0, 0.0);
    }
    if name == "cz" {
        m[3][3] = c(-1.0, 0.0);
    }
    Some(m)
}

/// True for gates the stabilizer tableau can execute.
pub fn is_clifford(name: &str) -> bool {
    matches!(name, "h" | "s" | "sdg" | "x" | "y" | "z" | "cnot" | "cz" | "swap")
}
