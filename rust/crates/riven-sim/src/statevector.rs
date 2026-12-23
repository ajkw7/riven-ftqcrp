//! Dense state vector. Qubit 0 is the most significant bit of the basis index.

use crate::gates::{Gate1, Gate2};
use crate::C64;
use rand::Rng;

pub const MAX_QUBITS: usize = 26;

#[derive(Debug, Clone)]
pub struct StateVector {
    n: usize,
    amps: Vec<C64>,
}

impl StateVector {
    pub fn new(n: usize) -> Self {
        assert!(n <= MAX_QUBITS, "state vector limited to {MAX_QUBITS} qubits, got {n}");
        let mut amps = vec![C64::new(0.0, 0.0); 1 << n];
        amps[0] = C64::new(1.0, 0.0);
        Self { n, amps }
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    pub fn amplitudes(&self) -> &[C64] {
        &self.amps
    }

    fn mask(&self, q: usize) -> usize {
        assert!(q < self.n, "qubit index {q} out of range for {} qubits", self.n);
        1 << (self.n - 1 - q)
    }

    pub fn apply_1q(&mut self, q: usize, g: &Gate1) {
        let m = self.mask(q);
        for i in 0..self.amps.len() {
            if i & m == 0 {
                let (a, b) = (self.amps[i], self.amps[i | m]);
                self.amps[i] = g[0][0] * a + g[0][1] * b;
                self.amps[i | m] = g[1][0] * a + g[1][1] * b;
            }
        }
    }

    pub fn apply_2q(&mut self, a: usize, b: usize, g: &Gate2) {
        assert_ne!(a, b, "two-qubit gate needs distinct qubits");
        let (ma, mb) = (self.mask(a), self.mask(b));
        for i in 0..self.amps.len() {
            if i & (ma | mb) == 0 {
                let idx = [i, i | mb, i | ma, i | ma | mb];
                let old = idx.map(|k| self.amps[k]);
                for (row, &k) in idx.iter().enumerate() {
                    self.amps[k] = (0..4).map(|col| g[row][col] * old[col]).sum();
                }
            }
        }
    }

    pub fn prob_one(&self, q: usize) -> f64 {
        let m = self.mask(q);
        let p: f64 = self.amps.iter().enumerate().filter(|(i, _)| i & m != 0).map(|(_, a)| a.norm_sqr()).sum();
        p.clamp(0.0, 1.0)
    }

    pub fn measure(&mut self, q: usize, rng: &mut impl Rng) -> u8 {
        let p1 = self.prob_one(q);
        let bit = rng.gen::<f64>() < p1;
        let m = self.mask(q);
        let norm = if bit { p1 } else { 1.0 - p1 }.sqrt();
        for (i, a) in self.amps.iter_mut().enumerate() {
            *a = if (i & m != 0) == bit { *a / norm } else { C64::new(0.0, 0.0) };
        }
        u8::from(bit)
    }

    /// Bloch vector `(x, y, z)` of one qubit's reduced state.
    pub fn bloch(&self, q: usize) -> [f64; 3] {
        let m = self.mask(q);
        let mut off = C64::new(0.0, 0.0);
        let mut z = 0.0;
        for i in 0..self.amps.len() {
            if i & m == 0 {
                let (a, b) = (self.amps[i], self.amps[i | m]);
                off += a.conj() * b;
                z += a.norm_sqr() - b.norm_sqr();
            }
        }
        [2.0 * off.re, 2.0 * off.im, z]
    }
}
