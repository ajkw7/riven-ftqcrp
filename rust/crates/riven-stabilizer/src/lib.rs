//! CHP-style stabilizer tableau simulator (Aaronson & Gottesman, 2004,
//! "Improved Simulation of Stabilizer Circuits").
//!
//! Tracks a binary symplectic tableau of 2n rows (n destabilizers followed
//! by n stabilizers) over n qubits, each row storing an X-bit and a Z-bit
//! per qubit plus a phase bit r (0 -> +1, 1 -> -1). Clifford circuits
//! (H, S, CNOT, and derived gates) and computational-basis measurement run
//! in O(n) per gate and O(n^2) per measurement.

use rand::Rng;

#[derive(Clone, Debug)]
pub struct StabilizerTableau {
    n: usize,
    words: usize,
    // Row-major bit-packed storage: (2n+1) rows of `words` u64s each
    // (last row is scratch space used by measurement).
    x: Vec<u64>,
    z: Vec<u64>,
    r: Vec<u8>,
}

impl StabilizerTableau {
    /// Creates a tableau initialized to the |0...0> state: destabilizer i
    /// is X_i, stabilizer i is Z_i.
    pub fn new(n: usize) -> Self {
        let rows = 2 * n + 1;
        let words = n.div_ceil(64);
        let mut x = vec![0u64; rows * words];
        let mut z = vec![0u64; rows * words];
        let r = vec![0u8; rows];
        for i in 0..n {
            let word = i / 64;
            let mask = 1u64 << (i % 64);
            x[i * words + word] |= mask; // destabilizer i = X_i
            z[(n + i) * words + word] |= mask; // stabilizer i = Z_i
        }
        Self { n, words, x, z, r }
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    fn check_qubit(&self, q: usize) {
        assert!(
            q < self.n,
            "qubit index {q} out of range for {}-qubit tableau",
            self.n
        );
    }

    #[inline]
    fn bit(buf: &[u64], row_off: usize, word: usize, mask: u64) -> bool {
        (buf[row_off + word] & mask) != 0
    }

    #[inline]
    fn set_bit_val(buf: &mut [u64], row_off: usize, word: usize, mask: u64, val: bool) {
        if val {
            buf[row_off + word] |= mask;
        } else {
            buf[row_off + word] &= !mask;
        }
    }

    fn clear_row(&mut self, row: usize) {
        let off = row * self.words;
        self.x[off..off + self.words].fill(0);
        self.z[off..off + self.words].fill(0);
    }

    fn copy_row(&mut self, dst: usize, src: usize) {
        if dst == src {
            return;
        }
        let w = self.words;
        let dst_off = dst * w;
        let src_off = src * w;
        self.x.copy_within(src_off..src_off + w, dst_off);
        self.z.copy_within(src_off..src_off + w, dst_off);
    }

    /// Hadamard on qubit `a`.
    pub fn h(&mut self, a: usize) {
        self.check_qubit(a);
        let word = a / 64;
        let mask = 1u64 << (a % 64);
        for i in 0..2 * self.n {
            let off = i * self.words;
            let xa = Self::bit(&self.x, off, word, mask);
            let za = Self::bit(&self.z, off, word, mask);
            self.r[i] ^= (xa && za) as u8;
            Self::set_bit_val(&mut self.x, off, word, mask, za);
            Self::set_bit_val(&mut self.z, off, word, mask, xa);
        }
    }

    /// Phase gate S on qubit `a`.
    pub fn s(&mut self, a: usize) {
        self.check_qubit(a);
        let word = a / 64;
        let mask = 1u64 << (a % 64);
        for i in 0..2 * self.n {
            let off = i * self.words;
            let xa = Self::bit(&self.x, off, word, mask);
            let za = Self::bit(&self.z, off, word, mask);
            self.r[i] ^= (xa && za) as u8;
            if xa {
                self.z[off + word] ^= mask;
            }
        }
    }

    /// Inverse phase gate S^-1 on qubit `a`.
    pub fn sdg(&mut self, a: usize) {
        self.check_qubit(a);
        let word = a / 64;
        let mask = 1u64 << (a % 64);
        for i in 0..2 * self.n {
            let off = i * self.words;
            let xa = Self::bit(&self.x, off, word, mask);
            let za = Self::bit(&self.z, off, word, mask);
            self.r[i] ^= (xa && !za) as u8;
            if xa {
                self.z[off + word] ^= mask;
            }
        }
    }

    /// CNOT with control `a`, target `b`.
    pub fn cnot(&mut self, a: usize, b: usize) {
        self.check_qubit(a);
        self.check_qubit(b);
        assert_ne!(a, b, "CNOT control and target must differ");
        let wa = a / 64;
        let ma = 1u64 << (a % 64);
        let wb = b / 64;
        let mb = 1u64 << (b % 64);
        for i in 0..2 * self.n {
            let off = i * self.words;
            let xa = Self::bit(&self.x, off, wa, ma);
            let za = Self::bit(&self.z, off, wa, ma);
            let xb = Self::bit(&self.x, off, wb, mb);
            let zb = Self::bit(&self.z, off, wb, mb);
            self.r[i] ^= (xa && zb && (xb ^ za ^ true)) as u8;
            if xa {
                self.x[off + wb] ^= mb;
            }
            if zb {
                self.z[off + wa] ^= ma;
            }
        }
    }

    /// Pauli X on qubit `a`.
    pub fn x_gate(&mut self, a: usize) {
        self.check_qubit(a);
        let word = a / 64;
        let mask = 1u64 << (a % 64);
        for i in 0..2 * self.n {
            let off = i * self.words;
            self.r[i] ^= Self::bit(&self.z, off, word, mask) as u8;
        }
    }

    /// Pauli Z on qubit `a`.
    pub fn z_gate(&mut self, a: usize) {
        self.check_qubit(a);
        let word = a / 64;
        let mask = 1u64 << (a % 64);
        for i in 0..2 * self.n {
            let off = i * self.words;
            self.r[i] ^= Self::bit(&self.x, off, word, mask) as u8;
        }
    }

    /// Pauli Y on qubit `a`.
    pub fn y_gate(&mut self, a: usize) {
        self.check_qubit(a);
        let word = a / 64;
        let mask = 1u64 << (a % 64);
        for i in 0..2 * self.n {
            let off = i * self.words;
            let xa = Self::bit(&self.x, off, word, mask);
            let za = Self::bit(&self.z, off, word, mask);
            self.r[i] ^= (xa ^ za) as u8;
        }
    }

    /// Controlled-Z on qubits `a` and `b`.
    pub fn cz(&mut self, a: usize, b: usize) {
        self.check_qubit(a);
        self.check_qubit(b);
        assert_ne!(a, b, "CZ qubits must differ");
        let wa = a / 64;
        let ma = 1u64 << (a % 64);
        let wb = b / 64;
        let mb = 1u64 << (b % 64);
        for i in 0..2 * self.n {
            let off = i * self.words;
            let xa = Self::bit(&self.x, off, wa, ma);
            let za = Self::bit(&self.z, off, wa, ma);
            let xb = Self::bit(&self.x, off, wb, mb);
            let zb = Self::bit(&self.z, off, wb, mb);
            self.r[i] ^= (xa && xb && (za ^ zb)) as u8;
            if xb {
                self.z[off + wa] ^= ma;
            }
            if xa {
                self.z[off + wb] ^= mb;
            }
        }
    }

    /// SWAP qubits `a` and `b`.
    pub fn swap(&mut self, a: usize, b: usize) {
        self.check_qubit(a);
        self.check_qubit(b);
        if a == b {
            return;
        }
        let wa = a / 64;
        let ma = 1u64 << (a % 64);
        let wb = b / 64;
        let mb = 1u64 << (b % 64);
        for i in 0..2 * self.n {
            let off = i * self.words;
            let xa = Self::bit(&self.x, off, wa, ma);
            let xb = Self::bit(&self.x, off, wb, mb);
            Self::set_bit_val(&mut self.x, off, wa, ma, xb);
            Self::set_bit_val(&mut self.x, off, wb, mb, xa);
            let za = Self::bit(&self.z, off, wa, ma);
            let zb = Self::bit(&self.z, off, wb, mb);
            Self::set_bit_val(&mut self.z, off, wa, ma, zb);
            Self::set_bit_val(&mut self.z, off, wb, mb, za);
        }
    }

    /// Sets row `h` to the product of rows `h` and `i` (the CHP `rowsum`
    /// primitive used internally by measurement).
    fn rowsum(&mut self, h: usize, i: usize) {
        let w = self.words;
        let h_off = h * w;
        let i_off = i * w;
        let mut sum: i32 = 2 * self.r[h] as i32 + 2 * self.r[i] as i32;
        for word in 0..w {
            let x1 = self.x[i_off + word];
            let z1 = self.z[i_off + word];
            let x2 = self.x[h_off + word];
            let z2 = self.z[h_off + word];
            let pos = (x1 & z1 & !x2 & z2) | (x1 & !z1 & x2 & z2) | (!x1 & z1 & x2 & !z2);
            let neg = (x1 & z1 & x2 & !z2) | (x1 & !z1 & !x2 & z2) | (!x1 & z1 & x2 & z2);
            sum += pos.count_ones() as i32 - neg.count_ones() as i32;
        }
        let sum_mod4 = sum.rem_euclid(4);
        debug_assert!(
            sum_mod4 == 0 || sum_mod4 == 2,
            "rowsum: invalid phase sum {sum_mod4}"
        );
        self.r[h] = if sum_mod4 == 0 { 0 } else { 1 };
        for word in 0..w {
            self.x[h_off + word] ^= self.x[i_off + word];
            self.z[h_off + word] ^= self.z[i_off + word];
        }
    }

    /// Measures qubit `a` in the computational (Z) basis, collapsing the
    /// tableau. Returns the outcome (0 or 1).
    pub fn measure(&mut self, a: usize, rng: &mut impl Rng) -> u8 {
        self.check_qubit(a);
        let n = self.n;
        let word = a / 64;
        let mask = 1u64 << (a % 64);
        let random_row = (n..2 * n).find(|&p| Self::bit(&self.x, p * self.words, word, mask));

        if let Some(p) = random_row {
            for i in 0..2 * n {
                // Row `p - n` anticommutes with row `p`, and is replaced below.
                if i != p && i != p - n && Self::bit(&self.x, i * self.words, word, mask) {
                    self.rowsum(i, p);
                }
            }
            self.copy_row(p - n, p);
            self.r[p - n] = self.r[p];

            self.clear_row(p);
            self.z[p * self.words + word] |= mask;
            let outcome: u8 = if rng.gen_bool(0.5) { 1 } else { 0 };
            self.r[p] = outcome;
            outcome
        } else {
            let scratch = 2 * n;
            self.clear_row(scratch);
            self.r[scratch] = 0;
            for i in 0..n {
                if Self::bit(&self.x, i * self.words, word, mask) {
                    self.rowsum(scratch, n + i);
                }
            }
            self.r[scratch]
        }
    }

    /// Returns the current stabilizer generators as signed Pauli strings,
    /// e.g. "+XIZ", for inspection/visualization.
    pub fn stabilizers(&self) -> Vec<String> {
        let n = self.n;
        (n..2 * n)
            .map(|i| {
                let off = i * self.words;
                let mut s = String::with_capacity(n + 1);
                s.push(if self.r[i] == 0 { '+' } else { '-' });
                for j in 0..n {
                    let word = j / 64;
                    let mask = 1u64 << (j % 64);
                    let c = match (
                        Self::bit(&self.x, off, word, mask),
                        Self::bit(&self.z, off, word, mask),
                    ) {
                        (false, false) => 'I',
                        (true, false) => 'X',
                        (false, true) => 'Z',
                        (true, true) => 'Y',
                    };
                    s.push(c);
                }
                s
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn measuring_a_y_eigenstate_does_not_panic() {
        let mut ones = 0;
        for seed in 0..200 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut t = StabilizerTableau::new(1);
            t.h(0);
            t.s(0);
            t.h(0);
            let outcome = t.measure(0, &mut rng);
            assert_eq!(t.measure(0, &mut rng), outcome);
            ones += outcome;
        }
        assert!((60..140).contains(&ones), "{ones}");
    }

    #[test]
    fn identity_tableau_stabilizers() {
        let t = StabilizerTableau::new(2);
        assert_eq!(t.stabilizers(), vec!["+ZI", "+IZ"]);
    }

    #[test]
    fn hadamard_then_measure_is_random() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut ones = 0;
        for _ in 0..200 {
            let mut t = StabilizerTableau::new(1);
            t.h(0);
            ones += t.measure(0, &mut rng) as i32;
        }
        assert!(
            ones > 60 && ones < 140,
            "expected roughly balanced outcomes, got {ones}/200 ones"
        );
    }

    #[test]
    fn bell_pair_measurements_are_correlated() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..50 {
            let mut t = StabilizerTableau::new(2);
            t.h(0);
            t.cnot(0, 1);
            let m0 = t.measure(0, &mut rng);
            let m1 = t.measure(1, &mut rng);
            assert_eq!(m0, m1, "Bell pair measurements should always agree");
        }
    }

    #[test]
    fn x_gate_flips_deterministic_measurement() {
        let mut rng = StdRng::seed_from_u64(3);
        let mut t = StabilizerTableau::new(1);
        assert_eq!(t.measure(0, &mut rng), 0);
        let mut t2 = StabilizerTableau::new(1);
        t2.x_gate(0);
        assert_eq!(t2.measure(0, &mut rng), 1);
    }

    #[test]
    fn ghz_state_all_qubits_correlated() {
        let mut rng = StdRng::seed_from_u64(4);
        for _ in 0..50 {
            let mut t = StabilizerTableau::new(3);
            t.h(0);
            t.cnot(0, 1);
            t.cnot(0, 2);
            let m0 = t.measure(0, &mut rng);
            let m1 = t.measure(1, &mut rng);
            let m2 = t.measure(2, &mut rng);
            assert_eq!(m0, m1);
            assert_eq!(m1, m2);
        }
    }

    #[test]
    fn multi_word_ghz_and_derived_gates() {
        let mut rng = StdRng::seed_from_u64(5);
        let mut t = StabilizerTableau::new(70);
        t.h(0);
        t.cnot(0, 65);
        t.swap(65, 69);
        assert_eq!(t.measure(0, &mut rng), t.measure(69, &mut rng));

        let mut t2 = StabilizerTableau::new(2);
        t2.h(0);
        t2.s(0);
        t2.sdg(0);
        t2.h(0);
        assert_eq!(t2.measure(0, &mut rng), 0);

        let mut t3 = StabilizerTableau::new(2);
        t3.h(0);
        t3.h(1);
        t3.cz(0, 1);
        t3.h(1);
        t3.cnot(0, 1);
        t3.h(0);
        assert_eq!(t3.measure(0, &mut rng), 0);
        assert_eq!(t3.measure(1, &mut rng), 0);

        let mut t4 = StabilizerTableau::new(1);
        t4.y_gate(0);
        assert_eq!(t4.measure(0, &mut rng), 1);
    }
}
