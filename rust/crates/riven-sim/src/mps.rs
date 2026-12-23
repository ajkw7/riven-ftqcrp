//! Matrix-product states with bounded bond dimension.
//!
//! Site `i` holds a `(left, phys, right)` tensor. The state is kept in mixed
//! canonical form around `center`, so each SVD truncation is locally optimal
//! and its discarded weight is a true squared-norm error.
//!
//! Besides unitary gates, sites support the non-unitary "branching flip"
//! `w0 * I + w1 * X_S` and projection used by the tensor-network decoder.

use crate::gates::{two_qubit, Gate1, Gate2};
use crate::svd::svd;
use crate::C64;
use nalgebra::DMatrix;
use rand::Rng;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

#[derive(Debug, Clone, Copy)]
pub struct MpsOptions {
    /// Hard cap on every bond dimension.
    pub max_bond: usize,
    /// Singular values whose cumulative relative squared weight is below this are dropped.
    pub cutoff: f64,
}

impl Default for MpsOptions {
    fn default() -> Self {
        Self { max_bond: 64, cutoff: 1e-14 }
    }
}

#[derive(Debug, Clone)]
struct Site {
    l: usize,
    p: usize,
    r: usize,
    data: Vec<C64>,
}

impl Site {
    fn zeros(l: usize, p: usize, r: usize) -> Self {
        Self { l, p, r, data: vec![ZERO; l * p * r] }
    }
    fn at(&self, l: usize, p: usize, r: usize) -> C64 {
        self.data[(l * self.p + p) * self.r + r]
    }
    fn at_mut(&mut self, l: usize, p: usize, r: usize) -> &mut C64 {
        &mut self.data[(l * self.p + p) * self.r + r]
    }
    /// `(l*p) x r` matrix view.
    fn left_matrix(&self) -> DMatrix<C64> {
        DMatrix::from_row_slice(self.l * self.p, self.r, &self.data)
    }
    /// `l x (p*r)` matrix view.
    fn right_matrix(&self) -> DMatrix<C64> {
        DMatrix::from_row_slice(self.l, self.p * self.r, &self.data)
    }
    fn from_matrix(l: usize, p: usize, r: usize, m: &DMatrix<C64>) -> Self {
        Self { l, p, r, data: m.transpose().as_slice().to_vec() }
    }
}

#[derive(Debug, Clone)]
pub struct Mps {
    sites: Vec<Site>,
    center: usize,
    opts: MpsOptions,
    discarded: f64,
}

impl Mps {
    /// `|0...0>` on `n` qubits.
    pub fn new(n: usize, opts: MpsOptions) -> Self {
        assert!(n > 0, "an MPS needs at least one site");
        assert!(opts.max_bond > 0, "max_bond must be > 0");
        let mut site = Site::zeros(1, 2, 1);
        site.data[0] = ONE;
        Self { sites: vec![site; n], center: 0, opts, discarded: 0.0 }
    }

    pub fn num_qubits(&self) -> usize {
        self.sites.len()
    }

    /// Sum of the relative squared weights discarded by truncation. Zero means exact.
    pub fn truncation_error(&self) -> f64 {
        self.discarded
    }

    pub fn max_bond_dim(&self) -> usize {
        self.sites.iter().map(|s| s.r).max().unwrap_or(1)
    }

    fn shift_right(&mut self) {
        let i = self.center;
        let s = &self.sites[i];
        let (l, p) = (s.l, s.p);
        let qr = s.left_matrix().qr();
        let (q, r) = (qr.q(), qr.r());
        self.sites[i] = Site::from_matrix(l, p, q.ncols(), &q);
        let next = &self.sites[i + 1];
        let (np, nr) = (next.p, next.r);
        let m = &r * next.right_matrix();
        self.sites[i + 1] = Site::from_matrix(r.nrows(), np, nr, &m);
        self.center += 1;
    }

    fn shift_left(&mut self) {
        let i = self.center;
        let s = &self.sites[i];
        let (p, r) = (s.p, s.r);
        let qr = s.right_matrix().adjoint().qr();
        let (q, rm) = (qr.q().adjoint(), qr.r().adjoint());
        self.sites[i] = Site::from_matrix(q.nrows(), p, r, &q);
        let prev = &self.sites[i - 1];
        let (pl, pp) = (prev.l, prev.p);
        let m = prev.left_matrix() * &rm;
        self.sites[i - 1] = Site::from_matrix(pl, pp, rm.ncols(), &m);
        self.center -= 1;
    }

    fn move_center(&mut self, to: usize) {
        while self.center < to {
            self.shift_right();
        }
        while self.center > to {
            self.shift_left();
        }
    }

    /// Splits `m` by SVD into `u` and `s * v`, truncating to the configured bond.
    fn split(&mut self, m: DMatrix<C64>) -> (DMatrix<C64>, DMatrix<C64>) {
        let (u, sv, vh) = svd(&m);
        let total: f64 = sv.iter().map(|x| x * x).sum();
        let mut keep = sv.len().min(self.opts.max_bond);
        let mut dropped: f64 = sv[keep..].iter().map(|x| x * x).sum();
        while keep > 1 {
            let w = sv[keep - 1].powi(2);
            if dropped + w > self.opts.cutoff * total {
                break;
            }
            dropped += w;
            keep -= 1;
        }
        if total > 0.0 {
            self.discarded += dropped / total;
        }
        let left = u.columns(0, keep).into_owned();
        let right = DMatrix::from_fn(keep, vh.ncols(), |r, c| vh[(r, c)] * sv[r]);
        (left, right)
    }

    pub fn apply_1q(&mut self, q: usize, g: &Gate1) {
        let s = &self.sites[q];
        assert_eq!(s.p, 2, "gate applied to a projected site");
        let mut out = Site::zeros(s.l, 2, s.r);
        for l in 0..s.l {
            for r in 0..s.r {
                for a in 0..2 {
                    *out.at_mut(l, a, r) = g[a][0] * s.at(l, 0, r) + g[a][1] * s.at(l, 1, r);
                }
            }
        }
        self.sites[q] = out;
    }

    /// Applies `g` to neighbours `q, q+1`; `flipped` means the gate's first qubit is `q+1`.
    fn apply_adjacent(&mut self, q: usize, g: &Gate2, flipped: bool) {
        self.move_center(q);
        let (a, b) = (&self.sites[q], &self.sites[q + 1]);
        let (l, r) = (a.l, b.r);
        let theta = a.left_matrix() * b.right_matrix(); // (l*2) x (2*r)
        let idx = |x: usize, y: usize| if flipped { 2 * y + x } else { 2 * x + y };
        let mut out = DMatrix::from_element(2 * l, 2 * r, ZERO);
        for li in 0..l {
            for ri in 0..r {
                for x in 0..2 {
                    for y in 0..2 {
                        let mut acc = ZERO;
                        for u in 0..2 {
                            for v in 0..2 {
                                let c = g[idx(x, y)][idx(u, v)];
                                if c != ZERO {
                                    acc += c * theta[(2 * li + u, v * r + ri)];
                                }
                            }
                        }
                        out[(2 * li + x, y * r + ri)] = acc;
                    }
                }
            }
        }
        let (left, right) = self.split(out);
        let k = left.ncols();
        self.sites[q] = Site::from_matrix(l, 2, k, &left);
        self.sites[q + 1] = Site::from_matrix(k, 2, r, &right);
        self.center = q + 1;
    }

    /// Two-qubit gate on any pair; distant qubits are routed with swaps.
    pub fn apply_2q(&mut self, a: usize, b: usize, g: &Gate2) {
        assert_ne!(a, b, "two-qubit gate needs distinct qubits");
        assert!(a < self.sites.len() && b < self.sites.len(), "qubit index out of range");
        let (lo, hi) = (a.min(b), a.max(b));
        let swap = two_qubit("swap").expect("swap is defined");
        for q in (lo + 1..hi).rev() {
            self.apply_adjacent(q, &swap, false);
        }
        self.apply_adjacent(lo, g, a > b);
        for q in lo + 1..hi {
            self.apply_adjacent(q, &swap, false);
        }
    }

    /// Applies `w0 * I + w1 * prod_{i in flips} X_i`.
    pub fn apply_branching_flip(&mut self, flips: &[usize], w0: f64, w1: f64) {
        let (Some(&lo), Some(&hi)) = (flips.iter().min(), flips.iter().max()) else {
            let w = C64::new(w0 + w1, 0.0);
            let c = self.center;
            self.sites[c].data.iter_mut().for_each(|x| *x *= w);
            return;
        };
        self.move_center(lo);
        for i in lo..=hi {
            let s = &self.sites[i];
            let flip = flips.contains(&i);
            assert!(!flip || s.p == 2, "flip applied to a projected site");
            let (bl, br) = (if i == lo { 1 } else { 2 }, if i == hi { 1 } else { 2 });
            let mut out = Site::zeros(s.l * bl, s.p, s.r * br);
            for branch in 0..2 {
                let w = match (i == lo, branch) {
                    (true, 0) => w0,
                    (true, _) => w1,
                    _ => 1.0,
                };
                let lo_off = if bl == 2 { branch * s.l } else { 0 };
                let ro_off = if br == 2 { branch * s.r } else { 0 };
                for l in 0..s.l {
                    for p in 0..s.p {
                        let src = if flip && branch == 1 { 1 - p } else { p };
                        for r in 0..s.r {
                            *out.at_mut(lo_off + l, p, ro_off + r) += s.at(l, src, r) * w;
                        }
                    }
                }
            }
            self.sites[i] = out;
        }
        // Sites lo..=hi are no longer canonical; hi+1.. still are. Sweep right
        // with QR to restore a center at hi, then truncate sweeping left.
        self.center = lo;
        self.move_center(hi);
        for i in (lo + 1..=hi).rev() {
            let s = &self.sites[i];
            let (p, r) = (s.p, s.r);
            let m = s.right_matrix().adjoint();
            let (u, sv) = self.split(m);
            let k = u.ncols();
            self.sites[i] = Site::from_matrix(k, p, r, &u.adjoint());
            let prev = &self.sites[i - 1];
            let (pl, pp) = (prev.l, prev.p);
            let m = prev.left_matrix() * sv.adjoint();
            self.sites[i - 1] = Site::from_matrix(pl, pp, k, &m);
            self.center = i - 1;
        }
    }

    /// Projects site `q` onto `bit` without normalizing; the site keeps a trivial physical index.
    pub fn project_out(&mut self, q: usize, bit: bool) {
        self.move_center(q);
        let s = &self.sites[q];
        assert_eq!(s.p, 2, "site {q} was already projected");
        let mut out = Site::zeros(s.l, 1, s.r);
        for l in 0..s.l {
            for r in 0..s.r {
                *out.at_mut(l, 0, r) = s.at(l, usize::from(bit), r);
            }
        }
        self.sites[q] = out;
    }

    /// Rescales to unit norm and returns the previous norm.
    pub fn normalize(&mut self) -> f64 {
        let c = &mut self.sites[self.center];
        let norm = c.data.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        if norm > 0.0 {
            c.data.iter_mut().for_each(|x| *x /= norm);
        }
        norm
    }

    pub fn prob_one(&mut self, q: usize) -> f64 {
        self.move_center(q);
        let s = &self.sites[q];
        let mut p = [0.0; 2];
        for l in 0..s.l {
            for (b, slot) in p.iter_mut().enumerate() {
                *slot += (0..s.r).map(|r| s.at(l, b, r).norm_sqr()).sum::<f64>();
            }
        }
        p[1] / (p[0] + p[1])
    }

    pub fn measure(&mut self, q: usize, rng: &mut impl Rng) -> u8 {
        let bit = rng.gen::<f64>() < self.prob_one(q);
        let s = &mut self.sites[q];
        for l in 0..s.l {
            for r in 0..s.r {
                *s.at_mut(l, usize::from(!bit), r) = ZERO;
            }
        }
        self.normalize();
        u8::from(bit)
    }

    /// Bloch vector `(x, y, z)` of one qubit's reduced state.
    pub fn bloch(&mut self, q: usize) -> [f64; 3] {
        self.move_center(q);
        let s = &self.sites[q];
        let (mut off, mut z, mut norm) = (ZERO, 0.0, 0.0);
        for l in 0..s.l {
            for r in 0..s.r {
                let (a, b) = (s.at(l, 0, r), s.at(l, 1, r));
                off += a.conj() * b;
                z += a.norm_sqr() - b.norm_sqr();
                norm += a.norm_sqr() + b.norm_sqr();
            }
        }
        [2.0 * off.re / norm, 2.0 * off.im / norm, z / norm]
    }

    /// Amplitude of one basis state (`bits[i]` is ignored for projected sites).
    pub fn amplitude(&self, bits: &[bool]) -> C64 {
        assert_eq!(bits.len(), self.sites.len(), "one bit per site");
        let mut v = vec![ONE];
        for (s, &b) in self.sites.iter().zip(bits) {
            let p = if s.p == 1 { 0 } else { usize::from(b) };
            v = (0..s.r).map(|r| (0..s.l).map(|l| v[l] * s.at(l, p, r)).sum()).collect();
        }
        v[0]
    }

    /// Von Neumann entropy (bits) across the cut between `q` and `q + 1`.
    pub fn entanglement_entropy(&mut self, q: usize) -> f64 {
        assert!(q + 1 < self.sites.len(), "cut index out of range");
        self.move_center(q);
        let (_, sv, _) = svd(&self.sites[q].left_matrix());
        let total: f64 = sv.iter().map(|x| x * x).sum();
        sv.iter().map(|x| x * x / total).filter(|&p| p > 1e-15).map(|p| -p * p.log2()).sum()
    }
}
