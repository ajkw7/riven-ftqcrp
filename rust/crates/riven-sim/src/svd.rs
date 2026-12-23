//! One-sided Jacobi SVD.
//!
//! nalgebra's complex SVD loses accuracy on rank-deficient matrices
//! (reconstruction errors around 1e-2), which are routine for the MPS of a
//! stabilizer-like state, so truncation uses this instead.

use crate::C64;
use nalgebra::DMatrix;

/// Returns `(u, s, vh)` with `m = u * diag(s) * vh`, singular values
/// descending, keeping only the numerically nonzero ones (at least one).
pub fn svd(m: &DMatrix<C64>) -> (DMatrix<C64>, Vec<f64>, DMatrix<C64>) {
    if m.ncols() > m.nrows() {
        let (u, s, vh) = svd(&m.adjoint());
        return (vh.adjoint(), s, u.adjoint());
    }
    let n = m.ncols();
    let mut a = m.clone();
    let mut v = DMatrix::<C64>::identity(n, n);
    let scale: f64 = a.iter().map(|x| x.norm_sqr()).sum();
    for _ in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let app: f64 = a.column(p).iter().map(|x| x.norm_sqr()).sum();
                let aqq: f64 = a.column(q).iter().map(|x| x.norm_sqr()).sum();
                let apq = a.column(p).dotc(&a.column(q));
                let off = apq.norm();
                if off <= 1e-15 * (app * aqq).sqrt() || off <= 1e-32 * scale {
                    continue;
                }
                rotated = true;
                let phase = apq / off;
                let zeta = (aqq - app) / (2.0 * off);
                let t = if zeta >= 0.0 { 1.0 } else { -1.0 } / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for mat in [&mut a, &mut v] {
                    for r in 0..mat.nrows() {
                        let (x, y) = (mat[(r, p)], mat[(r, q)] * phase.conj());
                        mat[(r, p)] = x * c - y * s;
                        mat[(r, q)] = x * s + y * c;
                    }
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let norms: Vec<f64> = (0..n).map(|j| a.column(j).norm()).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| norms[y].total_cmp(&norms[x]));
    let floor = norms[order[0]] * 1e-14;
    let rank = order.iter().filter(|&&j| norms[j] > floor).count().max(1);
    order.truncate(rank);
    let s: Vec<f64> = order.iter().map(|&j| norms[j]).collect();
    let u = DMatrix::from_fn(m.nrows(), rank, |r, k| {
        if s[k] > 0.0 {
            a[(r, order[k])] / s[k]
        } else {
            C64::new(f64::from(u8::from(r == k)), 0.0)
        }
    });
    let vh = DMatrix::from_fn(rank, n, |k, c| v[(c, order[k])].conj());
    (u, s, vh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    #[test]
    fn reconstructs_full_and_rank_deficient_matrices() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..1500 {
            let (r, c) = (rng.gen_range(1..9), rng.gen_range(1..9));
            let k = rng.gen_range(1..=r.min(c));
            let mut g = |a, b| {
                DMatrix::from_fn(a, b, |_, _| {
                    if rng.gen_bool(0.4) {
                        C64::new(0.0, 0.0)
                    } else {
                        C64::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0))
                    }
                })
            };
            let m = g(r, k) * g(k, c);
            let (u, s, vh) = svd(&m);
            assert!(s.len() <= k);
            let d = DMatrix::from_fn(s.len(), s.len(), |i, j| C64::new(if i == j { s[i] } else { 0.0 }, 0.0));
            assert!((&u * d * &vh - &m).norm() < 1e-12);
            if s[0] > 0.0 {
                assert!((u.adjoint() * &u - DMatrix::identity(s.len(), s.len())).norm() < 1e-10);
            }
        }
    }
}
