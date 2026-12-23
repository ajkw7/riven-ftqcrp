//! General CSS codes: toric, XZZX, triangular color, hypergraph-product and
//! bivariate-bicycle qLDPC codes, with logical operators found by GF(2)
//! linear algebra and code-capacity trials under biased Pauli noise.
//!
//! The XZZX code is the rotated surface code with a Hadamard on every other
//! data qubit; `hadamard_frame` records those qubits, for which a physical X
//! error acts as Z on the underlying CSS code and vice versa.

use rand::Rng;
use riven_circuit::Circuit;
use riven_decoders::gf2::BitMatrix;
use riven_decoders::{Decoder, DecodingProblem, ParityCheckMatrix};
use riven_syndrome::fault_prop::{analyze_syndrome_round, FaultAnalysisReport, Pauli};

use crate::surface::{CheckKind, SurfaceCodeLattice};

#[derive(Debug, Clone)]
pub struct CssCode {
    pub name: String,
    pub num_qubits: usize,
    pub x_checks: Vec<Vec<usize>>,
    pub z_checks: Vec<Vec<usize>>,
    /// Paired so that `logical_x[i]` overlaps `logical_z[j]` oddly iff `i == j`.
    pub logical_x: Vec<Vec<usize>>,
    pub logical_z: Vec<Vec<usize>>,
    pub hadamard_frame: Vec<bool>,
    /// Order in which circuit-level syndrome extraction visits the qubits of each
    /// X check and each Z check. A fault on the ancilla halfway spreads to the
    /// qubits still to come, so the order decides how harmful such hooks are.
    /// Defaults to the order listed in the check.
    pub cnot_order: [Vec<Vec<usize>>; 2],
}

fn overlap(a: &[usize], b: &[usize]) -> bool {
    a.iter().filter(|q| b.contains(q)).count() % 2 == 1
}

fn xor(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out: Vec<usize> = a.iter().filter(|q| !b.contains(q)).copied().collect();
    out.extend(b.iter().filter(|q| !a.contains(q)));
    out.sort_unstable();
    out
}

/// Vectors of `ker(checks)` that are independent modulo `rowspace(stabilizers)`.
fn quotient(n: usize, checks: &[Vec<usize>], stabilizers: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut span = BitMatrix::from_supports(n, stabilizers);
    let mut rank = span.rank();
    let mut kernel = BitMatrix::from_supports(n, checks).kernel();
    kernel.sort_by_key(Vec::len);
    let mut out = Vec::new();
    for v in kernel {
        let mut trial = span.clone();
        trial.push_support(&v);
        let r = trial.rank();
        if r > rank {
            rank = r;
            span = trial;
            out.push(v);
        }
    }
    out
}

impl CssCode {
    /// Builds a code from its checks, verifying commutation and deriving logicals.
    pub fn new(name: &str, num_qubits: usize, x_checks: Vec<Vec<usize>>, z_checks: Vec<Vec<usize>>) -> Result<Self, String> {
        for (i, x) in x_checks.iter().enumerate() {
            if let Some(j) = z_checks.iter().position(|z| overlap(x, z)) {
                return Err(format!("{name}: X check {i} anticommutes with Z check {j}"));
            }
        }
        let mut logical_x = quotient(num_qubits, &z_checks, &x_checks);
        let mut logical_z = quotient(num_qubits, &x_checks, &z_checks);
        // Symplectic Gram-Schmidt so the two bases are dual.
        for i in 0..logical_x.len() {
            let j = (i..logical_z.len())
                .find(|&j| overlap(&logical_x[i], &logical_z[j]))
                .ok_or_else(|| format!("{name}: logical operators do not pair up"))?;
            logical_z.swap(i, j);
            for j in 0..logical_x.len() {
                if j != i && overlap(&logical_x[j], &logical_z[i]) {
                    logical_x[j] = xor(&logical_x[j], &logical_x[i]);
                }
                if j != i && overlap(&logical_x[i], &logical_z[j]) {
                    logical_z[j] = xor(&logical_z[j], &logical_z[i]);
                }
            }
        }
        Ok(Self {
            name: name.to_string(),
            num_qubits,
            cnot_order: [x_checks.clone(), z_checks.clone()],
            x_checks,
            z_checks,
            logical_x,
            logical_z,
            hadamard_frame: vec![false; num_qubits],
        })
    }

    pub fn num_logical(&self) -> usize {
        self.logical_x.len()
    }

    pub fn rotated_surface(d: usize) -> Self {
        let lat = SurfaceCodeLattice::new(d);
        let pick = |kind| lat.checks.iter().filter(|c| c.kind == kind).map(|c| c.data_qubits.clone()).collect();
        let mut code = Self::new(&format!("surface_d{d}"), lat.num_data, pick(CheckKind::X), pick(CheckKind::Z)).expect("surface code is valid");
        // The last two qubits of a check must not lie along the logical operator
        // of the same type: X runs along a row, so X checks go column by column.
        code.cnot_order[0].iter_mut().for_each(|order| order.sort_by_key(|q| (q % d, q / d)));
        code
    }

    /// XZZX rotated surface code (Bonilla Ataides et al. 2021).
    pub fn xzzx(d: usize) -> Self {
        let mut code = Self::rotated_surface(d);
        code.name = format!("xzzx_d{d}");
        code.hadamard_frame = (0..d * d).map(|q| (q / d + q % d) % 2 == 1).collect();
        code
    }

    /// Kitaev's toric code on an `l x l` torus: `[[2 l^2, 2, l]]`.
    pub fn toric(l: usize) -> Self {
        assert!(l >= 2, "toric code needs l >= 2");
        let h = |r: usize, c: usize| (r % l) * l + c % l;
        let v = |r: usize, c: usize| l * l + (r % l) * l + c % l;
        let cells = || (0..l).flat_map(move |r| (0..l).map(move |c| (r, c)));
        let x = cells().map(|(r, c)| vec![h(r, c), h(r, c + l - 1), v(r, c), v(r + l - 1, c)]).collect();
        let z = cells().map(|(r, c)| vec![h(r, c), h(r + 1, c), v(r, c), v(r, c + 1)]).collect();
        Self::new(&format!("toric_l{l}"), 2 * l * l, x, z).expect("toric code is valid")
    }

    /// Triangular 6.6.6 color code of odd distance `d`: `[[(3d^2+1)/4, 1, d]]`.
    pub fn color_666(d: usize) -> Self {
        assert!(d >= 3 && d % 2 == 1, "6.6.6 color code needs odd d >= 3");
        // Triangular lattice of side 3(d-1)/2; every third site is a face centre.
        let side = 3 * (d as i32 - 1) / 2;
        let sites = (0..=side).flat_map(|r| (0..=r).map(move |c| (r, c)));
        let (faces, data): (Vec<_>, Vec<_>) = sites.partition(|&(r, c)| (r + c) % 3 == 1);
        let checks: Vec<Vec<usize>> = faces
            .iter()
            .map(|&(r, c)| {
                [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1)]
                    .iter()
                    .filter_map(|&(dr, dc)| data.iter().position(|&s| s == (r + dr, c + dc)))
                    .collect()
            })
            .collect();
        Self::new(&format!("color_d{d}"), data.len(), checks.clone(), checks).expect("color code is valid")
    }

    /// Tillich-Zemor hypergraph product of two classical codes given by check supports.
    pub fn hypergraph_product(h1: &ParityCheckMatrix, h2: &ParityCheckMatrix) -> Self {
        let (n1, m1, n2, m2) = (h1.num_bits, h1.checks.len(), h2.num_bits, h2.checks.len());
        let left = |i: usize, j: usize| i * n2 + j; // bit x bit
        let right = |a: usize, b: usize| n1 * n2 + a * m2 + b; // check x check
        let mut x = Vec::new();
        for a in 0..m1 {
            for j in 0..n2 {
                let mut s: Vec<usize> = h1.checks[a].iter().map(|&i| left(i, j)).collect();
                s.extend((0..m2).filter(|&b| h2.checks[b].contains(&j)).map(|b| right(a, b)));
                x.push(s);
            }
        }
        let mut z = Vec::new();
        for i in 0..n1 {
            for b in 0..m2 {
                let mut s: Vec<usize> = h2.checks[b].iter().map(|&j| left(i, j)).collect();
                s.extend((0..m1).filter(|&a| h1.checks[a].contains(&i)).map(|a| right(a, b)));
                z.push(s);
            }
        }
        let n = n1 * n2 + m1 * m2;
        Self::new(&format!("hgp_n{n}"), n, x, z).expect("hypergraph products always commute")
    }

    /// Hypergraph product of the `[7,4,3]` Hamming code with itself: `[[58, 16, 3]]`.
    pub fn hamming_product() -> Self {
        let h = ParityCheckMatrix::new(7, vec![vec![0, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]]);
        let mut code = Self::hypergraph_product(&h, &h);
        code.name = "hgp_hamming".into();
        code
    }

    /// Bivariate-bicycle code (Bravyi et al. 2024) on an `l x m` torus.
    /// `a` and `b` list monomials `x^i y^j`.
    pub fn bivariate_bicycle(l: usize, m: usize, a: &[(usize, usize)], b: &[(usize, usize)]) -> Self {
        let n = 2 * l * m;
        let shift = |s: usize, (i, j): (usize, usize), fwd: bool| {
            let (r, c) = (s / m, s % m);
            let (i, j) = if fwd { (i % l, j % m) } else { (l - i % l, m - j % m) };
            ((r + i) % l) * m + (c + j) % m
        };
        let build = |first: &[(usize, usize)], second: &[(usize, usize)], fwd: bool| -> Vec<Vec<usize>> {
            (0..l * m)
                .map(|s| {
                    let mut row: Vec<usize> = first.iter().map(|&t| shift(s, t, fwd)).collect();
                    row.extend(second.iter().map(|&t| l * m + shift(s, t, fwd)));
                    row
                })
                .collect()
        };
        Self::new(&format!("bb_n{n}"), n, build(a, b, true), build(b, a, false)).expect("bivariate-bicycle checks commute")
    }

    /// The `[[72, 12, 6]]` bivariate-bicycle code.
    pub fn bb_72() -> Self {
        Self::bivariate_bicycle(6, 6, &[(3, 0), (0, 1), (0, 2)], &[(0, 3), (1, 0), (2, 0)])
    }

    /// Decoding problem for X errors (`CheckKind::Z`) or Z errors (`CheckKind::X`).
    pub fn problem(&self, detected_by: CheckKind) -> DecodingProblem {
        let (checks, tests, ops) = match detected_by {
            CheckKind::Z => (&self.z_checks, &self.logical_z, &self.logical_x),
            CheckKind::X => (&self.x_checks, &self.logical_x, &self.logical_z),
        };
        DecodingProblem {
            checks: ParityCheckMatrix::new(self.num_qubits, checks.clone()),
            logical_tests: tests.clone(),
            logical_ops: ops.clone(),
        }
    }

    /// One round of bare-ancilla syndrome extraction: ancilla `num_qubits + i`
    /// measures check `i`, X checks first, data qubits in the order listed.
    pub fn syndrome_circuit(&self) -> Circuit {
        let mut c = Circuit::new(self.num_qubits + self.x_checks.len() + self.z_checks.len());
        let x = self.x_checks.iter().map(|s| (true, s));
        for (i, (is_x, support)) in x.chain(self.z_checks.iter().map(|s| (false, s))).enumerate() {
            let a = self.num_qubits + i;
            c.reset(a);
            if is_x {
                c.h(a);
            }
            for &q in support {
                if is_x { c.cnot(a, q) } else { c.cnot(q, a) };
            }
            if is_x {
                c.h(a);
            }
            c.measure(a);
        }
        c
    }

    /// Every single fault in [`Self::syndrome_circuit`] and what it does to the data.
    pub fn fault_report(&self) -> FaultAnalysisReport {
        let pauli = |p: Pauli, sets: &[Vec<usize>]| -> Vec<Vec<(usize, Pauli)>> { sets.iter().map(|s| s.iter().map(|&q| (q, p)).collect()).collect() };
        let stabilizers = [pauli(Pauli::X, &self.x_checks), pauli(Pauli::Z, &self.z_checks)].concat();
        let logicals = [pauli(Pauli::X, &self.logical_x), pauli(Pauli::Z, &self.logical_z)].concat();
        let circuit = self.syndrome_circuit();
        let data: Vec<usize> = (0..self.num_qubits).collect();
        let ancillas: Vec<usize> = (self.num_qubits..circuit.num_qubits).collect();
        analyze_syndrome_round(&circuit, &data, &ancillas, &stabilizers, &logicals)
    }

    /// Per-qubit X- and Z-error rates in the CSS frame.
    pub fn frame_rates(&self, noise: &PauliNoise) -> (Vec<f64>, Vec<f64>) {
        let (px, pz) = (noise.x + noise.y, noise.z + noise.y);
        self.hadamard_frame.iter().map(|&h| if h { (pz, px) } else { (px, pz) }).unzip()
    }

    /// Smallest weight of a nontrivial logical operator, searching up to `max_weight`.
    pub fn distance_up_to(&self, max_weight: usize) -> Option<usize> {
        let one = |kind| {
            let pr = self.problem(kind);
            let columns: Vec<(u128, u128)> = (0..self.num_qubits)
                .map(|q| {
                    let col = |rows: &[Vec<usize>]| rows.iter().enumerate().filter(|(_, r)| r.contains(&q)).fold(0u128, |a, (i, _)| a | 1 << i);
                    (col(&pr.checks.checks), col(&pr.logical_tests))
                })
                .collect();
            assert!(pr.checks.checks.len() <= 128, "distance search supports up to 128 checks per type");
            (1..=max_weight).find(|&w| has_logical(&columns, 0, w, (0, 0)))
        };
        [one(CheckKind::X), one(CheckKind::Z)].into_iter().flatten().min()
    }
}

fn has_logical(cols: &[(u128, u128)], from: usize, left: usize, acc: (u128, u128)) -> bool {
    if left == 0 {
        return acc.0 == 0 && acc.1 != 0;
    }
    (from..=cols.len().saturating_sub(left)).any(|q| has_logical(cols, q + 1, left - 1, (acc.0 ^ cols[q].0, acc.1 ^ cols[q].1)))
}

/// Independent single-qubit Pauli channel.
#[derive(Debug, Clone, Copy)]
pub struct PauliNoise {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl PauliNoise {
    /// Total error rate `p` with bias `eta = p_z / (p_x + p_y)`; `eta = 0.5` is depolarizing.
    pub fn biased(p: f64, eta: f64) -> Self {
        assert!((0.0..=1.0).contains(&p), "p must be in [0, 1]");
        assert!(eta >= 0.0, "bias must be >= 0");
        let z = if eta.is_infinite() { p } else { p * eta / (1.0 + eta) };
        Self { x: (p - z) / 2.0, y: (p - z) / 2.0, z }
    }
}

/// One code-capacity trial; true if any logical qubit is flipped after correction.
/// `x_decoder` corrects X errors (from Z checks) and `z_decoder` Z errors.
pub fn code_capacity_trial(
    code: &CssCode,
    noise: &PauliNoise,
    x_decoder: &dyn Decoder,
    z_decoder: &dyn Decoder,
    rng: &mut impl Rng,
) -> bool {
    let mut x = vec![false; code.num_qubits];
    let mut z = vec![false; code.num_qubits];
    for q in 0..code.num_qubits {
        let u: f64 = rng.gen();
        let (ex, ez) = if u < noise.x {
            (true, false)
        } else if u < noise.x + noise.y {
            (true, true)
        } else {
            (false, u < noise.x + noise.y + noise.z)
        };
        (x[q], z[q]) = if code.hadamard_frame[q] { (ez, ex) } else { (ex, ez) };
    }
    let failed = |mut e: Vec<bool>, kind, dec: &dyn Decoder| {
        let pr = code.problem(kind);
        let s = pr.syndrome(&e);
        let defects: Vec<usize> = (0..s.len()).filter(|&i| s[i]).collect();
        for q in dec.decode(&defects) {
            e[q] ^= true;
        }
        debug_assert!(pr.syndrome(&e).iter().all(|&b| !b), "decoder left a syndrome");
        pr.logical_class(&e).iter().any(|&b| b)
    };
    failed(x, CheckKind::Z, x_decoder) | failed(z, CheckKind::X, z_decoder)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use riven_decoders::{BpOsdDecoder, NeuralDecoder, TensorNetworkDecoder, TrainOptions};

    #[test]
    fn code_parameters_match_the_literature() {
        for (code, n, k, d) in [
            (CssCode::rotated_surface(3), 9, 1, 3),
            (CssCode::toric(3), 18, 2, 3),
            (CssCode::toric(4), 32, 2, 4),
            (CssCode::color_666(3), 7, 1, 3),
            (CssCode::color_666(5), 19, 1, 5),
            (CssCode::hamming_product(), 58, 16, 3),
        ] {
            assert_eq!((code.num_qubits, code.num_logical()), (n, k), "{}", code.name);
            assert_eq!(code.distance_up_to(d), Some(d), "{}", code.name);
        }
        let bb = CssCode::bb_72();
        assert_eq!((bb.num_qubits, bb.num_logical()), (72, 12));
        assert_eq!(bb.distance_up_to(4), None);
    }

    #[test]
    fn logical_operators_are_dual_and_undetectable() {
        for code in [CssCode::toric(3), CssCode::color_666(5), CssCode::hamming_product(), CssCode::bb_72()] {
            for (i, x) in code.logical_x.iter().enumerate() {
                assert!(code.z_checks.iter().all(|c| !overlap(c, x)));
                assert!(code.x_checks.iter().all(|c| !overlap(c, &code.logical_z[i])));
                for (j, z) in code.logical_z.iter().enumerate() {
                    assert_eq!(overlap(x, z), i == j, "{}", code.name);
                }
            }
        }
    }

    #[test]
    fn invalid_checks_are_rejected() {
        assert!(CssCode::new("bad", 2, vec![vec![0]], vec![vec![0, 1]]).is_err());
    }

    /// Class probabilities by summing over all 2^n errors.
    fn brute_force(pr: &DecodingProblem, rates: &[f64], syndrome: &[bool]) -> Vec<f64> {
        let n = rates.len();
        let mut out = vec![0.0; 1 << pr.logical_tests.len()];
        for mask in 0..1usize << n {
            let e: Vec<bool> = (0..n).map(|q| mask >> q & 1 == 1).collect();
            if pr.syndrome(&e) == syndrome {
                let class = pr.logical_class(&e).iter().enumerate().fold(0, |a, (i, &b)| a | usize::from(b) << i);
                out[class] += (0..n).map(|q| if e[q] { rates[q] } else { 1.0 - rates[q] }).product::<f64>();
            }
        }
        let t: f64 = out.iter().sum();
        out.iter().map(|p| p / t).collect()
    }

    #[test]
    fn tensor_network_equals_brute_force_maximum_likelihood() {
        let mut rng = StdRng::seed_from_u64(5);
        for code in [CssCode::rotated_surface(3), CssCode::color_666(3), CssCode::toric(2), CssCode::rotated_surface(4)] {
            let pr = code.problem(CheckKind::Z);
            let rates: Vec<f64> = (0..code.num_qubits).map(|_| rng.gen_range(0.02..0.3)).collect();
            let tn = TensorNetworkDecoder::new(pr.clone(), rates.clone(), 64);
            for _ in 0..6 {
                let e: Vec<bool> = rates.iter().map(|&p| rng.gen_bool(p)).collect();
                let s = pr.syndrome(&e);
                let (a, b) = (tn.class_probabilities(&s), brute_force(&pr, &rates, &s));
                assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-7), "{}: {a:?} vs {b:?}", code.name);
            }
        }
    }

    fn rate(code: &CssCode, noise: &PauliNoise, dx: &dyn Decoder, dz: &dyn Decoder, trials: usize, seed: u64) -> f64 {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..trials).filter(|_| code_capacity_trial(code, noise, dx, dz, &mut rng)).count() as f64 / trials as f64
    }

    fn tn_pair(code: &CssCode, noise: &PauliNoise) -> (TensorNetworkDecoder, TensorNetworkDecoder) {
        let (px, pz) = code.frame_rates(noise);
        (
            TensorNetworkDecoder::new(code.problem(CheckKind::Z), px, 16),
            TensorNetworkDecoder::new(code.problem(CheckKind::X), pz, 16),
        )
    }

    #[test]
    fn xzzx_beats_css_surface_code_under_strong_dephasing() {
        let noise = PauliNoise::biased(0.15, 100.0);
        let rates: Vec<f64> = [CssCode::rotated_surface(3), CssCode::xzzx(3)]
            .iter()
            .map(|c| {
                let (dx, dz) = tn_pair(c, &noise);
                rate(c, &noise, &dx, &dz, 3000, 1)
            })
            .collect();
        assert!(rates[1] < 0.8 * rates[0], "css={} xzzx={}", rates[0], rates[1]);
    }

    #[test]
    fn bp_osd_suppresses_errors_on_the_bb_code() {
        let code = CssCode::bb_72();
        let mut last = 1.0;
        for p in [0.06, 0.02] {
            let noise = PauliNoise::biased(p, 0.5);
            let q = noise.x + noise.y;
            let dx = BpOsdDecoder::new(code.problem(CheckKind::Z), q, 30);
            let dz = BpOsdDecoder::new(code.problem(CheckKind::X), q, 30);
            let r = rate(&code, &noise, &dx, &dz, 300, 2);
            assert!(r < last / 3.0, "p={p}: {r} vs previous {last}");
            last = r;
        }
        // 12 unencoded qubits at p = 0.02 fail 21.5% of the time.
        assert!(last < 0.05, "{last}");
    }

    #[test]
    fn neural_decoder_approaches_maximum_likelihood() {
        let code = CssCode::rotated_surface(3);
        let noise = PauliNoise { x: 0.08, y: 0.0, z: 0.0 };
        let nn = NeuralDecoder::train(code.problem(CheckKind::Z), TrainOptions { p: 0.08, steps: 1500, ..Default::default() });
        let (tx, tz) = tn_pair(&code, &noise);
        let (r_nn, r_ml) = (rate(&code, &noise, &nn, &tz, 8000, 3), rate(&code, &noise, &tx, &tz, 8000, 3));
        assert!(r_nn < r_ml + 0.006, "neural={r_nn} ml={r_ml}");
        println!("neural={r_nn} ml={r_ml}");
    }

    #[test]
    fn single_faults_never_cause_undetected_logical_errors() {
        for code in [CssCode::rotated_surface(3), CssCode::toric(3), CssCode::color_666(3), CssCode::color_666(5)] {
            let r = code.fault_report();
            assert!(r.undetected_logical_faults.is_empty(), "{}", code.name);
            // One ancilla fault spreads to at most half of a check, up to that check.
            let widest = code.x_checks.iter().map(Vec::len).max().unwrap() / 2;
            let ancilla_only = r.hook_errors.iter().filter(|f| f.location.fault.len() == 1);
            assert_eq!(ancilla_only.map(|f| f.data_weight).max(), Some(widest), "{}", code.name);
        }
        // A distance-2 code has none to spare: a hook there can be a logical operator.
        assert!(!CssCode::rotated_surface(2).fault_report().undetected_logical_faults.is_empty());
    }
}
