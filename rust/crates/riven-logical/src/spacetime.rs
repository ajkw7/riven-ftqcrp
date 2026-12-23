//! Logical operations under noise, with repeated noisy measurement rounds.
//!
//! The noise is phenomenological: before each round every data qubit errs with
//! some probability, and every check outcome is misread with some probability.
//! Each such fault triggers at most two detectors (changes between consecutive
//! rounds), so decoding is minimum-weight matching.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use riven_decoders::blossom::min_cost_perfect_matching;

use crate::patch::{Basis, PatchCheck, Region};

#[derive(Debug, Clone, PartialEq)]
pub struct Fault {
    /// At most two detector indices.
    pub detectors: Vec<usize>,
    pub flips_logical: bool,
    pub p: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FaultModel {
    pub num_detectors: usize,
    pub faults: Vec<Fault>,
}

/// Probability that exactly one of two independent events happens.
pub(crate) fn either(a: f64, b: f64) -> f64 {
    a + b - 2.0 * a * b
}

impl FaultModel {
    /// One shot: the triggered detectors, and whether the logical outcome flipped.
    pub fn sample(&self, rng: &mut impl Rng) -> (Vec<usize>, bool) {
        let mut hit = vec![false; self.num_detectors];
        let mut flipped = false;
        for f in &self.faults {
            if rng.gen::<f64>() < f.p {
                flipped ^= f.flips_logical;
                for &d in &f.detectors {
                    hit[d] ^= true;
                }
            }
        }
        ((0..self.num_detectors).filter(|&d| hit[d]).collect(), flipped)
    }
}

#[derive(PartialEq)]
struct Visit(f64, usize);
impl Eq for Visit {}
impl Ord for Visit {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}
impl PartialOrd for Visit {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// Minimum-weight matching decoder with weights `ln((1 - p) / p)`.
///
/// Defects that would rather go to the boundary than to each other never share
/// a match, so the problem splits into independent groups. Small groups are
/// matched by dynamic programming, larger ones by the blossom algorithm.
pub struct Matcher {
    /// `dist[a][b]`, with the boundary as the last node.
    dist: Vec<Vec<(f64, bool)>>,
}

const SMALL_GROUP: usize = 10;

impl Matcher {
    pub fn new(model: &FaultModel) -> Self {
        let boundary = model.num_detectors;
        // Faults with identical detectors act as one edge; the likelier logical effect wins.
        let mut edges: BTreeMap<(usize, usize), [f64; 2]> = BTreeMap::new();
        for f in &model.faults {
            let key = match f.detectors[..] {
                [] => continue,
                [a] => (a, boundary),
                [a, b] => (a.min(b), a.max(b)),
                _ => panic!("matching needs faults with at most two detectors"),
            };
            let slot = &mut edges.entry(key).or_default()[usize::from(f.flips_logical)];
            *slot = either(*slot, f.p);
        }
        let mut adj: Vec<Vec<(usize, f64, bool)>> = vec![Vec::new(); boundary + 1];
        for ((a, b), [keep, flip]) in edges {
            let p = either(keep, flip).clamp(1e-12, 0.499_999);
            let w = ((1.0 - p) / p).ln();
            adj[a].push((b, w, flip > keep));
            adj[b].push((a, w, flip > keep));
        }
        let dist = (0..=boundary)
            .map(|source| {
                let mut best = vec![(f64::INFINITY, false); boundary + 1];
                best[source] = (0.0, false);
                let mut heap = BinaryHeap::from([Visit(0.0, source)]);
                while let Some(Visit(d, u)) = heap.pop() {
                    if d > best[u].0 {
                        continue;
                    }
                    for &(v, w, flip) in &adj[u] {
                        if d + w < best[v].0 {
                            best[v] = (d + w, best[u].1 ^ flip);
                            heap.push(Visit(d + w, v));
                        }
                    }
                }
                best
            })
            .collect();
        Self { dist }
    }

    /// Predicts whether the logical outcome was flipped.
    pub fn decode(&self, defects: &[usize]) -> bool {
        let boundary = self.dist.len() - 1;
        let worth_pairing = |a: usize, b: usize| self.dist[a][b].0 < self.dist[a][boundary].0 + self.dist[b][boundary].0;
        let mut left = defects.to_vec();
        let mut flip = false;
        while let Some(first) = left.pop() {
            let mut group = vec![first];
            let mut i = 0;
            while i < group.len() {
                let (near, far): (Vec<_>, Vec<_>) = left.iter().partition(|&&d| worth_pairing(group[i], d));
                group.extend::<Vec<usize>>(near);
                left = far;
                i += 1;
            }
            flip ^= if group.len() <= SMALL_GROUP { self.small(&group) } else { self.blossom(&group) };
        }
        flip
    }

    fn small(&self, g: &[usize]) -> bool {
        let boundary = self.dist.len() - 1;
        let mut best = vec![(f64::INFINITY, false); 1 << g.len()];
        best[0] = (0.0, false);
        for set in 1..best.len() {
            let i = set.trailing_zeros() as usize;
            let rest = set & (set - 1);
            let mut top = (f64::INFINITY, false);
            let mut offer = |sub: (f64, bool), step: (f64, bool)| {
                if sub.0 + step.0 < top.0 {
                    top = (sub.0 + step.0, sub.1 ^ step.1);
                }
            };
            offer(best[rest], self.dist[g[i]][boundary]);
            for j in (i + 1..g.len()).filter(|j| rest >> j & 1 == 1) {
                offer(best[rest & !(1 << j)], self.dist[g[i]][g[j]]);
            }
            best[set] = top;
        }
        best[best.len() - 1].1
    }

    /// Blossom matching. Two defects may also both go to the boundary, and an odd
    /// group gets one extra vertex that stands for the boundary.
    fn blossom(&self, g: &[usize]) -> bool {
        let boundary = self.dist.len() - 1;
        let edge = |a: usize, b: usize| {
            let (direct, x, y) = (self.dist[a][b], self.dist[a][boundary], self.dist[b][boundary]);
            if direct.0 <= x.0 + y.0 { direct } else { (x.0 + y.0, x.1 ^ y.1) }
        };
        let mut nodes = g.to_vec();
        if nodes.len() % 2 == 1 {
            nodes.push(boundary);
        }
        let cost: Vec<Vec<f64>> = nodes.iter().map(|&a| nodes.iter().map(|&b| edge(a, b).0).collect()).collect();
        let mate = min_cost_perfect_matching(&cost);
        (0..nodes.len()).filter(|&i| i < mate[i]).fold(false, |f, i| f ^ edge(nodes[i], nodes[mate[i]]).1)
    }
}

/// Share of shots in which any of the models is decoded wrongly.
pub fn failure_rate(models: &[FaultModel], trials: usize, seed: u64) -> f64 {
    let matchers: Vec<Matcher> = models.iter().map(Matcher::new).collect();
    const CHUNK: usize = 500;
    let failures: usize = (0..trials.div_ceil(CHUNK))
        .into_par_iter()
        .map(|c| {
            let mut rng = StdRng::seed_from_u64(seed ^ (c as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            (0..CHUNK.min(trials - c * CHUNK))
                .filter(|_| {
                    models.iter().zip(&matchers).fold(false, |bad, (m, dec)| {
                        let (defects, flipped) = m.sample(&mut rng);
                        bad | (dec.decode(&defects) != flipped)
                    })
                })
                .count()
        })
        .sum();
    failures as f64 / trials.max(1) as f64
}

type Cell = (usize, usize);

/// How one basis of checks behaves during an operation on a patch.
struct Layout<'a> {
    region: Region,
    basis: Basis,
    rounds: usize,
    data_p: &'a dyn Fn(Cell) -> f64,
    check_p: &'a dyn Fn(&[Cell]) -> f64,
    /// Checks whose value is known before the first round.
    known: &'a dyn Fn(&[Cell]) -> bool,
    /// Checks whose value is known after the last round.
    closed: &'a dyn Fn(&[Cell]) -> bool,
    /// Data qubits whose error flips the final logical readout.
    readout: &'a dyn Fn(Cell) -> bool,
    /// Checks whose first outcome enters the logical result.
    in_result: &'a dyn Fn(&[Cell]) -> bool,
}

impl Layout<'_> {
    fn build(&self) -> FaultModel {
        let checks: Vec<Vec<Cell>> = self.region.checks().into_iter().filter(|(b, _): &PatchCheck| *b == self.basis).map(|(_, c)| c).collect();
        let n = checks.len();
        let detector = |c: usize, t: usize| {
            let exists = (t > 0 || (self.known)(&checks[c])) && (t < self.rounds || (self.closed)(&checks[c]));
            exists.then_some(t * n + c)
        };
        let mut faults = Vec::new();
        for t in 0..self.rounds {
            for q in self.region.cells() {
                let touching: Vec<usize> = (0..n).filter(|&c| checks[c].contains(&q)).collect();
                let through_checks = t == 0 && touching.iter().filter(|&&c| (self.in_result)(&checks[c])).count() % 2 == 1;
                faults.push(Fault {
                    detectors: touching.iter().filter_map(|&c| detector(c, t)).collect(),
                    flips_logical: (self.readout)(q) ^ through_checks,
                    p: (self.data_p)(q),
                });
            }
            for (c, cells) in checks.iter().enumerate() {
                faults.push(Fault {
                    detectors: [detector(c, t), detector(c, t + 1)].into_iter().flatten().collect(),
                    flips_logical: t == 0 && (self.in_result)(cells),
                    p: (self.check_p)(cells),
                });
            }
        }
        FaultModel { num_detectors: n * (self.rounds + 1), faults }
    }
}

const BOTH: [Basis; 2] = [Basis::X, Basis::Z];

/// Holding a distance-`d` patch for `rounds` rounds: data error rate `p`, readout error rate `q`.
pub fn memory(d: usize, rounds: usize, p: f64, q: f64) -> [FaultModel; 2] {
    distributed_memory(d, rounds, p, q, 0.0)
}

/// As [`memory`], with the patch split down the middle between two modules.
///
/// Check ancillas sit in the left module, so each check that straddles the seam
/// reaches its right-hand qubits by teleported CNOTs, one Bell pair each. A Bell
/// pair of infidelity `bell` (Werner state) flips the check outcome or leaves an
/// error on the remote data qubit, each with probability `2/3 bell`.
pub fn distributed_memory(d: usize, rounds: usize, p: f64, q: f64, bell: f64) -> [FaultModel; 2] {
    let region = Region::square(0, 0, d);
    let split = d.div_ceil(2);
    let link = 2.0 / 3.0 * bell;
    let remote = move |cells: &[Cell]| if cells.iter().any(|c| c.1 < split) { cells.iter().filter(|c| c.1 >= split).count() } else { 0 };
    let all = region.checks();
    BOTH.map(|basis| {
        // A remote CNOT of an X check leaves X errors on data, which the Z checks see, and vice versa.
        let data_p = |cell: Cell| {
            let hits = all.iter().filter(|(b, c)| *b != basis && cell.1 >= split && remote(c) > 0 && c.contains(&cell)).count();
            (0..hits).fold(p, |acc, _| either(acc, link))
        };
        Layout {
            region,
            basis,
            rounds,
            data_p: &data_p,
            check_p: &|c| (0..remote(c)).fold(q, |acc, _| either(acc, link)),
            known: &|_| true,
            closed: &|_| true,
            readout: &|(r, c)| if basis == Basis::X { c == 0 } else { r == 0 },
            in_result: &|_| false,
        }
        .build()
    })
}

/// Bell pairs consumed per measurement round by [`distributed_memory`].
pub fn bell_pairs_per_round(d: usize) -> usize {
    let split = d.div_ceil(2);
    let straddling = Region::square(0, 0, d).checks().into_iter().filter(|(_, c)| c.iter().any(|q| q.1 < split));
    straddling.map(|(_, c)| c.iter().filter(|q| q.1 >= split).count()).sum()
}

/// `X_a X_b` measured by merging two distance-`d` patches for `rounds` rounds.
/// The first model fails when the reported parity is wrong, the second when `Z_a Z_b` is flipped.
pub fn lattice_surgery(d: usize, rounds: usize, p: f64, q: f64) -> [FaultModel; 2] {
    let region = Region { row: 0, col: 0, rows: d, cols: 2 * d + 1 };
    let on_seam = move |cells: &[Cell]| cells.iter().any(|c| c.1 == d);
    BOTH.map(|basis| {
        let parity = basis == Basis::X;
        Layout {
            region,
            basis,
            rounds,
            data_p: &|_| p,
            check_p: &|_| q,
            known: &|c| !(parity && on_seam(c)),
            closed: &|c| !(parity && on_seam(c)),
            readout: &|(r, _)| !parity && r == 0,
            in_result: &|c| parity && on_seam(c),
        }
        .build()
    })
}

/// Moving a distance-`d` patch sideways by `shift` columns, holding the enlarged patch for `rounds` rounds.
pub fn movement(d: usize, shift: usize, rounds: usize, p: f64, q: f64) -> [FaultModel; 2] {
    let region = Region { row: 0, col: 0, rows: d, cols: d + shift };
    let from = move |c: &[Cell]| c.iter().all(|q| q.1 < d);
    let to = move |c: &[Cell]| c.iter().all(|q| q.1 >= shift);
    BOTH.map(|basis| {
        let x = basis == Basis::X;
        Layout {
            region,
            basis,
            rounds,
            data_p: &|_| p,
            check_p: &|_| q,
            known: &|c| !x || from(c),
            closed: &|c| !x || to(c),
            readout: &|(r, c)| if x { c == shift } else { r == 0 },
            in_result: &|c| x && !from(c) && c.iter().all(|q| q.1 <= shift),
        }
        .build()
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Fewest faults that flip the logical outcome without triggering a detector.
    pub(crate) fn distance(m: &FaultModel) -> usize {
        // Shortest path over (node, flipped) with unit weights, from the boundary back to it.
        let b = m.num_detectors;
        let mut adj = vec![Vec::new(); b + 1];
        for f in &m.faults {
            let (u, v) = match f.detectors[..] {
                [] => (b, b),
                [u] => (u, b),
                [u, v] => (u, v),
                _ => unreachable!(),
            };
            adj[u].push((v, f.flips_logical));
            adj[v].push((u, f.flips_logical));
        }
        let mut seen = vec![[false; 2]; b + 1];
        seen[b][0] = true;
        let mut layer = vec![(b, false)];
        for steps in 1.. {
            let mut next = Vec::new();
            for &(u, s) in &layer {
                for &(v, f) in &adj[u] {
                    if (v, s ^ f) == (b, true) {
                        return steps;
                    }
                    if !std::mem::replace(&mut seen[v][usize::from(s ^ f)], true) {
                        next.push((v, s ^ f));
                    }
                }
            }
            layer = next;
        }
        unreachable!()
    }

    #[test]
    fn fault_distances() {
        for d in [3, 5] {
            assert_eq!(memory(d, d, 0.01, 0.01).each_ref().map(distance), [d, d]);
            assert_eq!(movement(d, d + 1, d, 0.01, 0.01).each_ref().map(distance), [d, d]);
            assert_eq!(movement(d, 1, d, 0.01, 0.01).each_ref().map(distance), [d, d]);
            // The parity readout is only as good as the number of rounds it is repeated for.
            for rounds in 1..=d {
                assert_eq!(lattice_surgery(d, rounds, 0.01, 0.01).each_ref().map(distance), [rounds, d]);
            }
        }
    }

    #[test]
    fn single_faults_are_always_corrected() {
        let ops = [memory(3, 3, 0.01, 0.01), lattice_surgery(3, 3, 0.01, 0.01), movement(3, 4, 3, 0.01, 0.01), distributed_memory(3, 3, 0.01, 0.01, 0.05)];
        for m in ops.iter().flatten() {
            let dec = Matcher::new(m);
            assert!(m.faults.iter().all(|f| dec.decode(&f.detectors) == f.flips_logical));
        }
    }

    #[test]
    fn matching_agrees_with_brute_force() {
        // Against the minimum over all matchings, enumerated recursively without splitting into groups.
        fn best(m: &Matcher, d: &[usize]) -> f64 {
            let Some((&a, rest)) = d.split_first() else { return 0.0 };
            let b = m.dist.len() - 1;
            let mut out = m.dist[a][b].0 + best(m, rest);
            for i in 0..rest.len() {
                let others: Vec<usize> = rest.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, &x)| x).collect();
                out = out.min(m.dist[a][rest[i]].0 + best(m, &others));
            }
            out
        }
        let model = &memory(3, 3, 0.03, 0.05)[0];
        let m = Matcher::new(model);
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..200 {
            let (defects, _) = model.sample(&mut rng);
            if defects.len() > 8 {
                continue;
            }
            let b = m.dist.len() - 1;
            // The best matching restricted to the decoded class must reach the overall optimum.
            fn class(m: &Matcher, d: &[usize], b: usize) -> [f64; 2] {
                let Some((&a, rest)) = d.split_first() else { return [0.0, f64::INFINITY] };
                let mut out = [f64::INFINITY; 2];
                let mut offer = |step: (f64, bool), sub: [f64; 2]| {
                    for s in 0..2 {
                        out[s ^ usize::from(step.1)] = out[s ^ usize::from(step.1)].min(step.0 + sub[s]);
                    }
                };
                offer(m.dist[a][b], class(m, rest, b));
                for i in 0..rest.len() {
                    let others: Vec<usize> = rest.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, &x)| x).collect();
                    offer(m.dist[a][rest[i]], class(m, &others, b));
                }
                out
            }
            let classes = class(&m, &defects, b);
            for flip in [m.decode(&defects), m.small(&defects), m.blossom(&defects)] {
                assert!((classes[usize::from(flip)] - best(&m, &defects)).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn distance_helps_below_threshold_and_hurts_above() {
        let rate = |d, p| failure_rate(&memory(d, d, p, p), 6000, 3);
        // The crossing is near 3 % (see examples/threshold.rs).
        assert!(rate(7, 0.01) < 0.3 * rate(3, 0.01));
        assert!(rate(7, 0.045) > rate(3, 0.045));
    }

    #[test]
    fn repeating_the_merge_protects_the_parity() {
        let rate = |rounds| failure_rate(&lattice_surgery(3, rounds, 0.004, 0.02)[..1], 8000, 5);
        let (one, three) = (rate(1), rate(3));
        // One round with four seam checks fails about 4 q of the time.
        assert!((0.04..0.10).contains(&one) && three < 0.35 * one, "{one} {three}");
    }

    #[test]
    fn a_noisy_seam_costs_less_than_noise_everywhere() {
        let (p, bell) = (0.005, 0.05);
        let local = failure_rate(&memory(5, 5, p, p), 8000, 7);
        let seam = failure_rate(&distributed_memory(5, 5, p, p, bell), 8000, 7);
        let everywhere = failure_rate(&memory(5, 5, p + bell / 1.5, p + 2.0 * bell / 1.5), 8000, 7);
        assert!(local < seam && seam < 0.3 * everywhere, "{local} {seam} {everywhere}");
        assert_eq!(bell_pairs_per_round(3), 5);
    }
}
