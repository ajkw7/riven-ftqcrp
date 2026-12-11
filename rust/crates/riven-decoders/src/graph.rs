//! Graph-based decoders for lattice and topological codes: a generic
//! `DecodingGraph` over check nodes plus an optional virtual boundary node,
//! with edges labeled by the physical qubit(s) whose error triggers that pair
//! of checks.
//!
//! Two graph decoders are provided:
//! - `mwpm_decode`: exact minimum-weight perfect matching via bitmask DP over
//!   defect nodes (doubled with boundary twins), capped at `m <= 24` nodes.
//! - `union_find_decode`: Delfosse-Nickerson cluster growth followed by exact
//!   (or greedy fallback) matching within each cluster.

use std::collections::BTreeMap;

/// One matched pair from a decoder's internal matching, for visualizing
/// *which* defects a decoder paired together (not just the flattened
/// correction-qubit list). `b = None` means `a` was matched to the virtual
/// boundary node rather than another defect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchedPair {
    pub a: usize,
    pub b: Option<usize>,
    pub qubits: Vec<usize>,
}

pub trait Decoder {
    /// Given the set of triggered check (ancilla) indices, returns the
    /// physical qubits to flip.
    fn decode(&self, defects: &[usize]) -> Vec<usize>;
}

#[derive(Debug, Clone)]
struct Edge {
    to: usize,
    weight: f64,
    qubits: Vec<usize>,
}

/// `num_checks` real nodes, indexed `0..num_checks`; if `has_boundary`, node
/// `num_checks` is a virtual boundary node that error chains can terminate
/// on without needing a second real defect to pair with.
#[derive(Debug, Clone)]
pub struct DecodingGraph {
    num_checks: usize,
    has_boundary: bool,
    adj: Vec<Vec<Edge>>,
}

impl DecodingGraph {
    pub fn new(num_checks: usize, has_boundary: bool) -> Self {
        let n = num_checks + usize::from(has_boundary);
        Self {
            num_checks,
            has_boundary,
            adj: vec![Vec::new(); n],
        }
    }

    pub fn num_nodes(&self) -> usize {
        self.num_checks + usize::from(self.has_boundary)
    }

    pub fn boundary_node(&self) -> Option<usize> {
        self.has_boundary.then_some(self.num_checks)
    }

    pub fn add_edge(&mut self, a: usize, b: usize, weight: f64, qubits: Vec<usize>) {
        let n = self.num_nodes();
        assert!(
            a < n && b < n,
            "add_edge: node index out of range (a={a}, b={b}, num_nodes={n})"
        );
        assert!(
            weight.is_finite() && weight >= 0.0,
            "add_edge: weight must be finite and non-negative, got {weight}"
        );
        self.adj[a].push(Edge {
            to: b,
            weight,
            qubits: qubits.clone(),
        });
        self.adj[b].push(Edge {
            to: a,
            weight,
            qubits,
        });
    }

    /// Connects check `a` to the boundary (a data-qubit error whose chain
    /// runs off the physical edge of the code, triggering only one check).
    pub fn add_boundary_edge(&mut self, a: usize, weight: f64, qubits: Vec<usize>) {
        assert!(
            a < self.num_checks,
            "add_boundary_edge: check index {a} out of range ({} checks)",
            self.num_checks
        );
        let b = self.boundary_node().expect("graph has no boundary node");
        self.add_edge(a, b, weight, qubits);
    }

    /// Dijkstra from `source`: shortest distance and the XOR-combined
    /// (self-canceling) qubit correction to reach every other node.
    fn shortest_paths(&self, source: usize) -> (Vec<f64>, Vec<Vec<usize>>) {
        let n = self.num_nodes();
        assert!(
            source < n,
            "shortest_paths: source {source} out of range ({n} nodes)"
        );
        let mut dist = vec![f64::INFINITY; n];
        let mut correction: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut visited = vec![false; n];
        dist[source] = 0.0;

        for _ in 0..n {
            let mut u = None;
            let mut best = f64::INFINITY;
            for v in 0..n {
                if !visited[v] && dist[v] < best {
                    best = dist[v];
                    u = Some(v);
                }
            }
            let Some(u) = u else { break };
            visited[u] = true;
            for e in &self.adj[u] {
                let nd = dist[u] + e.weight;
                if nd < dist[e.to] - 1e-12 {
                    dist[e.to] = nd;
                    let mut path = correction[u].clone();
                    xor_extend(&mut path, &e.qubits);
                    correction[e.to] = path;
                }
            }
        }
        (dist, correction)
    }

    /// Exact minimum-weight perfect matching over `defects` (doubled
    /// against boundary twins so an odd defect count is allowed whenever
    /// the graph has a boundary). Panics if the resulting matching problem
    /// exceeds 24 nodes; use `union_find_decode` for larger defect sets.
    pub fn mwpm_decode(&self, defects: &[usize]) -> Vec<usize> {
        self.mwpm_decode_with_pairs(defects).0
    }

    /// Same as `mwpm_decode`, but also returns which defects (or defect ->
    /// boundary) the matching paired together, for visualization.
    pub fn mwpm_decode_with_pairs(&self, defects: &[usize]) -> (Vec<usize>, Vec<MatchedPair>) {
        if defects.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let k = defects.len();
        assert!(
            self.has_boundary || k.is_multiple_of(2),
            "odd defect count with no boundary node: no perfect matching exists"
        );

        let mut dist_rows = Vec::with_capacity(k);
        let mut path_rows = Vec::with_capacity(k);
        for &d in defects {
            let (dist, corr) = self.shortest_paths(d);
            dist_rows.push(dist);
            path_rows.push(corr);
        }
        let boundary_idx = self.boundary_node();
        let total = if boundary_idx.is_some() { 2 * k } else { k };
        assert!(
            total <= 24,
            "mwpm_decode: {total} matching nodes exceeds the exact solver's limit of 24"
        );

        let boundary = || boundary_idx.expect("twin node index implies this graph has a boundary");
        let weight = |a: usize, b: usize| -> f64 {
            if a < k && b < k {
                dist_rows[a][defects[b]]
            } else if a < k {
                dist_rows[a][boundary()]
            } else if b < k {
                dist_rows[b][boundary()]
            } else {
                0.0
            }
        };
        let path_of = |a: usize, b: usize| -> Vec<usize> {
            if a < k && b < k {
                path_rows[a][defects[b]].clone()
            } else if a < k {
                path_rows[a][boundary()].clone()
            } else if b < k {
                path_rows[b][boundary()].clone()
            } else {
                Vec::new()
            }
        };

        let size = 1usize << total;
        let mut dp = vec![f64::INFINITY; size];
        let mut parent_pair = vec![(0usize, 0usize); size];
        dp[0] = 0.0;
        for mask in 1..size {
            if mask.count_ones() % 2 != 0 {
                continue;
            }
            let first = mask.trailing_zeros() as usize;
            let mut best = f64::INFINITY;
            let mut best_pair = (0, 0);
            for j in (first + 1)..total {
                if mask & (1 << j) != 0 {
                    let rest = mask & !(1 << first) & !(1 << j);
                    let cost = weight(first, j) + dp[rest];
                    if cost < best {
                        best = cost;
                        best_pair = (first, j);
                    }
                }
            }
            dp[mask] = best;
            parent_pair[mask] = best_pair;
        }

        let mut mask = size - 1;
        let mut correction = Vec::new();
        let mut pairs = Vec::new();
        if dp[mask].is_infinite() {
            return (correction, pairs);
        }
        for _ in 0..total {
            if mask == 0 {
                break;
            }
            let (a, b) = parent_pair[mask];
            let qubits = path_of(a, b);
            xor_extend(&mut correction, &qubits);
            match (a < k, b < k) {
                (true, true) => pairs.push(MatchedPair {
                    a: defects[a],
                    b: Some(defects[b]),
                    qubits,
                }),
                (true, false) => pairs.push(MatchedPair {
                    a: defects[a],
                    b: None,
                    qubits,
                }),
                (false, true) => pairs.push(MatchedPair {
                    a: defects[b],
                    b: None,
                    qubits,
                }),
                (false, false) => {} // both boundary twins: no real defect involved
            }
            mask &= !(1 << a);
            mask &= !(1 << b);
        }
        debug_assert_eq!(
            mask, 0,
            "mwpm_decode: matching reconstruction did not fully unwind"
        );
        (correction, pairs)
    }

    /// Greedy nearest-available-partner matching (always terminates regardless
    /// of defect count; fallback for clusters too large for exact MWPM).
    pub fn greedy_match_decode(&self, defects: &[usize]) -> Vec<usize> {
        self.greedy_match_decode_with_pairs(defects).0
    }

    /// Same as `greedy_match_decode`, but also returns which defects (or
    /// defect -> boundary) were paired together, for visualization.
    pub fn greedy_match_decode_with_pairs(
        &self,
        defects: &[usize],
    ) -> (Vec<usize>, Vec<MatchedPair>) {
        if defects.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut remaining: Vec<usize> = defects.to_vec();
        let mut correction = Vec::new();
        let mut pairs = Vec::new();
        for _ in 0..defects.len() {
            let Some(d) = remaining.pop() else { break };
            let (dist, corr) = self.shortest_paths(d);
            let boundary_dist = self
                .boundary_node()
                .map(|b| dist[b])
                .unwrap_or(f64::INFINITY);

            let mut best_partner: Option<usize> = None;
            let mut best_dist = boundary_dist;
            for (idx, &other) in remaining.iter().enumerate() {
                if dist[other] < best_dist {
                    best_dist = dist[other];
                    best_partner = Some(idx);
                }
            }

            let path = if let Some(idx) = best_partner {
                let other = remaining.remove(idx);
                pairs.push(MatchedPair {
                    a: d,
                    b: Some(other),
                    qubits: corr[other].clone(),
                });
                corr[other].clone()
            } else if let Some(b) = self.boundary_node() {
                pairs.push(MatchedPair {
                    a: d,
                    b: None,
                    qubits: corr[b].clone(),
                });
                corr[b].clone()
            } else {
                Vec::new()
            };
            xor_extend(&mut correction, &path);
        }
        (correction, pairs)
    }

    /// Union-find-style clustering decoder: grows the smallest unsettled
    /// cluster by one edge-layer at a time (size-priority order) until every
    /// cluster has even defect parity or touches the boundary, then matches
    /// within each final cluster. Growth unions into a neighbor regardless
    /// of whether another cluster already claimed it, so two clusters that
    /// meet (even a settled one and a later-growing one) merge and get
    /// matched together instead of being permanently walled off from each
    /// other.
    pub fn union_find_decode(&self, defects: &[usize]) -> Vec<usize> {
        self.union_find_decode_with_pairs(defects).0
    }

    /// Same as `union_find_decode`, but also returns which defects (or
    /// defect -> boundary) each cluster's sub-decode paired together, for
    /// visualization.
    pub fn union_find_decode_with_pairs(
        &self,
        defects: &[usize],
    ) -> (Vec<usize>, Vec<MatchedPair>) {
        if defects.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let n = self.num_nodes();
        let mut parent: Vec<usize> = (0..n).collect();
        let mut size: Vec<usize> = vec![1; n];

        // Iterative find with path compression.
        fn find(parent: &mut [usize], x: usize) -> usize {
            let n = parent.len();
            let mut root = x;
            for _ in 0..n {
                if parent[root] == root {
                    break;
                }
                root = parent[root];
            }
            debug_assert_eq!(
                parent[root], root,
                "find: did not reach a root within n steps"
            );

            let mut cur = x;
            for _ in 0..n {
                if cur == root {
                    break;
                }
                let next = parent[cur];
                parent[cur] = root;
                cur = next;
            }
            root
        }
        // Union by size: attach the smaller root under the larger.
        fn union(parent: &mut [usize], size: &mut [usize], a: usize, b: usize) {
            let ra = find(parent, a);
            let rb = find(parent, b);
            if ra == rb {
                return;
            }
            let (small, big) = if size[ra] <= size[rb] {
                (ra, rb)
            } else {
                (rb, ra)
            };
            parent[small] = big;
            size[big] += size[small];
        }

        let mut in_cluster = vec![false; n];
        for &d in defects {
            in_cluster[d] = true;
        }
        let boundary_node = self.boundary_node();

        // Unsettled: odd defect count, not touching the boundary.
        let is_unsettled = |parent: &mut [usize], root: usize| -> bool {
            let mut count = 0usize;
            for &d in defects {
                if find(parent, d) == root {
                    count += 1;
                }
            }
            let touches_boundary = boundary_node.is_some_and(|b| find(parent, b) == root);
            !count.is_multiple_of(2) && !touches_boundary
        };

        let max_rounds = n + 1;
        for _ in 0..max_rounds {
            let mut roots: Vec<usize> = defects.iter().map(|&d| find(&mut parent, d)).collect();
            roots.sort_unstable();
            roots.dedup();
            let smallest_unsettled = roots
                .into_iter()
                .filter(|&r| is_unsettled(&mut parent, r))
                .min_by_key(|&r| size[r]);
            let Some(root) = smallest_unsettled else {
                break;
            };

            let mut growth = Vec::new();
            for (u, &touched) in in_cluster.iter().enumerate() {
                if touched && find(&mut parent, u) == root {
                    for e in &self.adj[u] {
                        if find(&mut parent, e.to) != root {
                            growth.push((u, e.to));
                        }
                    }
                }
            }
            if growth.is_empty() {
                break;
            }
            for (u, v) in growth {
                in_cluster[v] = true;
                union(&mut parent, &mut size, u, v);
            }
        }

        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &d in defects {
            groups.entry(find(&mut parent, d)).or_default().push(d);
        }

        let mut correction = Vec::new();
        let mut pairs = Vec::new();
        for group in groups.into_values() {
            let matching_nodes = if self.has_boundary {
                2 * group.len()
            } else {
                group.len()
            };
            let (sub, sub_pairs) = if matching_nodes <= 24 {
                self.mwpm_decode_with_pairs(&group)
            } else {
                self.greedy_match_decode_with_pairs(&group)
            };
            xor_extend(&mut correction, &sub);
            pairs.extend(sub_pairs);
        }
        (correction, pairs)
    }
}

fn xor_extend(base: &mut Vec<usize>, additions: &[usize]) {
    for &q in additions {
        if let Some(pos) = base.iter().position(|&x| x == q) {
            base.remove(pos);
        } else {
            base.push(q);
        }
    }
}

pub struct MwpmDecoder(pub DecodingGraph);
pub struct UnionFindDecoder(pub DecodingGraph);

impl Decoder for MwpmDecoder {
    fn decode(&self, defects: &[usize]) -> Vec<usize> {
        self.0.mwpm_decode(defects)
    }
}

impl Decoder for UnionFindDecoder {
    fn decode(&self, defects: &[usize]) -> Vec<usize> {
        self.0.union_find_decode(defects)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 4-node ring (like four Z-checks around a distance-3 repetition
    /// code's cycle) with a boundary attached to node 0.
    fn ring_graph() -> DecodingGraph {
        let mut g = DecodingGraph::new(4, true);
        g.add_edge(0, 1, 1.0, vec![10]);
        g.add_edge(1, 2, 1.0, vec![11]);
        g.add_edge(2, 3, 1.0, vec![12]);
        g.add_edge(3, 0, 1.0, vec![13]);
        g.add_boundary_edge(0, 1.0, vec![20]);
        g
    }

    #[test]
    fn single_defect_matches_to_boundary() {
        let g = ring_graph();
        let correction = g.mwpm_decode(&[2]);
        // The boundary is only attached at node 0, two hops from node 2 in
        // either direction around the ring, plus the final hop onto the
        // boundary itself: 3 correction qubits total.
        assert_eq!(correction.len(), 3);
    }

    #[test]
    fn adjacent_pair_matches_directly() {
        let g = ring_graph();
        let correction = g.mwpm_decode(&[1, 2]);
        assert_eq!(correction, vec![11]);
    }

    #[test]
    fn union_find_agrees_with_mwpm_on_small_instance() {
        let g = ring_graph();
        // For the fully-symmetric 4-defect case the minimum-weight matching
        // isn't unique (opposite-pair matchings tie), so only weight (via
        // correction length) is compared there; the other two cases have a
        // unique optimum and must match exactly.
        for defects in [vec![1, 2], vec![2]] {
            let mut a = g.mwpm_decode(&defects);
            let mut b = g.union_find_decode(&defects);
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "mismatch for defects {defects:?}");
        }
        let all = vec![0, 1, 2, 3];
        assert_eq!(g.mwpm_decode(&all).len(), g.union_find_decode(&all).len());
    }

    #[test]
    fn no_defects_means_no_correction() {
        let g = ring_graph();
        assert!(g.mwpm_decode(&[]).is_empty());
        assert!(g.union_find_decode(&[]).is_empty());
    }

    /// Defect 0 freezes onto the boundary in round 1; defect 4 grows toward
    /// it over several rounds. Optimal is pairing them directly (4 hops),
    /// not routing each through the boundary (1 + 5 = 6).
    #[test]
    fn union_find_merges_into_a_frozen_neighboring_cluster() {
        let mut g = DecodingGraph::new(5, true);
        g.add_edge(0, 1, 1.0, vec![10]);
        g.add_edge(1, 2, 1.0, vec![11]);
        g.add_edge(2, 3, 1.0, vec![12]);
        g.add_edge(3, 4, 1.0, vec![13]);
        g.add_boundary_edge(0, 1.0, vec![20]);

        let defects = vec![0, 4];
        let mut expected = g.mwpm_decode(&defects);
        let mut actual = g.union_find_decode(&defects);
        expected.sort_unstable();
        actual.sort_unstable();
        assert_eq!(actual, expected);
        assert_eq!(
            actual.len(),
            4,
            "optimal match is the direct 4-hop pairing, not via the boundary"
        );
    }

    #[test]
    fn mwpm_pairs_reconstruct_the_correction() {
        let g = ring_graph();
        let (correction, pairs) = g.mwpm_decode_with_pairs(&[1, 2]);
        assert_eq!(
            pairs,
            vec![MatchedPair {
                a: 1,
                b: Some(2),
                qubits: vec![11]
            }]
        );
        assert_eq!(correction, vec![11]);
    }

    #[test]
    fn mwpm_pairs_record_boundary_matches() {
        let g = ring_graph();
        let (_, pairs) = g.mwpm_decode_with_pairs(&[2]);
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].a, 2);
        assert_eq!(pairs[0].b, None);
    }

    #[test]
    fn union_find_pairs_cover_every_defect_exactly_once() {
        let mut g = DecodingGraph::new(5, true);
        g.add_edge(0, 1, 1.0, vec![10]);
        g.add_edge(1, 2, 1.0, vec![11]);
        g.add_edge(2, 3, 1.0, vec![12]);
        g.add_edge(3, 4, 1.0, vec![13]);
        g.add_boundary_edge(0, 1.0, vec![20]);

        let defects = vec![0, 4];
        let (_, pairs) = g.union_find_decode_with_pairs(&defects);
        let mut touched: Vec<usize> = pairs
            .iter()
            .flat_map(|p| [Some(p.a), p.b])
            .flatten()
            .collect();
        touched.sort_unstable();
        assert_eq!(
            touched,
            vec![0, 4],
            "every defect must appear in exactly one matched pair"
        );
    }

    #[test]
    fn greedy_fallback_terminates_on_large_defect_sets() {
        let mut g = DecodingGraph::new(30, false);
        for i in 0..29 {
            g.add_edge(i, i + 1, 1.0, vec![100 + i]);
        }
        let defects: Vec<usize> = (0..30).step_by(2).collect(); // 15 defects, even count
        let correction = g.greedy_match_decode(&defects);
        assert!(!correction.is_empty());
    }
}
