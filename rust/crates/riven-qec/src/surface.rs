//! Rotated surface code: a distance-`d` CSS code on a rotated square lattice
//! with open (planar) boundaries, using d^2 data qubits and d^2-1 weight-4
//! (interior) and weight-2 (boundary) stabilizer checks split between X and Z.
//!
//! Data qubits sit on a d x d grid. Plaquette checks are kept as weight-4 in
//! the interior and weight-2 along matching boundaries (Z-type on top/bottom,
//! X-type on left/right), giving X_L along row 0 and Z_L along column 0.

use rand::Rng;
use riven_circuit::{
    estimate_flip_rates_at_gates, execute_in_shot, last_outcomes, Circuit, FlipRates, NoiseConfig, ShotState,
};
use riven_decoders::{belief_propagation_decode, DecodingGraph, MatchedPair, ParityCheckMatrix};
use riven_hardware::DeviceProfile;
use riven_stabilizer::StabilizerTableau;
use riven_syndrome::SyndromeTimeline;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CheckKind {
    X,
    Z,
}

#[derive(Debug, Clone)]
pub struct Check {
    pub kind: CheckKind,
    pub ancilla: usize,
    pub data_qubits: Vec<usize>,
    pub position: (i32, i32),
}

#[derive(Debug, Clone)]
pub struct SurfaceCodeLattice {
    pub distance: usize,
    pub num_data: usize,
    pub num_ancilla: usize,
    pub checks: Vec<Check>,
    /// Data qubits forming the logical X operator: row 0, spanning the
    /// left-right boundary.
    pub logical_x: Vec<usize>,
    /// Data qubits forming the logical Z operator: column 0, spanning the
    /// top-bottom boundary.
    pub logical_z: Vec<usize>,
    data_index: HashMap<(i32, i32), usize>,
}

impl SurfaceCodeLattice {
    pub fn new(distance: usize) -> Self {
        assert!(distance >= 2, "surface code distance must be >= 2");
        let d = distance as i32;

        let mut data_index: HashMap<(i32, i32), usize> = HashMap::new();
        for r in 0..d {
            for c in 0..d {
                let idx = data_index.len();
                data_index.insert((r, c), idx);
            }
        }
        let num_data = data_index.len();

        let mut checks = Vec::new();
        let mut next_ancilla = num_data;
        for r in -1..d {
            for c in -1..d {
                let corners = [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)];
                let neighbors: Vec<usize> = corners
                    .iter()
                    .filter_map(|pos| data_index.get(pos).copied())
                    .collect();
                if neighbors.len() < 2 {
                    continue; // outer corner of the whole lattice: no check here
                }
                let is_x_color = (r + c).rem_euclid(2) == 0;
                let on_row_boundary = r == -1 || r == d - 1;
                let on_col_boundary = c == -1 || c == d - 1;

                let kind = if neighbors.len() == 4 {
                    if is_x_color {
                        CheckKind::X
                    } else {
                        CheckKind::Z
                    }
                } else if on_row_boundary && !on_col_boundary {
                    if is_x_color {
                        continue; // top/bottom edge only keeps Z-type checks
                    }
                    CheckKind::Z
                } else if on_col_boundary && !on_row_boundary {
                    if !is_x_color {
                        continue; // left/right edge only keeps X-type checks
                    }
                    CheckKind::X
                } else {
                    continue;
                };

                checks.push(Check {
                    kind,
                    ancilla: next_ancilla,
                    data_qubits: neighbors,
                    position: (r, c),
                });
                next_ancilla += 1;
            }
        }
        let num_ancilla = checks.len();

        let logical_x: Vec<usize> = (0..d).map(|c| data_index[&(0, c)]).collect();
        let logical_z: Vec<usize> = (0..d).map(|r| data_index[&(r, 0)]).collect();

        Self {
            distance,
            num_data,
            num_ancilla,
            checks,
            logical_x,
            logical_z,
            data_index,
        }
    }

    pub fn total_qubits(&self) -> usize {
        self.num_data + self.num_ancilla
    }
}

/// Log-likelihood edge weight `ln((1 - p) / p)` for matching decoders.
///
/// Clamps `p` into `[1e-9, 0.5]` so weights remain finite and non-negative.
pub fn log_likelihood_weight(p: f64) -> f64 {
    assert!(
        p.is_finite() && (0.0..=1.0).contains(&p),
        "log_likelihood_weight: p must be finite and in [0, 1], got {p}"
    );
    let p_eff = p.clamp(1e-9, 0.5);
    ((1.0 - p_eff) / p_eff).ln().max(0.0)
}

impl SurfaceCodeLattice {
    fn build_decoding_graph_with_weights(
        &self,
        kind: CheckKind,
        edge_weight: impl Fn(&[usize]) -> f64,
    ) -> (DecodingGraph, HashMap<usize, usize>) {
        let relevant: Vec<&Check> = self.checks.iter().filter(|c| c.kind == kind).collect();
        let mut position_to_index: HashMap<(i32, i32), usize> = HashMap::new();
        let mut ancilla_to_node = HashMap::new();
        for (i, c) in relevant.iter().enumerate() {
            position_to_index.insert(c.position, i);
            ancilla_to_node.insert(c.ancilla, i);
        }

        let mut graph = DecodingGraph::new(relevant.len(), true);
        for (i, c) in relevant.iter().enumerate() {
            let (r, cc) = c.position;
            for (dr, dc) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                let diag = (r + dr, cc + dc);
                if let Some(&j) = position_to_index.get(&diag) {
                    if i < j {
                        let other = relevant[j];
                        let shared: Vec<usize> = c
                            .data_qubits
                            .iter()
                            .filter(|q| other.data_qubits.contains(q))
                            .copied()
                            .collect();
                        let w = edge_weight(&shared);
                        graph.add_edge(i, j, w, shared);
                    }
                } else {
                    // Missing diagonal partner (off-lattice or dropped by
                    // boundary coloring): add a boundary edge for the shared
                    // corner data qubit if present.
                    let shared_pos = (r + i32::from(dr > 0), cc + i32::from(dc > 0));
                    if let Some(&q) = self.data_index.get(&shared_pos) {
                        let qubits = vec![q];
                        let w = edge_weight(&qubits);
                        graph.add_boundary_edge(i, w, qubits);
                    }
                }
            }
        }
        (graph, ancilla_to_node)
    }

    /// Builds the unweighted decoding graph for one check type (uniform weight
    /// `1.0`). Nodes are that type's checks (in `self.checks` order restricted
    /// to `kind`), edges connect diagonally-adjacent same-type checks, and a
    /// virtual boundary node absorbs chains that reach a missing diagonal
    /// partner. Returns the graph plus an ancilla-qubit-index -> graph-node
    /// map.
    pub fn decoding_graph(&self, kind: CheckKind) -> (DecodingGraph, HashMap<usize, usize>) {
        self.build_decoding_graph_with_weights(kind, |_| 1.0)
    }

    /// Weighted spatial decoding graph with uniform log-likelihood edge weight `ln((1-p)/p)`.
    pub fn decoding_graph_weighted(
        &self,
        kind: CheckKind,
        p_data: f64,
    ) -> (DecodingGraph, HashMap<usize, usize>) {
        let w = log_likelihood_weight(p_data);
        self.build_decoding_graph_with_weights(kind, |_| w)
    }

    /// Weighted spatial decoding graph using per-data-qubit error probabilities.
    ///
    /// For edges spanning multiple qubits, combines them as `1 - prod(1 - p_q)`.
    pub fn decoding_graph_with_qubit_rates(
        &self,
        kind: CheckKind,
        qubit_error_rates: &[f64],
    ) -> (DecodingGraph, HashMap<usize, usize>) {
        assert!(
            qubit_error_rates.len() >= self.num_data,
            "qubit_error_rates length {} < num_data {}",
            qubit_error_rates.len(),
            self.num_data
        );
        self.build_decoding_graph_with_weights(kind, |qubits| {
            let mut no_error = 1.0;
            for &q in qubits {
                let pq = qubit_error_rates[q].clamp(0.0, 1.0);
                no_error *= 1.0 - pq;
            }
            let p_edge = (1.0 - no_error).clamp(0.0, 1.0);
            log_likelihood_weight(p_edge)
        })
    }

    /// Builds a `ParityCheckMatrix` for one check type directly over data
    /// qubits, returning the matrix and the ancilla-qubit index for each row.
    pub fn check_matrix(&self, kind: CheckKind) -> (ParityCheckMatrix, Vec<usize>) {
        let relevant: Vec<&Check> = self.checks.iter().filter(|c| c.kind == kind).collect();
        let order: Vec<usize> = relevant.iter().map(|c| c.ancilla).collect();
        let rows: Vec<Vec<usize>> = relevant.iter().map(|c| c.data_qubits.clone()).collect();
        (ParityCheckMatrix::new(self.num_data, rows), order)
    }

    /// A space-time decoding graph over `rounds` copies of one check type's
    /// spatial graph, connected by temporal edges between the same check in
    /// consecutive rounds. A detection event is either a genuine data error
    /// (best explained by a spatial or spatial-boundary edge, carrying the
    /// same data-qubit correction as the single-round graph) or a
    /// measurement error (best explained by a temporal edge, carrying an
    /// *empty* correction -- the ancilla misfired, not the data). Decoding
    /// the *whole* detection-event history through one matching problem,
    /// rather than trusting only the final round's raw syndrome, is what
    /// lets a last-round measurement blip resolve as "no data correction
    /// needed" instead of a spurious one. Returns the graph plus a
    /// `(round, ancilla) -> node` map; the shared boundary node is reachable
    /// from every round via that round's own spatial boundary edges (no
    /// separate start/end-of-time boundary -- a documented simplification).
    /// `w_last` is the spatial weight in the last round, which differs when
    /// that round is a readout of the data qubits themselves.
    fn build_space_time_graph(
        &self,
        kind: CheckKind,
        rounds: usize,
        w_spatial: f64,
        w_temporal: f64,
        w_last: f64,
    ) -> (DecodingGraph, HashMap<(usize, usize), usize>) {
        assert!(
            rounds >= 1,
            "space_time_decoding_graph: rounds must be >= 1"
        );
        let relevant: Vec<&Check> = self.checks.iter().filter(|c| c.kind == kind).collect();
        let n = relevant.len();
        let mut position_to_index: HashMap<(i32, i32), usize> = HashMap::new();
        let mut node_map: HashMap<(usize, usize), usize> = HashMap::new();
        for (i, c) in relevant.iter().enumerate() {
            position_to_index.insert(c.position, i);
            for round in 0..rounds {
                node_map.insert((round, c.ancilla), round * n + i);
            }
        }

        let mut graph = DecodingGraph::new(rounds * n, true);
        for round in 0..rounds {
            let w_spatial = if round + 1 == rounds { w_last } else { w_spatial };
            for (i, c) in relevant.iter().enumerate() {
                let node_i = round * n + i;
                let (r, cc) = c.position;
                for (dr, dc) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                    let diag = (r + dr, cc + dc);
                    if let Some(&j) = position_to_index.get(&diag) {
                        if i < j {
                            let other = relevant[j];
                            let shared: Vec<usize> = c
                                .data_qubits
                                .iter()
                                .filter(|q| other.data_qubits.contains(q))
                                .copied()
                                .collect();
                            graph.add_edge(node_i, round * n + j, w_spatial, shared);
                        }
                    } else {
                        let shared_pos = (r + i32::from(dr > 0), cc + i32::from(dc > 0));
                        if let Some(&q) = self.data_index.get(&shared_pos) {
                            graph.add_boundary_edge(node_i, w_spatial, vec![q]);
                        }
                    }
                }
                if round + 1 < rounds {
                    graph.add_edge(node_i, (round + 1) * n + i, w_temporal, Vec::new());
                }
            }
        }
        (graph, node_map)
    }

    pub fn space_time_decoding_graph(
        &self,
        kind: CheckKind,
        rounds: usize,
    ) -> (DecodingGraph, HashMap<(usize, usize), usize>) {
        self.build_space_time_graph(kind, rounds, 1.0, 1.0, 1.0)
    }

    /// Weighted space-time decoding graph using `ln((1-p_data)/p_data)` on
    /// spatial/boundary edges and `ln((1-p_meas)/p_meas)` on temporal edges.
    pub fn space_time_decoding_graph_weighted(
        &self,
        kind: CheckKind,
        rounds: usize,
        p_data: f64,
        p_meas: f64,
    ) -> (DecodingGraph, HashMap<(usize, usize), usize>) {
        let w_spatial = log_likelihood_weight(p_data);
        let w_temporal = log_likelihood_weight(p_meas);
        self.build_space_time_graph(kind, rounds, w_spatial, w_temporal, w_spatial)
    }
}

/// Every check ancilla is reset to |0> before its H/CNOT/measure sequence:
/// this circuit is replayed once per round against a live tableau, and a
/// stale post-measurement ancilla state (not necessarily |0>) would XOR
/// its own history into the next round's reading instead of reporting that
/// round's true check parity.
fn append_checks(circuit: &mut Circuit, lattice: &SurfaceCodeLattice, kind: CheckKind) {
    for check in lattice.checks.iter().filter(|c| c.kind == kind) {
        circuit.reset(check.ancilla);
        match kind {
            CheckKind::Z => {
                for &q in &check.data_qubits {
                    circuit.cnot(q, check.ancilla);
                }
                circuit.measure(check.ancilla);
            }
            CheckKind::X => {
                circuit.h(check.ancilla);
                for &q in &check.data_qubits {
                    circuit.cnot(check.ancilla, q);
                }
                circuit.h(check.ancilla);
                circuit.measure(check.ancilla);
            }
        }
    }
}

pub(crate) fn build_syndrome_circuit(lattice: &SurfaceCodeLattice) -> Circuit {
    let mut c = Circuit::new(lattice.total_qubits());
    append_checks(&mut c, lattice, CheckKind::X);
    append_checks(&mut c, lattice, CheckKind::Z);
    c
}

pub(crate) fn syndrome_from_outcomes(
    lattice: &SurfaceCodeLattice,
    kind: CheckKind,
    outcomes: &HashMap<usize, u8>,
) -> HashMap<usize, bool> {
    lattice
        .checks
        .iter()
        .filter(|c| c.kind == kind)
        .map(|c| (c.ancilla, outcomes[&c.ancilla] == 1))
        .collect()
}

/// Which decoder algorithm resolves each syndrome round.
///
/// - `Mwpm`: exact minimum-weight perfect matching.
/// - `UnionFind`: Delfosse-Nickerson cluster growth, scaling to arbitrary defect counts.
/// - `BeliefPropagation`: sum-product message passing over the check matrix
///   using the trial's physical error rate as prior, falling back to `UnionFind`
///   if BP does not converge. Space-time decoding (multi-round trials, and
///   readouts that disagree with the syndrome) always uses `UnionFind` instead;
///   `SurfaceTrialResult::union_find_fallback` reports both cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoderChoice {
    Mwpm,
    UnionFind,
    BeliefPropagation,
}

const BP_MAX_ITERS: usize = 20;

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_correction(
    graph: &DecodingGraph,
    ancilla_to_node: &HashMap<usize, usize>,
    node_to_ancilla: &[usize],
    check_matrix: &ParityCheckMatrix,
    check_order: &[usize],
    syndrome: &HashMap<usize, bool>,
    p: f64,
    decoder: DecoderChoice,
) -> Vec<usize> {
    decode_correction_with_pairs(
        graph,
        ancilla_to_node,
        node_to_ancilla,
        check_matrix,
        check_order,
        syndrome,
        p,
        decoder,
    )
    .0
}

/// Correction qubits, matched ancilla pairs, and whether union-find stood in for
/// belief propagation.
type Decoded = (Vec<usize>, Vec<(usize, Option<usize>)>, bool);

/// Decodes `syndrome` with `decoder`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_correction_with_pairs(
    graph: &DecodingGraph,
    ancilla_to_node: &HashMap<usize, usize>,
    node_to_ancilla: &[usize],
    check_matrix: &ParityCheckMatrix,
    check_order: &[usize],
    syndrome: &HashMap<usize, bool>,
    p: f64,
    decoder: DecoderChoice,
) -> Decoded {
    let mut fallback = false;
    let mut defects: Vec<usize> = syndrome
        .iter()
        .filter(|&(_, &triggered)| triggered)
        .map(|(anc, _)| ancilla_to_node[anc])
        .collect();
    // `HashMap` order differs between runs and would decide ties.
    defects.sort_unstable();

    let (correction, pairs): (Vec<usize>, Vec<MatchedPair>) = match decoder {
        DecoderChoice::Mwpm => graph.mwpm_decode_with_pairs(&defects),
        DecoderChoice::UnionFind => graph.union_find_decode_with_pairs(&defects),
        DecoderChoice::BeliefPropagation => {
            let syndrome_bits: Vec<bool> = check_order.iter().map(|anc| syndrome[anc]).collect();
            let bp_prior = p.clamp(1e-6, 1.0 - 1e-6);
            let (bp_correction, converged) =
                belief_propagation_decode(check_matrix, &syndrome_bits, bp_prior, BP_MAX_ITERS);
            if converged {
                (bp_correction, Vec::new())
            } else {
                fallback = true;
                graph.union_find_decode_with_pairs(&defects)
            }
        }
    };
    let ancilla_pairs = pairs
        .into_iter()
        .map(|pair| {
            (
                node_to_ancilla[pair.a],
                pair.b.map(|b| node_to_ancilla[b]),
            )
        })
        .collect();
    (correction, ancilla_pairs, fallback)
}

/// Z-checks detect X (bit-flip) errors; X-checks detect Z (phase-flip)
/// errors -- the correction is the opposite Pauli from the check kind.
pub(crate) fn build_correction_circuit(
    num_qubits: usize,
    correction_from_x_checks: &[usize],
    correction_from_z_checks: &[usize],
) -> Circuit {
    let mut c = Circuit::new(num_qubits);
    for &q in correction_from_z_checks {
        c.x(q);
    }
    for &q in correction_from_x_checks {
        c.z(q);
    }
    c
}

/// Bundles a lattice with its precomputed decoding graphs and check matrices.
#[derive(Debug, Clone)]
pub struct SurfaceCodeContext {
    pub lattice: SurfaceCodeLattice,
    pub x_graph: DecodingGraph,
    pub x_map: HashMap<usize, usize>,
    pub x_node_to_ancilla: Vec<usize>,
    pub z_graph: DecodingGraph,
    pub z_map: HashMap<usize, usize>,
    pub z_node_to_ancilla: Vec<usize>,
    pub device: DeviceProfile,
    pub x_check_matrix: ParityCheckMatrix,
    pub x_check_order: Vec<usize>,
    pub z_check_matrix: ParityCheckMatrix,
    pub z_check_order: Vec<usize>,
}

impl SurfaceCodeContext {
    pub fn new(distance: usize) -> Self {
        let lattice = SurfaceCodeLattice::new(distance);
        let (x_graph, x_map) = lattice.decoding_graph(CheckKind::X);
        let (z_graph, z_map) = lattice.decoding_graph(CheckKind::Z);
        let mut x_node_to_ancilla = vec![0; x_map.len()];
        for (&anc, &node) in &x_map {
            x_node_to_ancilla[node] = anc;
        }
        let mut z_node_to_ancilla = vec![0; z_map.len()];
        for (&anc, &node) in &z_map {
            z_node_to_ancilla[node] = anc;
        }
        let device = crate::default_device(lattice.total_qubits());
        let (x_check_matrix, x_check_order) = lattice.check_matrix(CheckKind::X);
        let (z_check_matrix, z_check_order) = lattice.check_matrix(CheckKind::Z);
        Self {
            lattice,
            x_graph,
            x_map,
            x_node_to_ancilla,
            z_graph,
            z_map,
            z_node_to_ancilla,
            device,
            x_check_matrix,
            x_check_order,
            z_check_matrix,
            z_check_order,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SurfaceTrialResult {
    pub distance: usize,
    pub logical_bit_in: bool,
    pub logical_bit_out: bool,
    pub num_x_defects: usize,
    pub num_z_defects: usize,
    pub rounds: usize,
    pub num_measurement_blips: usize,
    /// One entry per round: the ancilla-qubit indices of every fired X
    /// check that round, for a syndrome-timeline visualization.
    pub x_defect_history: Vec<Vec<usize>>,
    /// Same, for Z checks.
    pub z_defect_history: Vec<Vec<usize>>,
    /// The final decode's actual matching: pairs of ancilla-qubit indices
    /// the X-check decoder paired together (`None` means matched to the
    /// boundary rather than another check), for visualizing *which* defects
    /// the decoder linked rather than just the flattened correction. For a
    /// multi-round trial (space-time decoding), a match explained by a
    /// temporal edge (the same ancilla across two rounds, i.e. "just a
    /// measurement blip") isn't a two-position edge and is omitted here
    /// rather than drawn misleadingly -- only same-round (spatial) matches
    /// appear.
    pub x_matched_pairs: Vec<(usize, Option<usize>)>,
    /// Same, for the Z-check decoder.
    pub z_matched_pairs: Vec<(usize, Option<usize>)>,
    /// `BeliefPropagation` was asked for, but union-find did at least one of
    /// the trial's decodes (not counting state preparation).
    pub union_find_fallback: bool,
}

impl SurfaceTrialResult {
    pub fn logical_error(&self) -> bool {
        self.logical_bit_in != self.logical_bit_out
    }
}

fn fired_ancillas(syndrome: &HashMap<usize, bool>) -> Vec<usize> {
    let mut ancillas: Vec<usize> = syndrome
        .iter()
        .filter(|&(_, &fired)| fired)
        .map(|(&anc, _)| anc)
        .collect();
    ancillas.sort_unstable();
    ancillas
}

struct SyndromeRoundOutcome {
    x_syndrome: HashMap<usize, bool>,
    z_syndrome: HashMap<usize, bool>,
    correction_from_x: Vec<usize>,
    correction_from_z: Vec<usize>,
    x_defects: Vec<usize>,
    z_defects: Vec<usize>,
    x_pairs: Vec<(usize, Option<usize>)>,
    z_pairs: Vec<(usize, Option<usize>)>,
    union_find_fallback: bool,
}

fn per_qubit_error_rates(
    lattice: &SurfaceCodeLattice,
    p: f64,
    device: &DeviceProfile,
    noise: &NoiseConfig,
) -> Option<Vec<f64>> {
    if !noise.idle_decay || (device.t1_us_overrides.is_empty() && device.t2_us_overrides.is_empty()) {
        return None;
    }
    let dur_us = device.readout_duration_ns / 1000.0;
    let rates = (0..lattice.num_data)
        .map(|q| {
            let t2 = device.t2_us(q).max(1e-9);
            let p_idle = (1.0 - (-dur_us / t2).exp()) * 0.5;
            (1.0 - (1.0 - p) * (1.0 - p_idle)).clamp(1e-9, 0.5)
        })
        .collect();
    Some(rates)
}

/// Measures and decodes both syndromes of round `round` (0 is the state
/// preparation), without applying a correction.
#[allow(clippy::too_many_arguments)]
fn measure_and_decode(
    t: &mut StabilizerTableau,
    ctx: &SurfaceCodeContext,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    shot: &mut ShotState,
    round: usize,
    p: f64,
    decoder: DecoderChoice,
    rng: &mut impl Rng,
) -> SyndromeRoundOutcome {
    let syndrome_circuit = build_syndrome_circuit(&ctx.lattice).starting_round(round);
    let outcomes = last_outcomes(&execute_in_shot(
        &syndrome_circuit,
        device,
        noise,
        shot,
        t,
        rng,
    ));
    let x_syndrome = syndrome_from_outcomes(&ctx.lattice, CheckKind::X, &outcomes);
    let z_syndrome = syndrome_from_outcomes(&ctx.lattice, CheckKind::Z, &outcomes);
    let x_defects = fired_ancillas(&x_syndrome);
    let z_defects = fired_ancillas(&z_syndrome);

    let custom_graphs = per_qubit_error_rates(&ctx.lattice, p, device, noise).map(|rates| {
        let (xg, _) = ctx.lattice.decoding_graph_with_qubit_rates(CheckKind::X, &rates);
        let (zg, _) = ctx.lattice.decoding_graph_with_qubit_rates(CheckKind::Z, &rates);
        (xg, zg)
    });
    let (x_graph, z_graph) = match &custom_graphs {
        Some((xg, zg)) => (xg, zg),
        None => (&ctx.x_graph, &ctx.z_graph),
    };

    let (correction_from_x, x_pairs, x_fallback) = decode_correction_with_pairs(
        x_graph,
        &ctx.x_map,
        &ctx.x_node_to_ancilla,
        &ctx.x_check_matrix,
        &ctx.x_check_order,
        &x_syndrome,
        p,
        decoder,
    );
    let (correction_from_z, z_pairs, z_fallback) = decode_correction_with_pairs(
        z_graph,
        &ctx.z_map,
        &ctx.z_node_to_ancilla,
        &ctx.z_check_matrix,
        &ctx.z_check_order,
        &z_syndrome,
        p,
        decoder,
    );

    SyndromeRoundOutcome {
        x_syndrome,
        z_syndrome,
        correction_from_x,
        correction_from_z,
        x_defects,
        z_defects,
        x_pairs,
        z_pairs,
        union_find_fallback: x_fallback || z_fallback,
    }
}

/// Collapses fresh qubits into the `+1` state of the `basis` logical operator:
/// `|0_L>` for `CheckKind::Z`, `|+_L>` for `CheckKind::X`.
///
/// The `basis` checks have known values here, so one that fires was misread or
/// follows a real error. It is not corrected: the correction could itself put
/// an error on the data, and a real error shows up again in the next round.
#[allow(clippy::too_many_arguments)]
fn prepare(
    t: &mut StabilizerTableau,
    ctx: &SurfaceCodeContext,
    basis: CheckKind,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    shot: &mut ShotState,
    p: f64,
    decoder: DecoderChoice,
    rng: &mut impl Rng,
) {
    let total = ctx.lattice.total_qubits();
    if basis == CheckKind::X {
        let mut plus = Circuit::new(total);
        for q in 0..ctx.lattice.num_data {
            plus.h(q);
        }
        execute_in_shot(&plus, device, noise, shot, t, rng);
    }
    let round = measure_and_decode(t, ctx, device, noise, shot, 0, p, decoder, rng);
    let fix = match basis {
        CheckKind::Z => build_correction_circuit(total, &round.correction_from_x, &[]),
        CheckKind::X => build_correction_circuit(total, &[], &round.correction_from_z),
    };
    execute_in_shot(&fix, device, noise, shot, t, rng);
}

/// Optional flip of the logical bit stored in `basis` plus independent
/// per-data-qubit X and Z error injection at rate `p`.
pub(crate) fn build_logical_flip_and_noise_circuit(
    lattice: &SurfaceCodeLattice,
    basis: CheckKind,
    logical_bit_in: bool,
    p: f64,
    rng: &mut impl Rng,
) -> Circuit {
    debug_assert!((0.0..=1.0).contains(&p), "p must be in [0,1]");
    let mut c = Circuit::new(lattice.total_qubits());
    if logical_bit_in {
        c = build_logical_flip_circuit(lattice, basis);
    }
    for q in 0..lattice.num_data {
        if rng.gen_bool(p) {
            c.x(q);
        }
        if rng.gen_bool(p) {
            c.z(q);
        }
    }
    c
}

/// Measures every data qubit in `basis`.
pub(crate) fn build_readout_circuit(lattice: &SurfaceCodeLattice, basis: CheckKind) -> Circuit {
    let mut c = Circuit::new(lattice.total_qubits());
    for q in 0..lattice.num_data {
        if basis == CheckKind::X {
            c.h(q);
        }
        c.measure(q);
    }
    c
}

/// Values of the `basis` checks implied by a readout of the data qubits.
fn readout_syndrome(
    lattice: &SurfaceCodeLattice,
    basis: CheckKind,
    bits: &[bool],
) -> HashMap<usize, bool> {
    lattice
        .checks
        .iter()
        .filter(|c| c.kind == basis)
        .map(|c| (c.ancilla, parity(bits, &c.data_qubits)))
        .collect()
}

fn readout_bits(lattice: &SurfaceCodeLattice, outcomes: &HashMap<usize, u8>) -> Vec<bool> {
    (0..lattice.num_data).map(|q| outcomes[&q] == 1).collect()
}

fn parity(bits: &[bool], qubits: &[usize]) -> bool {
    qubits.iter().fold(false, |acc, &q| acc ^ bits[q])
}

fn flip(bits: &mut [bool], qubits: &[usize]) {
    for &q in qubits {
        bits[q] ^= true;
    }
}

fn logical_support(lattice: &SurfaceCodeLattice, basis: CheckKind) -> &[usize] {
    match basis {
        CheckKind::Z => &lattice.logical_z,
        CheckKind::X => &lattice.logical_x,
    }
}

/// Logical bit from a Z-basis readout of data qubits whose correction has
/// already been applied: decodes what the readout says is left over.
pub(crate) fn decode_corrected_readout(
    ctx: &SurfaceCodeContext,
    outcomes: &HashMap<usize, u8>,
    p: f64,
    decoder: DecoderChoice,
) -> bool {
    let mut bits = readout_bits(&ctx.lattice, outcomes);
    let left_over = decode_correction(
        &ctx.z_graph,
        &ctx.z_map,
        &ctx.z_node_to_ancilla,
        &ctx.z_check_matrix,
        &ctx.z_check_order,
        &readout_syndrome(&ctx.lattice, CheckKind::Z, &bits),
        p,
        decoder,
    );
    flip(&mut bits, &left_over);
    parity(&bits, &ctx.lattice.logical_z)
}

/// Logical bit from the syndrome history and a readout of every data qubit,
/// taken after `applied` was applied as the correction for that history.
///
/// The readout gives each `basis` check one last value. If those agree with the
/// last syndrome round, `applied` stands. If not, something was misread or went
/// wrong in between, and the history is decoded again with the readout as its
/// final round, so that no single misread bit flips the logical one. Also
/// returns whether it was decoded again.
#[allow(clippy::too_many_arguments)]
fn decode_readout(
    lattice: &SurfaceCodeLattice,
    basis: CheckKind,
    mut history: SyndromeTimeline,
    applied: &[usize],
    outcomes: &HashMap<usize, u8>,
    decoder: DecoderChoice,
    rates: AssumedRates,
) -> (bool, bool) {
    let mut bits = readout_bits(lattice, outcomes);
    // Back to the frame the syndrome rounds were measured in.
    flip(&mut bits, applied);
    let last = readout_syndrome(lattice, basis, &bits);
    let decode_again = history.rounds().last() != Some(&last);
    if !decode_again {
        flip(&mut bits, applied);
    } else {
        history.push_round(last);
        let (correction, _) =
            decode_space_time(lattice, basis, &history, decoder, rates, true);
        flip(&mut bits, &correction);
    }
    (parity(&bits, logical_support(lattice, basis)), decode_again)
}

/// Circuits that `prepare` runs.
fn prepare_circuits(basis: CheckKind) -> usize {
    if basis == CheckKind::X {
        3
    } else {
        2
    }
}

/// Error rates that the space-time decoder assumes for one kind of check.
#[derive(Debug, Clone, Copy)]
struct AssumedRates {
    /// Per round, that a data qubit flips.
    data: f64,
    /// That a check is misread.
    check: f64,
}

/// The rates for the `kind` checks in one round of data errors at rate `p` followed by a syndrome
/// measurement on noisy hardware.
fn assumed_rates(
    lattice: &SurfaceCodeLattice,
    kind: CheckKind,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    p: f64,
) -> AssumedRates {
    if noise.is_noop() {
        return AssumedRates { data: p, check: 0.0 };
    }
    let circuit = build_syndrome_circuit(lattice).starting_round(1);
    // Z checks find bit flips of the data, X checks phase flips.
    let seen = |f: &FlipRates| match kind {
        CheckKind::Z => f.bit,
        CheckKind::X => f.phase,
    };
    let checks: Vec<&Check> = lattice.checks.iter().filter(|c| c.kind == kind).collect();
    // For each data qubit, its rate when a check of this kind last looked at it.
    let mut last_look: Vec<Option<f64>> = vec![None; lattice.num_data];
    let mut between_looks = 0.0;
    let flips = estimate_flip_rates_at_gates(&circuit, device, noise, |qubits, rates| {
        if !checks.iter().any(|c| qubits.contains(&c.ancilla)) {
            return;
        }
        for &q in qubits.iter().filter(|&&q| q < lattice.num_data) {
            let now = seen(&rates[q]);
            if let Some(before) = last_look[q].replace(now) {
                between_looks += now - before;
            }
        }
    });
    let hardware = flips.iter().take(lattice.num_data).map(seen).sum::<f64>() / lattice.num_data as f64;
    // The checks themselves are always read in the Z basis. A flip between the two looks at a data
    // qubit is missed by the first check, which is as if that check was misread.
    let misreads = checks.iter().map(|c| flips[c.ancilla].bit).sum::<f64>() + between_looks;
    AssumedRates {
        data: p + hardware - 2.0 * p * hardware,
        check: (misreads / checks.len().max(1) as f64).min(0.5),
    }
}

pub fn run_surface_code_trial(
    ctx: &SurfaceCodeContext,
    p: f64,
    decoder: DecoderChoice,
    rng: &mut impl Rng,
) -> SurfaceTrialResult {
    let noise = NoiseConfig::default();
    run_surface_code_trial_with_noise(ctx, p, decoder, &ctx.device, &noise, rng)
}

/// `run_surface_code_trial_in_basis` for a Z-basis logical bit. Z errors on
/// the data do not affect it.
pub fn run_surface_code_trial_with_noise(
    ctx: &SurfaceCodeContext,
    p: f64,
    decoder: DecoderChoice,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    rng: &mut impl Rng,
) -> SurfaceTrialResult {
    run_surface_code_trial_in_basis(ctx, CheckKind::Z, p, decoder, device, noise, rng)
}

/// One single-round trial of a logical bit stored in `basis`: state-prep
/// (collapse |0...0> or |+...+> into the code space), optional logical flip,
/// independent per-data-qubit X and Z error injection at rate `p`, one syndrome
/// round, decode+correct, then a readout of every data qubit in `basis`, decoded
/// together with the syndrome -- each phase a `Circuit` scheduled and replayed
/// onto the tableau via `execute_in_shot`, so `device`/`noise` apply throughout.
///
/// A Z-basis bit is flipped only by X errors and an X-basis bit only by Z
/// errors, so each basis shows one half of the noise.
pub fn run_surface_code_trial_in_basis(
    ctx: &SurfaceCodeContext,
    basis: CheckKind,
    p: f64,
    decoder: DecoderChoice,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    rng: &mut impl Rng,
) -> SurfaceTrialResult {
    assert!((0.0..=1.0).contains(&p), "p must be in [0,1]");
    assert!(
        ctx.lattice.num_data > 0,
        "lattice must have at least one data qubit"
    );

    let mut t = StabilizerTableau::new(ctx.lattice.total_qubits());
    let mut shot = ShotState::for_trial(ctx.lattice.total_qubits(), prepare_circuits(basis) + 4);
    prepare(&mut t, ctx, basis, device, noise, &mut shot, p, decoder, rng);

    let logical_bit_in = rng.gen_bool(0.5);
    let noise_circuit =
        build_logical_flip_and_noise_circuit(&ctx.lattice, basis, logical_bit_in, p, rng);
    execute_in_shot(&noise_circuit, device, noise, &mut shot, &mut t, rng);

    let round = measure_and_decode(&mut t, ctx, device, noise, &mut shot, 1, p, decoder, rng);
    let correction_circuit = build_correction_circuit(
        ctx.lattice.total_qubits(),
        &round.correction_from_x,
        &round.correction_from_z,
    );
    execute_in_shot(&correction_circuit, device, noise, &mut shot, &mut t, rng);

    let readout_outcomes = last_outcomes(&execute_in_shot(
        &build_readout_circuit(&ctx.lattice, basis),
        device,
        noise,
        &mut shot,
        &mut t,
        rng,
    ));
    let (syndrome, applied) = match basis {
        CheckKind::X => (round.x_syndrome, &round.correction_from_x),
        CheckKind::Z => (round.z_syndrome, &round.correction_from_z),
    };
    let mut history = SyndromeTimeline::new();
    history.push_round(syndrome);
    let (logical_bit_out, decoded_again) = decode_readout(
        &ctx.lattice,
        basis,
        history,
        applied,
        &readout_outcomes,
        decoder,
        assumed_rates(&ctx.lattice, basis, device, noise, p),
    );
    shot.assert_complete();

    let result = SurfaceTrialResult {
        distance: ctx.lattice.distance,
        logical_bit_in,
        logical_bit_out,
        num_x_defects: round.x_defects.len(),
        num_z_defects: round.z_defects.len(),
        rounds: 1,
        num_measurement_blips: 0,
        x_defect_history: vec![round.x_defects],
        z_defect_history: vec![round.z_defects],
        x_matched_pairs: round.x_pairs,
        z_matched_pairs: round.z_pairs,
        union_find_fallback: round.union_find_fallback
            || (decoded_again && decoder == DecoderChoice::BeliefPropagation),
    };
    debug_assert!(
        result.num_x_defects <= ctx.x_check_order.len(),
        "more X-defects than X-checks exist"
    );
    debug_assert!(
        result.num_z_defects <= ctx.z_check_order.len(),
        "more Z-defects than Z-checks exist"
    );
    result
}

fn build_data_noise_circuit(lattice: &SurfaceCodeLattice, p: f64, rng: &mut impl Rng) -> Circuit {
    debug_assert!((0.0..=1.0).contains(&p), "p must be in [0,1]");
    let mut c = Circuit::new(lattice.total_qubits());
    for q in 0..lattice.num_data {
        if rng.gen_bool(p) {
            c.x(q);
        }
        if rng.gen_bool(p) {
            c.z(q);
        }
    }
    c
}

/// The logical operator that flips a bit stored in `basis`.
fn build_logical_flip_circuit(lattice: &SurfaceCodeLattice, basis: CheckKind) -> Circuit {
    let mut c = Circuit::new(lattice.total_qubits());
    match basis {
        CheckKind::Z => lattice.logical_x.iter().for_each(|&q| {
            c.x(q);
        }),
        CheckKind::X => lattice.logical_z.iter().for_each(|&q| {
            c.z(q);
        }),
    }
    c
}

pub fn run_surface_code_trial_multiround(
    ctx: &SurfaceCodeContext,
    p: f64,
    decoder: DecoderChoice,
    rounds: usize,
    rng: &mut impl Rng,
) -> SurfaceTrialResult {
    let noise = NoiseConfig::default();
    run_surface_code_trial_multiround_with_noise(ctx, p, decoder, rounds, &ctx.device, &noise, rng)
}

/// Decodes a multi-round `SyndromeTimeline` for one check type using
/// `SurfaceCodeLattice::space_time_decoding_graph`. `BeliefPropagation` falls
/// back to `UnionFind` on this space-time graph. Temporal-only matches (the
/// same ancilla across two rounds) are omitted from the returned ancilla pairs.
/// `ends_in_readout` says that the last round was computed from a readout of the
/// data qubits, where a data edge stands for a misread bit.
fn decode_space_time(
    lattice: &SurfaceCodeLattice,
    kind: CheckKind,
    timeline: &SyndromeTimeline,
    decoder: DecoderChoice,
    rates: AssumedRates,
    ends_in_readout: bool,
) -> (Vec<usize>, Vec<(usize, Option<usize>)>) {
    let AssumedRates { data: p_data, check: p_meas } = rates;
    let rounds = timeline.num_rounds();
    let (graph, node_map) = if p_data > 0.0 || p_meas > 0.0 {
        let w_data = log_likelihood_weight(p_data.max(1e-6));
        let w_meas = log_likelihood_weight(p_meas.max(1e-6));
        let w_last = if ends_in_readout { w_meas } else { w_data };
        lattice.build_space_time_graph(kind, rounds, w_data, w_meas, w_last)
    } else {
        lattice.space_time_decoding_graph(kind, rounds)
    };
    let node_to_round_ancilla: HashMap<usize, (usize, usize)> =
        node_map.iter().map(|(&k, &v)| (v, k)).collect();

    let events = timeline.detection_events();
    let mut defects: Vec<usize> = Vec::new();
    for (round, ev) in events.iter().enumerate() {
        for (&anc, &fired) in ev {
            if fired {
                defects.push(node_map[&(round, anc)]);
            }
        }
    }
    defects.sort_unstable();

    let (correction, pairs): (Vec<usize>, Vec<MatchedPair>) = match decoder {
        DecoderChoice::Mwpm => graph.mwpm_decode_with_pairs(&defects),
        DecoderChoice::UnionFind | DecoderChoice::BeliefPropagation => {
            graph.union_find_decode_with_pairs(&defects)
        }
    };

    let ancilla_pairs = pairs
        .into_iter()
        .filter_map(|p| {
            let (round_a, anc_a) = node_to_round_ancilla[&p.a];
            match p.b {
                None => Some((anc_a, None)),
                Some(b) => {
                    let (round_b, anc_b) = node_to_round_ancilla[&b];
                    (round_a == round_b).then_some((anc_a, Some(anc_b)))
                }
            }
        })
        .collect();
    (correction, ancilla_pairs)
}

/// `run_surface_code_trial_multiround_in_basis` for a Z-basis logical bit. Z
/// errors on the data do not affect it.
pub fn run_surface_code_trial_multiround_with_noise(
    ctx: &SurfaceCodeContext,
    p: f64,
    decoder: DecoderChoice,
    rounds: usize,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    rng: &mut impl Rng,
) -> SurfaceTrialResult {
    run_surface_code_trial_multiround_in_basis(
        ctx,
        CheckKind::Z,
        p,
        decoder,
        rounds,
        device,
        noise,
        rng,
    )
}

/// Repeated-round variant of `run_surface_code_trial_in_basis`: `rounds` cycles of
/// data-qubit noise followed by a syndrome measurement, each round's raw
/// syndrome recorded into a `SyndromeTimeline` (one per check type).
/// Decoding runs the *whole* timeline through `decode_space_time`'s
/// space-time matching graph, not just the final round's raw syndrome;
/// `num_measurement_blips` reports the timeline's own blip count (via
/// `likely_measurement_errors`) for diagnostics/visualization alongside
/// whatever the space-time decoder concluded.
#[allow(clippy::too_many_arguments)]
pub fn run_surface_code_trial_multiround_in_basis(
    ctx: &SurfaceCodeContext,
    basis: CheckKind,
    p: f64,
    decoder: DecoderChoice,
    rounds: usize,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    rng: &mut impl Rng,
) -> SurfaceTrialResult {
    assert!(rounds >= 1, "rounds must be >= 1");
    assert!((0.0..=1.0).contains(&p), "p must be in [0,1]");
    assert!(
        ctx.lattice.num_data > 0,
        "lattice must have at least one data qubit"
    );

    let mut t = StabilizerTableau::new(ctx.lattice.total_qubits());
    // The flip, two circuits per round, the correction and the readout.
    let circuits = prepare_circuits(basis) + 3 + 2 * rounds;
    let mut shot = ShotState::for_trial(ctx.lattice.total_qubits(), circuits);
    prepare(&mut t, ctx, basis, device, noise, &mut shot, p, decoder, rng);

    let logical_bit_in = rng.gen_bool(0.5);
    let logical_flip = if logical_bit_in {
        build_logical_flip_circuit(&ctx.lattice, basis)
    } else {
        Circuit::new(ctx.lattice.total_qubits())
    };
    execute_in_shot(&logical_flip, device, noise, &mut shot, &mut t, rng);

    let mut x_timeline = SyndromeTimeline::new();
    let mut z_timeline = SyndromeTimeline::new();
    for round in 1..=rounds {
        let noise_circuit = build_data_noise_circuit(&ctx.lattice, p, rng);
        execute_in_shot(&noise_circuit, device, noise, &mut shot, &mut t, rng);

        let outcomes = last_outcomes(&execute_in_shot(
            &build_syndrome_circuit(&ctx.lattice).starting_round(round),
            device,
            noise,
            &mut shot,
            &mut t,
            rng,
        ));
        x_timeline.push_round(syndrome_from_outcomes(
            &ctx.lattice,
            CheckKind::X,
            &outcomes,
        ));
        z_timeline.push_round(syndrome_from_outcomes(
            &ctx.lattice,
            CheckKind::Z,
            &outcomes,
        ));
    }

    let x_defect_history: Vec<Vec<usize>> = x_timeline.rounds().iter().map(fired_ancillas).collect();
    let z_defect_history: Vec<Vec<usize>> = z_timeline.rounds().iter().map(fired_ancillas).collect();
    let num_x_defects = x_defect_history[rounds - 1].len();
    let num_z_defects = z_defect_history[rounds - 1].len();
    let num_measurement_blips =
        x_timeline.likely_measurement_errors().len() + z_timeline.likely_measurement_errors().len();

    let [x_rates, z_rates] =
        [CheckKind::X, CheckKind::Z].map(|kind| assumed_rates(&ctx.lattice, kind, device, noise, p));
    let (correction_from_x, x_matched_pairs) =
        decode_space_time(&ctx.lattice, CheckKind::X, &x_timeline, decoder, x_rates, false);
    let (correction_from_z, z_matched_pairs) =
        decode_space_time(&ctx.lattice, CheckKind::Z, &z_timeline, decoder, z_rates, false);
    let correction_circuit = build_correction_circuit(
        ctx.lattice.total_qubits(),
        &correction_from_x,
        &correction_from_z,
    );
    execute_in_shot(&correction_circuit, device, noise, &mut shot, &mut t, rng);

    let readout_outcomes = last_outcomes(&execute_in_shot(
        &build_readout_circuit(&ctx.lattice, basis),
        device,
        noise,
        &mut shot,
        &mut t,
        rng,
    ));
    let (history, applied, rates) = match basis {
        CheckKind::X => (x_timeline, &correction_from_x, x_rates),
        CheckKind::Z => (z_timeline, &correction_from_z, z_rates),
    };
    let (logical_bit_out, _) = decode_readout(
        &ctx.lattice,
        basis,
        history,
        applied,
        &readout_outcomes,
        decoder,
        rates,
    );
    shot.assert_complete();

    SurfaceTrialResult {
        distance: ctx.lattice.distance,
        logical_bit_in,
        logical_bit_out,
        num_x_defects,
        num_z_defects,
        rounds,
        num_measurement_blips,
        x_defect_history,
        z_defect_history,
        x_matched_pairs,
        z_matched_pairs,
        union_find_fallback: decoder == DecoderChoice::BeliefPropagation,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    const NO_RATES: AssumedRates = AssumedRates { data: 0.0, check: 0.0 };

    #[test]
    fn distance_3_lattice_has_expected_qubit_counts() {
        let lattice = SurfaceCodeLattice::new(3);
        assert_eq!(lattice.num_data, 9);
        assert_eq!(lattice.num_ancilla, 8);
        let x_checks = lattice
            .checks
            .iter()
            .filter(|c| c.kind == CheckKind::X)
            .count();
        let z_checks = lattice
            .checks
            .iter()
            .filter(|c| c.kind == CheckKind::Z)
            .count();
        assert_eq!(x_checks, 4);
        assert_eq!(z_checks, 4);
        assert_eq!(lattice.logical_x.len(), 3);
        assert_eq!(lattice.logical_z.len(), 3);
    }

    #[test]
    fn space_time_decoder_treats_a_pure_blip_as_no_correction() {
        let lattice = SurfaceCodeLattice::new(3);
        let anc = lattice
            .checks
            .iter()
            .find(|c| c.kind == CheckKind::X)
            .unwrap()
            .ancilla;

        let mut timeline = SyndromeTimeline::new();
        timeline.push_round(HashMap::from([(anc, false)]));
        timeline.push_round(HashMap::from([(anc, true)])); // blip fires
        timeline.push_round(HashMap::from([(anc, false)])); // reverts next round
        timeline.push_round(HashMap::from([(anc, false)]));

        let (correction, _pairs) =
            decode_space_time(&lattice, CheckKind::X, &timeline, DecoderChoice::Mwpm, NO_RATES, false);
        assert!(
            correction.is_empty(),
            "a pure measurement blip should resolve to no data correction, got {correction:?}"
        );
    }

    #[test]
    fn space_time_decoder_still_corrects_a_persistent_defect() {
        let lattice = SurfaceCodeLattice::new(3);
        let anc = lattice
            .checks
            .iter()
            .find(|c| c.kind == CheckKind::X)
            .unwrap()
            .ancilla;

        let mut timeline = SyndromeTimeline::new();
        timeline.push_round(HashMap::from([(anc, false)]));
        timeline.push_round(HashMap::from([(anc, true)])); // a real error hits, and never reverts
        timeline.push_round(HashMap::from([(anc, true)]));
        timeline.push_round(HashMap::from([(anc, true)]));

        let (correction, _pairs) =
            decode_space_time(&lattice, CheckKind::X, &timeline, DecoderChoice::Mwpm, NO_RATES, false);
        assert!(
            !correction.is_empty(),
            "a persistent defect must still produce a data correction"
        );
    }

    #[test]
    fn space_time_decoder_agrees_with_union_find() {
        let lattice = SurfaceCodeLattice::new(3);
        let anc = lattice
            .checks
            .iter()
            .find(|c| c.kind == CheckKind::X)
            .unwrap()
            .ancilla;
        let mut timeline = SyndromeTimeline::new();
        timeline.push_round(HashMap::from([(anc, false)]));
        timeline.push_round(HashMap::from([(anc, true)]));
        timeline.push_round(HashMap::from([(anc, true)]));

        let (mwpm_correction, _) =
            decode_space_time(&lattice, CheckKind::X, &timeline, DecoderChoice::Mwpm, NO_RATES, false);
        let (uf_correction, _) =
            decode_space_time(&lattice, CheckKind::X, &timeline, DecoderChoice::UnionFind, NO_RATES, false);
        assert_eq!(mwpm_correction.len(), uf_correction.len());
    }

    #[test]
    fn distance_5_lattice_matches_dsquared_minus_one() {
        let lattice = SurfaceCodeLattice::new(5);
        assert_eq!(lattice.num_data, 25);
        assert_eq!(lattice.num_ancilla, 24);
    }

    fn measure_decode_and_correct(
        t: &mut StabilizerTableau,
        ctx: &SurfaceCodeContext,
        device: &DeviceProfile,
        noise: &NoiseConfig,
        rng: &mut StdRng,
    ) -> SyndromeRoundOutcome {
        let shot = &mut ShotState::new(ctx.lattice.total_qubits());
        let round = measure_and_decode(t, ctx, device, noise, shot, 1, 0.0, DecoderChoice::Mwpm, rng);
        let fix = build_correction_circuit(
            ctx.lattice.total_qubits(),
            &round.correction_from_x,
            &round.correction_from_z,
        );
        execute_in_shot(&fix, device, noise, shot, t, rng);
        round
    }

    /// Ensures ancillas reset between consecutive syndrome rounds so stale
    /// measurement outcomes do not contaminate the next round.
    #[test]
    fn second_round_syndrome_is_not_contaminated_by_the_first() {
        let ctx = SurfaceCodeContext::new(3);
        let device = crate::default_device(ctx.lattice.total_qubits());
        let noise = NoiseConfig::default();
        for seed in 0..20 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut t = StabilizerTableau::new(ctx.lattice.total_qubits());
            measure_decode_and_correct(&mut t, &ctx, &device, &noise, &mut rng);
            let round2 = measure_decode_and_correct(&mut t, &ctx, &device, &noise, &mut rng);
            assert!(
                round2.x_defects.is_empty(),
                "seed={seed}: x_defects={:?}",
                round2.x_defects
            );
            assert!(
                round2.z_defects.is_empty(),
                "seed={seed}: z_defects={:?}",
                round2.z_defects
            );
        }
    }

    pub(super) fn run_trials(
        distance: usize,
        p: f64,
        trials: usize,
        decoder: DecoderChoice,
        seed: u64,
    ) -> f64 {
        let ctx = SurfaceCodeContext::new(distance);
        let mut rng = StdRng::seed_from_u64(seed);
        let failures = (0..trials)
            .filter(|_| run_surface_code_trial(&ctx, p, decoder, &mut rng).logical_error())
            .count();
        failures as f64 / trials as f64
    }

    #[test]
    fn no_noise_never_fails_distance_2() {
        let rate = run_trials(2, 0.0, 100, DecoderChoice::Mwpm, 100);
        assert_eq!(rate, 0.0);
    }

    #[test]
    fn no_noise_never_fails_distance_3() {
        let rate = run_trials(3, 0.0, 200, DecoderChoice::UnionFind, 101);
        assert_eq!(rate, 0.0);
    }

    #[test]
    fn no_noise_never_fails_distance_5() {
        let rate = run_trials(5, 0.0, 100, DecoderChoice::UnionFind, 102);
        assert_eq!(rate, 0.0);
    }

    #[test]
    fn union_find_and_mwpm_agree_on_small_distance_low_noise() {
        let uf_rate = run_trials(3, 0.05, 3000, DecoderChoice::UnionFind, 103);
        let mwpm_rate = run_trials(3, 0.05, 3000, DecoderChoice::Mwpm, 103);
        assert!(
            (uf_rate - mwpm_rate).abs() < 0.05,
            "uf={uf_rate}, mwpm={mwpm_rate}"
        );
    }

    #[test]
    fn no_noise_never_fails_with_belief_propagation() {
        let rate = run_trials(3, 0.0, 200, DecoderChoice::BeliefPropagation, 107);
        assert_eq!(rate, 0.0);
    }

    #[test]
    fn trials_report_when_union_find_stands_in_for_belief_propagation() {
        let ctx = SurfaceCodeContext::new(3);
        let mut rng = StdRng::seed_from_u64(109);
        let mut fallbacks = [0; 3];
        for _ in 0..200 {
            for (i, decoder) in DECODERS.into_iter().enumerate() {
                let one = run_surface_code_trial(&ctx, 0.08, decoder, &mut rng);
                fallbacks[i] += usize::from(one.union_find_fallback);
                let many = run_surface_code_trial_multiround(&ctx, 0.0, decoder, 2, &mut rng);
                assert_eq!(many.union_find_fallback, decoder == DecoderChoice::BeliefPropagation);
            }
        }
        assert!(fallbacks[..2] == [0, 0] && (1..200).contains(&fallbacks[2]), "{fallbacks:?}");
        let quiet = run_surface_code_trial(&ctx, 0.0, DecoderChoice::BeliefPropagation, &mut rng);
        assert!(!quiet.union_find_fallback);
    }

    #[test]
    fn belief_propagation_stays_roughly_bounded_at_low_noise() {
        let rate = run_trials(3, 0.02, 2000, DecoderChoice::BeliefPropagation, 108);
        assert!(
            rate < 0.5,
            "belief-propagation logical error rate implausibly high: {rate}"
        );
    }

    #[test]
    fn higher_distance_suppresses_logical_error_more_at_low_p_exact_decoder() {
        // Uses the exact MWPM decoder specifically: this is the test that
        // actually validates the lattice/encoding/syndrome/correction
        // pipeline is correct (below-threshold, higher distance must help).
        let p = 0.02;
        let rate_d3 = run_trials(3, p, 6000, DecoderChoice::Mwpm, 104);
        let rate_d5 = run_trials(5, p, 6000, DecoderChoice::Mwpm, 105);
        assert!(
            rate_d5 < rate_d3,
            "expected higher distance to help below threshold: d3={rate_d3}, d5={rate_d5}"
        );
    }

    #[test]
    fn union_find_never_panics_and_stays_roughly_bounded() {
        let rate = run_trials(5, 0.01, 500, DecoderChoice::UnionFind, 106);
        assert!(
            rate < 0.5,
            "union-find logical error rate implausibly high: {rate}"
        );
    }

    #[test]
    fn multiround_no_noise_never_fails() {
        let ctx = SurfaceCodeContext::new(3);
        let mut rng = StdRng::seed_from_u64(201);
        for _ in 0..100 {
            let r = run_surface_code_trial_multiround(&ctx, 0.0, DecoderChoice::Mwpm, 4, &mut rng);
            assert!(!r.logical_error());
            assert_eq!(r.rounds, 4);
            assert_eq!(r.num_measurement_blips, 0);
        }
    }

    #[test]
    fn multiround_stays_bounded_at_low_noise() {
        let ctx = SurfaceCodeContext::new(3);
        let mut rng = StdRng::seed_from_u64(202);
        let trials = 2000;
        let failures = (0..trials)
            .filter(|_| {
                run_surface_code_trial_multiround(&ctx, 0.01, DecoderChoice::Mwpm, 5, &mut rng)
                    .logical_error()
            })
            .count();
        let rate = failures as f64 / trials as f64;
        assert!(
            rate < 0.5,
            "multi-round logical error rate implausibly high: {rate}"
        );
    }

    const BASES: [CheckKind; 2] = [CheckKind::X, CheckKind::Z];
    const DECODERS: [DecoderChoice; 3] = [
        DecoderChoice::Mwpm,
        DecoderChoice::UnionFind,
        DecoderChoice::BeliefPropagation,
    ];

    /// Runs `decode_readout` for a noiseless `0` whose only faults are the
    /// misread `checks` (positions among the `basis` checks) and data `bits`.
    fn logical_flip_from_misreads(
        ctx: &SurfaceCodeContext,
        basis: CheckKind,
        decoder: DecoderChoice,
        checks: &[usize],
        bits: &[usize],
    ) -> bool {
        let (graph, map, nodes, matrix, order) = match basis {
            CheckKind::X => (&ctx.x_graph, &ctx.x_map, &ctx.x_node_to_ancilla, &ctx.x_check_matrix, &ctx.x_check_order),
            CheckKind::Z => (&ctx.z_graph, &ctx.z_map, &ctx.z_node_to_ancilla, &ctx.z_check_matrix, &ctx.z_check_order),
        };
        let syndrome: HashMap<usize, bool> =
            order.iter().enumerate().map(|(i, &anc)| (anc, checks.contains(&i))).collect();
        let applied = decode_correction(graph, map, nodes, matrix, order, &syndrome, 0.01, decoder);
        let mut read = vec![false; ctx.lattice.num_data];
        flip(&mut read, &applied);
        flip(&mut read, bits);
        let outcomes = read.iter().enumerate().map(|(q, &b)| (q, u8::from(b))).collect();
        let mut history = SyndromeTimeline::new();
        history.push_round(syndrome);
        decode_readout(&ctx.lattice, basis, history, &applied, &outcomes, decoder, AssumedRates { data: 0.01, check: 0.01 }).0
    }

    #[test]
    fn a_single_misread_never_flips_the_logical_bit() {
        for d in [3, 5] {
            let ctx = SurfaceCodeContext::new(d);
            for basis in BASES {
                for decoder in DECODERS {
                    for q in 0..ctx.lattice.num_data {
                        assert!(!logical_flip_from_misreads(&ctx, basis, decoder, &[], &[q]), "d{d} {basis:?} {decoder:?} data {q}");
                    }
                    for c in 0..ctx.x_check_order.len() {
                        assert!(!logical_flip_from_misreads(&ctx, basis, decoder, &[c], &[]), "d{d} {basis:?} {decoder:?} check {c}");
                    }
                }
            }
        }
    }

    #[test]
    fn distance_5_survives_any_two_misreads() {
        let ctx = SurfaceCodeContext::new(5);
        for basis in BASES {
            for c in 0..ctx.x_check_order.len() {
                for q in 0..ctx.lattice.num_data {
                    assert!(!logical_flip_from_misreads(&ctx, basis, DecoderChoice::Mwpm, &[c], &[q]));
                }
                for other in 0..c {
                    assert!(!logical_flip_from_misreads(&ctx, basis, DecoderChoice::Mwpm, &[c, other], &[]));
                }
            }
            for q in 0..ctx.lattice.num_data {
                for other in 0..q {
                    assert!(!logical_flip_from_misreads(&ctx, basis, DecoderChoice::Mwpm, &[], &[q, other]));
                }
            }
        }
    }

    fn noisy_rate(
        distance: usize,
        basis: CheckKind,
        rounds: Option<usize>,
        noise: &NoiseConfig,
        p: f64,
        trials: usize,
    ) -> f64 {
        let ctx = SurfaceCodeContext::new(distance);
        let mut device = ctx.device.clone();
        device.measurement_fidelity = 0.98;
        let mut rng = StdRng::seed_from_u64(77);
        let mwpm = DecoderChoice::Mwpm;
        let failures = (0..trials)
            .filter(|_| {
                match rounds {
                    None => run_surface_code_trial_in_basis(&ctx, basis, p, mwpm, &device, noise, &mut rng),
                    Some(r) => run_surface_code_trial_multiround_in_basis(&ctx, basis, p, mwpm, r, &device, noise, &mut rng),
                }
                .logical_error()
            })
            .count();
        failures as f64 / trials as f64
    }

    #[test]
    fn distance_suppresses_readout_errors() {
        let noise = NoiseConfig { readout_errors: true, ..NoiseConfig::default() };
        for (basis, rounds) in [(CheckKind::X, None), (CheckKind::Z, None), (CheckKind::Z, Some(3))] {
            let d3 = noisy_rate(3, basis, rounds, &noise, 0.0, 4000);
            let d5 = noisy_rate(5, basis, rounds, &noise, 0.0, 4000);
            // One misread in three data qubits alone would give about 0.06.
            assert!(d3 < 0.02 && d5 < d3, "{basis:?} {rounds:?}: d3={d3} d5={d5}");
        }
    }

    #[test]
    fn z_errors_show_up_in_the_x_basis_only() {
        // Coherent errors are Z only, pulse errors X only (but follow the
        // Hadamards of an X-basis trial, which makes them visible there too).
        let z_only = NoiseConfig { coherent_over_rotation_rad: 0.5, ..NoiseConfig::default() };
        let x_only = NoiseConfig { pulse_jitter_scale: 10.0, ..NoiseConfig::default() };
        for rounds in [None, Some(2)] {
            assert_eq!(noisy_rate(3, CheckKind::Z, rounds, &z_only, 0.0, 300), 0.0);
            assert!(noisy_rate(3, CheckKind::X, rounds, &z_only, 0.0, 300) > 0.05);
            assert!(noisy_rate(3, CheckKind::Z, rounds, &x_only, 0.0, 300) > 0.02);
        }
        // The lattice and the injected X/Z noise are symmetric.
        let quiet = NoiseConfig::default();
        let (x, z) = (noisy_rate(3, CheckKind::X, None, &quiet, 0.05, 8000), noisy_rate(3, CheckKind::Z, None, &quiet, 0.05, 8000));
        assert!((x - z).abs() < 0.015 && x > 0.0, "x={x} z={z}");
        for basis in BASES {
            assert_eq!(noisy_rate(5, basis, Some(2), &quiet, 0.0, 50), 0.0);
        }
    }

    #[test]
    fn the_decoder_expects_misreads_only_where_they_happen() {
        let ctx = SurfaceCodeContext::new(3);
        let device = &ctx.device;
        let rates = |kind, noise: &NoiseConfig| {
            let r = assumed_rates(&ctx.lattice, kind, device, noise, 0.03);
            (r.data, r.check)
        };
        let readout = NoiseConfig { readout_errors: true, ..NoiseConfig::default() };
        let coherent = NoiseConfig { coherent_over_rotation_rad: 0.2, ..NoiseConfig::default() };
        for kind in BASES {
            assert_eq!(rates(kind, &NoiseConfig::default()), (0.03, 0.0));
            let (data, check) = rates(kind, &readout);
            assert_eq!(data, 0.03);
            assert!((check - (1.0 - device.measurement_fidelity)).abs() < 1e-12);
        }
        // Coherent errors are Z only.
        assert_eq!(rates(CheckKind::Z, &coherent), (0.03, 0.0));
        let (data, check) = rates(CheckKind::X, &coherent);
        assert!(data > 0.035 && check > 0.005, "{data} {check}");
        // Expecting misreads at rate p gives about 0.04 here.
        let quiet = NoiseConfig::default();
        let r = noisy_rate(3, CheckKind::Z, Some(4), &quiet, 0.02, 4000);
        assert!((0.015..0.03).contains(&r), "{r}");
    }

    #[test]
    fn hardware_noise_is_weighed_against_data_errors() {
        // Expecting misreads at rate p, as earlier versions did, gives 0.18 and 0.09 here.
        let idle = NoiseConfig { idle_decay: true, ..NoiseConfig::default() };
        let reset = NoiseConfig { reset_errors: true, ..NoiseConfig::default() };
        for (noise, limit) in [(&idle, 0.155), (&reset, 0.075)] {
            let r = noisy_rate(3, CheckKind::Z, Some(4), noise, 0.03, 4000);
            assert!(r < limit, "{r} {limit}");
        }
    }

    #[test]
    fn a_seed_fixes_the_whole_trial() {
        let ctx = SurfaceCodeContext::new(5);
        let run = |seed| {
            let mut rng = StdRng::seed_from_u64(seed);
            DECODERS.map(|decoder| {
                let one = run_surface_code_trial(&ctx, 0.12, decoder, &mut rng);
                let many = run_surface_code_trial_multiround(&ctx, 0.05, decoder, 3, &mut rng);
                format!("{one:?} {many:?}")
            })
        };
        for seed in 0..40 {
            assert_eq!(run(seed), run(seed), "seed {seed}");
        }
    }

    #[test]
    fn mwpm_runs_at_distance_7_and_9() {
        for d in [7, 9] {
            let ctx = SurfaceCodeContext::new(d);
            let mut rng = StdRng::seed_from_u64(5);
            for _ in 0..10 {
                let r = run_surface_code_trial(&ctx, 0.3, DecoderChoice::Mwpm, &mut rng);
                assert!(r.num_x_defects > 6);
            }
            run_surface_code_trial_multiround(&ctx, 0.05, DecoderChoice::Mwpm, 3, &mut rng);
        }
    }

    #[test]
    fn log_likelihood_weight_monotonic_and_bounded() {
        let w0 = log_likelihood_weight(0.0);
        let w01 = log_likelihood_weight(0.01);
        let w10 = log_likelihood_weight(0.1);
        let w50 = log_likelihood_weight(0.5);
        assert!(w0.is_finite() && w0 > w01);
        assert!(w01 > w10);
        assert!(w10 > w50);
        assert!((w50 - 0.0).abs() < 1e-12);
    }

    #[test]
    fn weighted_space_time_graph_prefers_temporal_match_when_meas_noisier_than_data() {
        let lattice = SurfaceCodeLattice::new(3);
        let x_checks: Vec<&Check> = lattice
            .checks
            .iter()
            .filter(|c| c.kind == CheckKind::X)
            .collect();
        let (c_a, c_b, q_shared) = x_checks
            .iter()
            .find_map(|ca| {
                if ca.data_qubits.len() != 2 {
                    return None;
                }
                x_checks.iter().find_map(|cb| {
                    if cb.ancilla == ca.ancilla || cb.data_qubits.len() != 4 {
                        return None;
                    }
                    let shared: Vec<usize> = ca
                        .data_qubits
                        .iter()
                        .filter(|q| cb.data_qubits.contains(q))
                        .copied()
                        .collect();
                    (shared.len() == 1)
                        .then(|| shared.first().copied().map(|q| (*ca, *cb, q)))
                        .flatten()
                })
            })
            .expect("d=3 rotated surface code has adjacent weight-2 and weight-4 X checks");

        let mut timeline = SyndromeTimeline::new();
        let make_round = |fired: &[usize]| {
            x_checks
                .iter()
                .map(|c| (c.ancilla, fired.contains(&c.ancilla)))
                .collect::<HashMap<_, _>>()
        };
        timeline.push_round(make_round(&[]));
        timeline.push_round(make_round(&[c_a.ancilla]));
        timeline.push_round(make_round(&[c_a.ancilla, c_b.ancilla]));

        let (corr_meas_noisy, _) =
            decode_space_time(&lattice, CheckKind::X, &timeline, DecoderChoice::Mwpm, AssumedRates { data: 1e-4, check: 0.4 }, false);
        assert_eq!(
            corr_meas_noisy,
            vec![q_shared],
            "high p_meas should prefer 1 temporal + 1 spatial edge through shared qubit"
        );

        let (corr_data_noisy, _) =
            decode_space_time(&lattice, CheckKind::X, &timeline, DecoderChoice::Mwpm, AssumedRates { data: 0.25, check: 1e-6 }, false);
        assert!(
            corr_data_noisy.len() == 2 && !corr_data_noisy.contains(&q_shared),
            "high p_data should prefer 2 spatial boundary edges, got {corr_data_noisy:?}"
        );
    }

    #[test]
    fn heterogeneous_qubit_weights_prefer_noisier_qubit_edge() {
        let lattice = SurfaceCodeLattice::new(3);
        let check = lattice
            .checks
            .iter()
            .find(|c| c.kind == CheckKind::X && c.data_qubits.len() == 2)
            .expect("distance-3 rotated surface code has a weight-2 boundary X check");
        let q_a = check.data_qubits[0];
        let q_b = check.data_qubits[1];
        let anc = check.ancilla;

        // First make q_a very noisy: direct 1-hop boundary match wins.
        let mut rates_a = vec![1e-4; lattice.num_data];
        rates_a[q_a] = 0.45;
        let (graph_a, map_a) = lattice.decoding_graph_with_qubit_rates(CheckKind::X, &rates_a);
        let corr_a = graph_a.mwpm_decode(&[map_a[&anc]]);
        assert_eq!(corr_a, vec![q_a]);

        // Now make q_b (and every other qubit except q_a) very noisy: the
        // multi-hop weighted path through q_b is far cheaper than q_a.
        let mut rates_b = vec![0.45; lattice.num_data];
        rates_b[q_a] = 1e-6;
        let (graph_b, map_b) = lattice.decoding_graph_with_qubit_rates(CheckKind::X, &rates_b);
        let corr_b = graph_b.mwpm_decode(&[map_b[&anc]]);
        assert!(
            !corr_b.contains(&q_a) && corr_b.contains(&q_b),
            "expected weighted decoder to avoid clean qubit {q_a} and route through noisy qubit {q_b}, got {corr_b:?}"
        );
    }
}
