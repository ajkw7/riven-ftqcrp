//! Rotated surface code: a distance-`d` CSS code on a rotated square lattice
//! with open (planar) boundaries, using d^2 data qubits and d^2-1 weight-4
//! (interior) and weight-2 (boundary) stabilizer checks split between X and Z.
//!
//! Data qubits sit on a d x d grid. Plaquette checks are kept as weight-4 in
//! the interior and weight-2 along matching boundaries (Z-type on top/bottom,
//! X-type on left/right), giving X_L along row 0 and Z_L along column 0.

use rand::Rng;
use riven_circuit::{execute_on_tableau, last_outcomes, Circuit, NoiseConfig};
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

    /// Builds the decoding graph for one check type: nodes are that type's
    /// checks (in `self.checks` order restricted to `kind`), edges connect
    /// diagonally-adjacent same-type checks (the two checks a single
    /// shared-corner data-qubit error flips together), and a virtual
    /// boundary node absorbs chains that reach a missing diagonal partner
    /// (either genuinely off the lattice, or dropped by the boundary
    /// coloring rule -- both cases mean "no second real check to pair
    /// with"). Returns the graph plus an ancilla-qubit-index -> graph-node
    /// map.
    pub fn decoding_graph(&self, kind: CheckKind) -> (DecodingGraph, HashMap<usize, usize>) {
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
                        graph.add_edge(i, j, 1.0, shared);
                    }
                } else {
                    // Missing diagonal partner (off-lattice or dropped by
                    // boundary coloring): add a boundary edge for the shared
                    // corner data qubit if present.
                    let shared_pos = (r + i32::from(dr > 0), cc + i32::from(dc > 0));
                    if let Some(&q) = self.data_index.get(&shared_pos) {
                        graph.add_boundary_edge(i, 1.0, vec![q]);
                    }
                }
            }
        }
        (graph, ancilla_to_node)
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
    pub fn space_time_decoding_graph(
        &self,
        kind: CheckKind,
        rounds: usize,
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
                            graph.add_edge(node_i, round * n + j, 1.0, shared);
                        }
                    } else {
                        let shared_pos = (r + i32::from(dr > 0), cc + i32::from(dc > 0));
                        if let Some(&q) = self.data_index.get(&shared_pos) {
                            graph.add_boundary_edge(node_i, 1.0, vec![q]);
                        }
                    }
                }
                if round + 1 < rounds {
                    graph.add_edge(node_i, (round + 1) * n + i, 1.0, Vec::new());
                }
            }
        }
        (graph, node_map)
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
/// - `Mwpm`: exact minimum-weight perfect matching (capped at 24 matching nodes).
/// - `UnionFind`: Delfosse-Nickerson cluster growth, scaling to arbitrary defect counts.
/// - `BeliefPropagation`: sum-product message passing over the check matrix
///   using the trial's physical error rate as prior, falling back to `UnionFind`
///   if BP does not converge.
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

/// Decodes `syndrome` and returns the correction qubits plus matched ancilla pairs.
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
) -> (Vec<usize>, Vec<(usize, Option<usize>)>) {
    let defects: Vec<usize> = syndrome
        .iter()
        .filter(|&(_, &triggered)| triggered)
        .map(|(anc, _)| ancilla_to_node[anc])
        .collect();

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
    (correction, ancilla_pairs)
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
    x_defects: Vec<usize>,
    z_defects: Vec<usize>,
    x_pairs: Vec<(usize, Option<usize>)>,
    z_pairs: Vec<(usize, Option<usize>)>,
}

/// Measures both syndromes, decodes each, and applies the resulting correction.
fn measure_decode_and_correct(
    t: &mut StabilizerTableau,
    ctx: &SurfaceCodeContext,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    p: f64,
    decoder: DecoderChoice,
    rng: &mut impl Rng,
) -> SyndromeRoundOutcome {
    let syndrome_circuit = build_syndrome_circuit(&ctx.lattice);
    let outcomes = last_outcomes(&execute_on_tableau(
        &syndrome_circuit,
        device,
        noise,
        t,
        rng,
    ));
    let x_syndrome = syndrome_from_outcomes(&ctx.lattice, CheckKind::X, &outcomes);
    let z_syndrome = syndrome_from_outcomes(&ctx.lattice, CheckKind::Z, &outcomes);
    let x_defects = fired_ancillas(&x_syndrome);
    let z_defects = fired_ancillas(&z_syndrome);

    let (correction_from_x, x_pairs) = decode_correction_with_pairs(
        &ctx.x_graph,
        &ctx.x_map,
        &ctx.x_node_to_ancilla,
        &ctx.x_check_matrix,
        &ctx.x_check_order,
        &x_syndrome,
        p,
        decoder,
    );
    let (correction_from_z, z_pairs) = decode_correction_with_pairs(
        &ctx.z_graph,
        &ctx.z_map,
        &ctx.z_node_to_ancilla,
        &ctx.z_check_matrix,
        &ctx.z_check_order,
        &z_syndrome,
        p,
        decoder,
    );
    let correction_circuit = build_correction_circuit(
        ctx.lattice.total_qubits(),
        &correction_from_x,
        &correction_from_z,
    );
    execute_on_tableau(&correction_circuit, device, noise, t, rng);

    SyndromeRoundOutcome {
        x_defects,
        z_defects,
        x_pairs,
        z_pairs,
    }
}

/// Optional logical-X encode plus independent per-data-qubit X and Z error
/// injection at rate `p`.
pub(crate) fn build_logical_x_and_noise_circuit(
    lattice: &SurfaceCodeLattice,
    logical_bit_in: bool,
    p: f64,
    rng: &mut impl Rng,
) -> Circuit {
    debug_assert!((0.0..=1.0).contains(&p), "p must be in [0,1]");
    let mut c = Circuit::new(lattice.total_qubits());
    if logical_bit_in {
        for &q in &lattice.logical_x {
            c.x(q);
        }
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

pub(crate) fn build_logical_z_readout_circuit(lattice: &SurfaceCodeLattice) -> Circuit {
    let mut c = Circuit::new(lattice.total_qubits());
    for &q in &lattice.logical_z {
        c.measure(q);
    }
    c
}

/// Transversal Z-basis measurement of the logical-Z column; the parity of
/// the outcomes is the logical bit.
pub(crate) fn decode_logical_z(
    lattice: &SurfaceCodeLattice,
    outcomes: &HashMap<usize, u8>,
) -> bool {
    let mut parity = 0u32;
    for &q in &lattice.logical_z {
        parity += u32::from(outcomes[&q]);
    }
    parity % 2 == 1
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

/// One single-round trial: noiseless state-prep (measure+correct both
/// syndromes once to collapse |0...0> into the stabilizer ground state),
/// optional logical-X encode, independent per-data-qubit X and Z error
/// injection at rate `p`, one syndrome round, decode+correct, then a
/// transversal Z-basis logical readout via the logical-Z column parity --
/// each phase a `Circuit` scheduled and replayed onto the tableau via
/// `execute_on_tableau`, so `device`/`noise` apply throughout.
pub fn run_surface_code_trial_with_noise(
    ctx: &SurfaceCodeContext,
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
    measure_decode_and_correct(&mut t, ctx, device, noise, p, decoder, rng);

    let logical_bit_in = rng.gen_bool(0.5);
    let noise_circuit = build_logical_x_and_noise_circuit(&ctx.lattice, logical_bit_in, p, rng);
    execute_on_tableau(&noise_circuit, device, noise, &mut t, rng);

    let round = measure_decode_and_correct(&mut t, ctx, device, noise, p, decoder, rng);

    let readout_circuit = build_logical_z_readout_circuit(&ctx.lattice);
    let readout_outcomes = last_outcomes(&execute_on_tableau(
        &readout_circuit,
        device,
        noise,
        &mut t,
        rng,
    ));
    let logical_bit_out = decode_logical_z(&ctx.lattice, &readout_outcomes);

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

fn build_logical_x_circuit(lattice: &SurfaceCodeLattice) -> Circuit {
    let mut c = Circuit::new(lattice.total_qubits());
    for &q in &lattice.logical_x {
        c.x(q);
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
fn decode_space_time(
    lattice: &SurfaceCodeLattice,
    kind: CheckKind,
    timeline: &SyndromeTimeline,
    decoder: DecoderChoice,
) -> (Vec<usize>, Vec<(usize, Option<usize>)>) {
    let rounds = timeline.num_rounds();
    let (graph, node_map) = lattice.space_time_decoding_graph(kind, rounds);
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

/// Repeated-round variant of `run_surface_code_trial`: `rounds` cycles of
/// data-qubit noise followed by a syndrome measurement, each round's raw
/// syndrome recorded into a `SyndromeTimeline` (one per check type).
/// Decoding runs the *whole* timeline through `decode_space_time`'s
/// space-time matching graph, not just the final round's raw syndrome;
/// `num_measurement_blips` reports the timeline's own blip count (via
/// `likely_measurement_errors`) for diagnostics/visualization alongside
/// whatever the space-time decoder concluded.
pub fn run_surface_code_trial_multiround_with_noise(
    ctx: &SurfaceCodeContext,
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
    measure_decode_and_correct(&mut t, ctx, device, noise, p, decoder, rng);

    let logical_bit_in = rng.gen_bool(0.5);
    if logical_bit_in {
        execute_on_tableau(
            &build_logical_x_circuit(&ctx.lattice),
            device,
            noise,
            &mut t,
            rng,
        );
    }

    let mut x_timeline = SyndromeTimeline::new();
    let mut z_timeline = SyndromeTimeline::new();
    for _ in 0..rounds {
        let noise_circuit = build_data_noise_circuit(&ctx.lattice, p, rng);
        execute_on_tableau(&noise_circuit, device, noise, &mut t, rng);

        let outcomes = last_outcomes(&execute_on_tableau(
            &build_syndrome_circuit(&ctx.lattice),
            device,
            noise,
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

    let (correction_from_x, x_matched_pairs) =
        decode_space_time(&ctx.lattice, CheckKind::X, &x_timeline, decoder);
    let (correction_from_z, z_matched_pairs) =
        decode_space_time(&ctx.lattice, CheckKind::Z, &z_timeline, decoder);
    let correction_circuit = build_correction_circuit(
        ctx.lattice.total_qubits(),
        &correction_from_x,
        &correction_from_z,
    );
    execute_on_tableau(&correction_circuit, device, noise, &mut t, rng);

    let readout_outcomes = last_outcomes(&execute_on_tableau(
        &build_logical_z_readout_circuit(&ctx.lattice),
        device,
        noise,
        &mut t,
        rng,
    ));
    let logical_bit_out = decode_logical_z(&ctx.lattice, &readout_outcomes);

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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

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
            decode_space_time(&lattice, CheckKind::X, &timeline, DecoderChoice::Mwpm);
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
            decode_space_time(&lattice, CheckKind::X, &timeline, DecoderChoice::Mwpm);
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
            decode_space_time(&lattice, CheckKind::X, &timeline, DecoderChoice::Mwpm);
        let (uf_correction, _) =
            decode_space_time(&lattice, CheckKind::X, &timeline, DecoderChoice::UnionFind);
        assert_eq!(mwpm_correction.len(), uf_correction.len());
    }

    #[test]
    fn distance_5_lattice_matches_dsquared_minus_one() {
        let lattice = SurfaceCodeLattice::new(5);
        assert_eq!(lattice.num_data, 25);
        assert_eq!(lattice.num_ancilla, 24);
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
            measure_decode_and_correct(
                &mut t,
                &ctx,
                &device,
                &noise,
                0.0,
                DecoderChoice::Mwpm,
                &mut rng,
            );
            let round2 = measure_decode_and_correct(
                &mut t,
                &ctx,
                &device,
                &noise,
                0.0,
                DecoderChoice::Mwpm,
                &mut rng,
            );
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
        // Distance 5 has at most 12 checks per type, so the doubled
        // (defect + boundary-twin) matching problem never exceeds
        // mwpm_decode's 24-node cap regardless of how many trigger.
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
}
