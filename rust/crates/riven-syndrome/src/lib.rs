//! Syndrome extraction engine: repeated-round syndrome history, a stabilizer
//! (Tanner) graph view, and temporal detection-event filtering.

use std::collections::{HashMap, HashSet};

pub mod circuit_noise;
pub mod fault_prop;

pub use circuit_noise::{CircuitModel, CircuitNoise, ExtractionExperiment};
pub use fault_prop::{
    analyze_circuit_faults, circuit_fault_distance_upper_bound, propagate_fault,
    FaultAnalysisReport, FaultLocation, Pauli, PauliFrame, PropagatedFault,
};

/// A bipartite view of which data qubits each stabilizer check touches
/// (a Tanner graph) plus reverse lookup.
#[derive(Debug, Clone, Default)]
pub struct StabilizerGraph {
    check_support: HashMap<usize, Vec<usize>>,
}

impl StabilizerGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_check(&mut self, check: usize, qubits: Vec<usize>) {
        self.check_support.insert(check, qubits);
    }

    pub fn checks(&self) -> impl Iterator<Item = &usize> {
        self.check_support.keys()
    }

    pub fn support(&self, check: usize) -> &[usize] {
        self.check_support
            .get(&check)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Every check touching `qubit` (the reverse of `support`).
    pub fn checks_touching(&self, qubit: usize) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .check_support
            .iter()
            .filter(|(_, qs)| qs.contains(&qubit))
            .map(|(&c, _)| c)
            .collect();
        out.sort_unstable();
        out
    }
}

/// A round-by-round record of raw syndrome measurements (check -> outcome),
/// plus the derived detection-event view used for temporal filtering.
#[derive(Debug, Clone, Default)]
pub struct SyndromeTimeline {
    rounds: Vec<HashMap<usize, bool>>,
}

impl SyndromeTimeline {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_round(&mut self, syndrome: HashMap<usize, bool>) {
        self.rounds.push(syndrome);
    }

    pub fn num_rounds(&self) -> usize {
        self.rounds.len()
    }

    pub fn round(&self, i: usize) -> Option<&HashMap<usize, bool>> {
        self.rounds.get(i)
    }

    pub fn rounds(&self) -> &[HashMap<usize, bool>] {
        &self.rounds
    }

    /// The measured value of `check` across every round, in order.
    pub fn check_history(&self, check: usize) -> Vec<bool> {
        self.rounds
            .iter()
            .map(|r| *r.get(&check).unwrap_or(&false))
            .collect()
    }

    /// Detection events: round `i` XOR round `i-1` (round 0 XOR against an
    /// all-clear reference), per check. A persistent data error produces a
    /// single detection event; a single-round measurement error produces two
    /// consecutive detection events.
    pub fn detection_events(&self) -> Vec<HashMap<usize, bool>> {
        let mut events = Vec::with_capacity(self.rounds.len());
        let mut prev: Option<&HashMap<usize, bool>> = None;
        for round in &self.rounds {
            let mut keys: HashSet<usize> = HashSet::new();
            keys.extend(round.keys());
            if let Some(p) = prev {
                keys.extend(p.keys());
            }
            let mut ev = HashMap::new();
            for k in keys {
                let cur = *round.get(&k).unwrap_or(&false);
                let old = prev.and_then(|p| p.get(&k)).copied().unwrap_or(false);
                if cur != old {
                    ev.insert(k, true);
                }
            }
            events.push(ev);
            prev = Some(round);
        }
        events
    }

    /// Checks whose detection-event history looks like a measurement blip:
    /// fires in round `i` and again in round `i+1`.
    pub fn likely_measurement_errors(&self) -> Vec<(usize, usize)> {
        let events = self.detection_events();
        let mut out = Vec::new();
        for i in 0..events.len().saturating_sub(1) {
            for (&check, &fired) in &events[i] {
                if fired && *events[i + 1].get(&check).unwrap_or(&false) {
                    out.push((check, i));
                }
            }
        }
        out.sort_unstable();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use riven_stabilizer::StabilizerTableau;

    #[test]
    fn stabilizer_graph_reverse_lookup() {
        let mut g = StabilizerGraph::new();
        g.add_check(0, vec![1, 2]);
        g.add_check(1, vec![2, 3]);
        assert_eq!(g.support(0), &[1, 2]);
        assert_eq!(g.checks_touching(2), vec![0, 1]);
        assert_eq!(g.checks_touching(1), vec![0]);
    }

    #[test]
    fn detection_events_isolate_a_persistent_data_error() {
        // 3-qubit bit-flip code: data qubit 0 gets a permanent X error starting
        // round 2; detection events should show a single event at round 2.
        let mut rng = StdRng::seed_from_u64(9);
        let mut t = StabilizerTableau::new(5);
        t.cnot(0, 1);
        t.cnot(0, 2);

        let mut timeline = SyndromeTimeline::new();
        for round in 0..5 {
            if round == 2 {
                t.x_gate(0);
            }
            t.cnot(0, 3);
            t.cnot(1, 3);
            t.cnot(1, 4);
            t.cnot(2, 4);
            let s01 = t.measure(3, &mut rng) == 1;
            let s12 = t.measure(4, &mut rng) == 1;
            // Ancillas must be reset to |0> before the next round's parity
            // measurement re-uses them, or a lingering |1> corrupts it.
            if s01 {
                t.x_gate(3);
            }
            if s12 {
                t.x_gate(4);
            }
            let mut syn = HashMap::new();
            syn.insert(3, s01);
            syn.insert(4, s12);
            timeline.push_round(syn);
        }

        let raw = timeline.check_history(3);
        assert_eq!(
            raw,
            vec![false, false, true, true, true],
            "syndrome should stay lit once the error hits"
        );

        let events = timeline.detection_events();
        let lit_rounds: Vec<usize> = events
            .iter()
            .enumerate()
            .filter(|(_, e)| e.get(&3) == Some(&true))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            lit_rounds,
            vec![2],
            "exactly one detection event, at the round the error actually occurred"
        );
    }

    #[test]
    fn likely_measurement_errors_detects_a_blip() {
        let mut timeline = SyndromeTimeline::new();
        let mk = |v: bool| HashMap::from([(0usize, v)]);
        timeline.push_round(mk(false));
        timeline.push_round(mk(true)); // blip
        timeline.push_round(mk(false)); // reverts next round
        timeline.push_round(mk(false));

        let blips = timeline.likely_measurement_errors();
        assert_eq!(blips, vec![(0, 1)]);
    }
}
