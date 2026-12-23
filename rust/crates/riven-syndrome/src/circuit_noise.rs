//! Circuit-level noise for repeated syndrome extraction.
//!
//! An [`ExtractionExperiment`] is a code held for some rounds of an explicit
//! extraction circuit, with one ancilla per check. Rounds are divided into time
//! steps, and each qubit takes part in at most one operation per step.
//! [`ExtractionExperiment::noisy`] places the faults of [`CircuitNoise`] in it
//! and works out which detectors and logical results each one flips, by walking
//! the circuit backwards.
//!
//! What stays ideal: the encoded state before the first round, and one last
//! measurement of the closed checks and logical operators after the last round.
//! Rates are therefore those of the noisy rounds alone, and corrections, being
//! Pauli frame updates, add no noise.

use std::collections::BTreeMap;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use riven_circuit::Instruction;
use riven_stabilizer::StabilizerTableau;

use crate::fault_prop::Pauli;

/// Error probability of each kind of location. All faults are independent.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CircuitNoise {
    /// X, Y or Z (`p/3` each) on every data qubit once per round, after the
    /// round's first step and before its first CNOT. Not part of the usual
    /// circuit-level model; alone, it gives code-capacity noise, and with
    /// `measurement` phenomenological noise.
    pub data: f64,
    /// X, Y or Z (`p/3` each) after every Hadamard.
    pub one_qubit: f64,
    /// One of the 15 two-qubit Paulis (`p/15` each) after every CNOT.
    pub two_qubit: f64,
    /// X, Y or Z (`p/3` each) on every qubit, data or ancilla, that no operation
    /// touches during a time step.
    pub idle: f64,
    /// Reset leaves |1> instead of |0>.
    pub reset: f64,
    /// A measurement outcome is reported wrongly.
    pub measurement: f64,
    /// Infidelity of the Bell pair (Werner state) behind every remote CNOT:
    /// X on the target, Z on the control, or both, `p/3` each.
    pub bell: f64,
}

impl CircuitNoise {
    /// The usual one-parameter model: every gate, idle step, reset and measurement fails with probability `p`.
    pub fn uniform(p: f64) -> Self {
        Self { one_qubit: p, two_qubit: p, idle: p, reset: p, measurement: p, ..Self::default() }
    }

    pub fn validate(&self) -> Result<(), String> {
        let Self { data, one_qubit, two_qubit, idle, reset, measurement, bell } = *self;
        let all = [
            ("data", data),
            ("one_qubit", one_qubit),
            ("two_qubit", two_qubit),
            ("idle", idle),
            ("reset", reset),
            ("measurement", measurement),
            ("bell", bell),
        ];
        match all.iter().find(|(_, p)| !(0.0..=1.0).contains(p)) {
            Some((name, p)) => Err(format!("{name} error must be in [0, 1], got {p}")),
            None => Ok(()),
        }
    }
}

/// Operations that happen at the same time.
pub type Step = Vec<Instruction>;

/// Index of the X checks (which see Z errors) and of the Z checks (which see X
/// errors) in every `[_; 2]` below. The two groups are the experiment's sectors.
pub const X_CHECKS: usize = 0;
pub const Z_CHECKS: usize = 1;

/// A CSS code under repeated syndrome extraction.
#[derive(Debug, Clone)]
pub struct ExtractionExperiment {
    /// Data qubits come first, then one ancilla per X check, then one per Z check.
    pub num_data: usize,
    pub checks: [Vec<Vec<usize>>; 2],
    /// One round. Must measure every ancilla once. Its first step may only reset
    /// and its last only measure ancillas if `prepared` or `measured` are used.
    pub round: Vec<Step>,
    pub rounds: usize,
    /// Checks whose value is known before the first round.
    pub known: [Vec<bool>; 2],
    /// Checks whose value is measured perfectly after the last round.
    pub closed: [Vec<bool>; 2],
    /// Data qubits whose final value enters each logical result.
    pub readout: [Vec<Vec<usize>>; 2],
    /// Checks whose first outcome also enters each logical result.
    pub first_outcomes: [Vec<Vec<usize>>; 2],
    /// Data qubits reset to |0> in the first step of the first round.
    pub prepared: Vec<usize>,
    /// Data qubits measured in the Z basis in the last step of the last round.
    pub measured: Vec<usize>,
    /// `(control, target)` of CNOTs that consume a Bell pair.
    pub remote: Vec<(usize, usize)>,
}

/// One place where something can go wrong: with probability `p`, one of the
/// `outcomes`, all equally likely. An outcome lists the targets it flips.
#[derive(Debug, Clone, PartialEq)]
pub struct Channel {
    pub p: f64,
    pub outcomes: Vec<Vec<usize>>,
}

/// A distinct effect on one sector, with its total probability.
#[derive(Debug, Clone, PartialEq)]
pub struct SectorFault {
    pub detectors: Vec<usize>,
    pub observables: Vec<usize>,
    pub p: f64,
}

/// What one shot showed in one sector.
#[derive(Debug, Clone, PartialEq)]
pub struct SectorShot {
    pub defects: Vec<usize>,
    /// Whether each logical result is flipped.
    pub flipped: Vec<bool>,
}

/// The faults of a noisy experiment and what they flip.
///
/// Within a sector, detector `t * checks + c` compares outcome `t` of check `c`
/// with the one before; `t = 0` compares with the known initial value and
/// `t = rounds` with the final perfect value. Detectors that do not exist
/// because the check is not known or closed are never flipped.
#[derive(Debug, Clone)]
pub struct CircuitModel {
    pub num_detectors: [usize; 2],
    pub num_observables: [usize; 2],
    pub channels: Vec<Channel>,
}

/// Probability that exactly one of two independent events happens.
fn either(a: f64, b: f64) -> f64 {
    a + b - 2.0 * a * b
}

/// Symmetric difference of sorted lists.
fn xor(a: &[usize], b: &[usize]) -> Vec<usize> {
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::with_capacity(a.len() + b.len());
    while i < a.len() && j < b.len() {
        if a[i] < b[j] {
            out.push(a[i]);
        } else if b[j] < a[i] {
            out.push(b[j]);
        }
        (i, j) = (i + usize::from(a[i] <= b[j]), j + usize::from(b[j] <= a[i]));
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// The targets an X or Z error on each qubit flips, at one moment of the circuit.
struct Sensitivity {
    x: Vec<Vec<usize>>,
    z: Vec<Vec<usize>>,
}

impl Sensitivity {
    fn of(&self, fault: &[(usize, Pauli)]) -> Vec<usize> {
        fault.iter().fold(Vec::new(), |mut acc, &(q, p)| {
            let (x, z) = p.to_xz();
            if x {
                acc = xor(&acc, &self.x[q]);
            }
            if z {
                acc = xor(&acc, &self.z[q]);
            }
            acc
        })
    }
}

/// A fault location as found while walking the circuit.
struct Site<'a> {
    #[cfg_attr(not(test), allow(dead_code))]
    step: usize,
    p: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    faults: &'a [Vec<(usize, Pauli)>],
    outcomes: Vec<Vec<usize>>,
}

fn depolarize(qubits: &[usize]) -> Vec<Vec<(usize, Pauli)>> {
    let all = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];
    (1..4usize.pow(qubits.len() as u32))
        .map(|k| qubits.iter().enumerate().map(|(i, &q)| (q, all[k >> (2 * i) & 3])).collect())
        .collect()
}

impl ExtractionExperiment {
    fn num_qubits(&self) -> usize {
        self.num_data + self.checks[0].len() + self.checks[1].len()
    }

    /// The whole circuit, step by step.
    pub fn steps(&self) -> Vec<Step> {
        let mut out: Vec<Step> = (0..self.rounds).flat_map(|_| self.round.iter().cloned()).collect();
        if let Some(first) = out.first_mut() {
            first.extend(self.prepared.iter().map(|&qubit| Instruction::Reset { qubit }));
        }
        if let Some(last) = out.last_mut() {
            last.extend(self.measured.iter().map(|&qubit| Instruction::Measure { qubit }));
        }
        out
    }

    fn num_detectors(&self, sector: usize) -> usize {
        self.checks[sector].len() * (self.rounds + 1)
    }

    /// Targets number all detectors and logical results of the X checks, then those of the Z checks.
    fn first_target(&self, sector: usize) -> usize {
        if sector == 0 { 0 } else { self.num_detectors(0) + self.readout[0].len() }
    }

    fn detector(&self, sector: usize, check: usize, t: usize) -> Option<usize> {
        let exists = (t > 0 || self.known[sector][check]) && (t < self.rounds || self.closed[sector][check]);
        exists.then(|| self.first_target(sector) + t * self.checks[sector].len() + check)
    }

    fn observable(&self, sector: usize, i: usize) -> usize {
        self.first_target(sector) + self.num_detectors(sector) + i
    }

    /// Targets that contain the final value of data qubit `q`.
    fn final_targets(&self, sector: usize, q: usize) -> Vec<usize> {
        let checks = (0..self.checks[sector].len()).filter(|&c| self.checks[sector][c].contains(&q));
        let mut out: Vec<usize> = checks.filter_map(|c| self.detector(sector, c, self.rounds)).collect();
        out.extend((0..self.readout[sector].len()).filter(|&i| self.readout[sector][i].contains(&q)).map(|i| self.observable(sector, i)));
        out
    }

    /// Targets that contain each measurement outcome, in circuit order.
    fn records(&self, steps: &[Step]) -> Vec<Vec<usize>> {
        let mut seen = vec![0; self.num_qubits()];
        let mut out = Vec::new();
        for instruction in steps.iter().flatten() {
            let &Instruction::Measure { qubit } = instruction else { continue };
            if qubit < self.num_data {
                out.push(self.final_targets(Z_CHECKS, qubit));
                continue;
            }
            let i = qubit - self.num_data;
            let (sector, check) = if i < self.checks[0].len() { (X_CHECKS, i) } else { (Z_CHECKS, i - self.checks[0].len()) };
            let t = seen[qubit];
            seen[qubit] += 1;
            let mut targets: Vec<usize> = [self.detector(sector, check, t), self.detector(sector, check, t + 1)].into_iter().flatten().collect();
            if t == 0 {
                let uses = (0..self.first_outcomes[sector].len()).filter(|&i| self.first_outcomes[sector][i].contains(&check));
                targets.extend(uses.map(|i| self.observable(sector, i)));
            }
            out.push(targets);
        }
        out
    }

    /// Visits every fault location, last step first.
    fn visit(&self, noise: &CircuitNoise, emit: &mut dyn FnMut(Site)) {
        let steps = self.steps();
        let mut records = self.records(&steps);
        let end = |sector: usize| -> Vec<Vec<usize>> {
            (0..self.num_qubits())
                .map(|q| if q < self.num_data && !self.measured.contains(&q) { self.final_targets(sector, q) } else { Vec::new() })
                .collect()
        };
        let mut now = Sensitivity { x: end(Z_CHECKS), z: end(X_CHECKS) };
        for (index, step) in steps.iter().enumerate().rev() {
            let mut paulis = |now: &Sensitivity, p: f64, faults: &[Vec<(usize, Pauli)>]| {
                if p > 0.0 {
                    emit(Site { step: index, p, faults, outcomes: faults.iter().map(|f| now.of(f)).collect() });
                }
            };
            if index % self.round.len() == 0 {
                (0..self.num_data).for_each(|q| paulis(&now, noise.data, &depolarize(&[q])));
            }
            let mut busy = vec![false; self.num_qubits()];
            step.iter().flat_map(Instruction::qubits).for_each(|q| busy[q] = true);
            (0..busy.len()).filter(|&q| !busy[q]).for_each(|q| paulis(&now, noise.idle, &depolarize(&[q])));
            for instruction in step {
                match instruction {
                    Instruction::Gate { qubits, .. } => match qubits[..] {
                        [q] => paulis(&now, noise.one_qubit, &depolarize(&[q])),
                        [c, t] => {
                            paulis(&now, noise.two_qubit, &depolarize(&[c, t]));
                            if self.remote.contains(&(c, t)) {
                                paulis(&now, noise.bell, &[vec![(t, Pauli::X)], vec![(c, Pauli::Z)], vec![(t, Pauli::X), (c, Pauli::Z)]]);
                            }
                        }
                        _ => {}
                    },
                    Instruction::Reset { qubit } => paulis(&now, noise.reset, &[vec![(*qubit, Pauli::X)]]),
                    _ => {}
                }
            }
            // Within a step the operations act on different qubits, so their order is free.
            for instruction in step.iter().rev() {
                match instruction {
                    Instruction::Gate { name, qubits } => match (name.as_str(), &qubits[..]) {
                        ("h", &[q]) => std::mem::swap(&mut now.x[q], &mut now.z[q]),
                        ("cnot", &[c, t]) => {
                            now.x[c] = xor(&now.x[c], &now.x[t]);
                            now.z[t] = xor(&now.z[t], &now.z[c]);
                        }
                        _ => panic!("syndrome extraction uses only 'h' and 'cnot', not '{name}'"),
                    },
                    Instruction::Measure { qubit } => {
                        let record = records.pop().expect("one record per measurement");
                        if noise.measurement > 0.0 {
                            emit(Site { step: index, p: noise.measurement, faults: &[], outcomes: vec![record.clone()] });
                        }
                        now.x[*qubit] = xor(&now.x[*qubit], &record);
                    }
                    Instruction::Reset { qubit } => {
                        now.x[*qubit].clear();
                        now.z[*qubit].clear();
                    }
                    Instruction::Barrier { .. } | Instruction::SyndromeRound { .. } => {}
                }
            }
        }
    }

    /// Every fault of `noise` with its effect. Panics if a rate is outside `[0, 1]`.
    pub fn noisy(&self, noise: &CircuitNoise) -> CircuitModel {
        if let Err(e) = noise.validate() {
            panic!("{e}");
        }
        let mut channels = Vec::new();
        self.visit(noise, &mut |site| {
            if site.outcomes.iter().any(|o| !o.is_empty()) {
                channels.push(Channel { p: site.p, outcomes: site.outcomes });
            }
        });
        CircuitModel {
            num_detectors: [self.num_detectors(0), self.num_detectors(1)],
            num_observables: [self.readout[0].len(), self.readout[1].len()],
            channels,
        }
    }

    /// Runs the circuit without noise on a stabilizer tableau, from a product
    /// state that fixes the checks and logical operators of each sector in turn.
    /// Fails if a detector fires or a logical result is wrong, so it catches
    /// schedules that do not measure what `checks` says.
    pub fn verify_noiseless(&self, seed: u64) -> Result<(), String> {
        let steps = self.steps();
        for (i, step) in steps.iter().enumerate() {
            let mut used: Vec<usize> = step.iter().flat_map(Instruction::qubits).collect();
            used.sort_unstable();
            if used.windows(2).any(|w| w[0] == w[1]) {
                return Err(format!("step {i} uses a qubit twice"));
            }
        }
        let records = self.records(&steps);
        let mut rng = StdRng::seed_from_u64(seed);
        for sector in [X_CHECKS, Z_CHECKS] {
            let first = self.first_target(sector);
            let range = first..first + self.num_detectors(sector) + self.readout[sector].len();
            let mut parity = vec![false; range.len()];
            let mut toggle = |targets: &[usize]| targets.iter().filter(|t| range.contains(t)).for_each(|t| parity[t - range.start] ^= true);
            let mut state = StabilizerTableau::new(self.num_qubits());
            let rotate = |state: &mut StabilizerTableau| {
                if sector == X_CHECKS {
                    (0..self.num_data).for_each(|q| state.h(q));
                }
            };
            rotate(&mut state);
            let mut next = records.iter();
            for instruction in steps.iter().flatten() {
                match instruction {
                    Instruction::Gate { qubits, .. } => match qubits[..] {
                        [q] => state.h(q),
                        [c, t] => state.cnot(c, t),
                        _ => {}
                    },
                    Instruction::Reset { qubit } => {
                        if state.measure(*qubit, &mut rng) == 1 {
                            state.x_gate(*qubit);
                        }
                    }
                    Instruction::Measure { qubit } => {
                        let record = next.next().expect("one record per measurement");
                        if state.measure(*qubit, &mut rng) == 1 {
                            toggle(record);
                        }
                    }
                    _ => {}
                }
            }
            rotate(&mut state);
            for q in (0..self.num_data).filter(|q| !self.measured.contains(q)) {
                if state.measure(q, &mut rng) == 1 {
                    toggle(&self.final_targets(sector, q));
                }
            }
            if let Some(t) = parity.iter().position(|&p| p) {
                return Err(format!("target {t} of the {} checks is not deterministic", if sector == X_CHECKS { "X" } else { "Z" }));
            }
        }
        Ok(())
    }
}

impl CircuitModel {
    fn first_target(&self, sector: usize) -> usize {
        if sector == 0 { 0 } else { self.num_detectors[0] + self.num_observables[0] }
    }

    /// Splits the targets that belong to `sector` into detectors and logical results.
    fn local(&self, sector: usize, targets: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let (first, n) = (self.first_target(sector), self.num_detectors[sector]);
        let range = first..first + n + self.num_observables[sector];
        let (detectors, observables): (Vec<_>, Vec<_>) = targets.iter().filter(|t| range.contains(t)).map(|t| t - first).partition(|&t| t < n);
        (detectors, observables.into_iter().map(|t| t - n).collect())
    }

    /// The distinct effects on one sector for a decoder that ignores the other
    /// one, treated as independent. Outcomes of one channel exclude each other,
    /// so their probabilities add; different channels combine as "exactly one".
    pub fn sector_faults(&self, sector: usize) -> Vec<SectorFault> {
        let mut total: BTreeMap<(Vec<usize>, Vec<usize>), f64> = BTreeMap::new();
        for channel in &self.channels {
            let mut count: BTreeMap<_, usize> = BTreeMap::new();
            for targets in &channel.outcomes {
                *count.entry(self.local(sector, targets)).or_default() += 1;
            }
            count.remove(&(Vec::new(), Vec::new()));
            for (effect, n) in count {
                let p = total.entry(effect).or_default();
                *p = either(*p, channel.p * n as f64 / channel.outcomes.len() as f64);
            }
        }
        total.into_iter().map(|((detectors, observables), p)| SectorFault { detectors, observables, p }).collect()
    }

    /// Whether every single fault can be corrected: in each sector, faults that
    /// trigger the same detectors (or none) have the same logical effect.
    pub fn corrects_single_faults(&self) -> bool {
        [X_CHECKS, Z_CHECKS].iter().all(|&s| {
            let mut effects: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::from([(Vec::new(), Vec::new())]);
            self.sector_faults(s).into_iter().all(|f| *effects.entry(f.detectors).or_insert_with(|| f.observables.clone()) == f.observables)
        })
    }

    /// One shot, both sectors together, so that Y errors and CNOT faults are correlated between them.
    pub fn sample(&self, rng: &mut impl Rng) -> [SectorShot; 2] {
        let mut hit = vec![false; self.first_target(1) + self.num_detectors[1] + self.num_observables[1]];
        for channel in &self.channels {
            if rng.gen::<f64>() < channel.p {
                let outcome = if channel.outcomes.len() == 1 { 0 } else { rng.gen_range(0..channel.outcomes.len()) };
                channel.outcomes[outcome].iter().for_each(|&t| hit[t] ^= true);
            }
        }
        [X_CHECKS, Z_CHECKS].map(|s| {
            let (first, n) = (self.first_target(s), self.num_detectors[s]);
            SectorShot {
                defects: (0..n).filter(|&d| hit[first + d]).collect(),
                flipped: hit[first + n..first + n + self.num_observables[s]].to_vec(),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fault_prop::PauliFrame;

    /// The `[[4, 2, 2]]` code with its Z check measured after its X check.
    fn four_two_two(rounds: usize) -> ExtractionExperiment {
        let gate = |name: &str, qubits: &[usize]| Instruction::Gate { name: name.into(), qubits: qubits.to_vec() };
        let mut round = vec![vec![Instruction::Reset { qubit: 4 }, Instruction::Reset { qubit: 5 }], vec![gate("h", &[4])]];
        round.extend((0..4).map(|q| vec![gate("cnot", &[4, q])]));
        round.push(vec![gate("h", &[4]), gate("cnot", &[0, 5])]);
        round.extend((1..4).map(|q| vec![gate("cnot", &[q, 5])]));
        round.push(vec![Instruction::Measure { qubit: 4 }, Instruction::Measure { qubit: 5 }]);
        ExtractionExperiment {
            num_data: 4,
            checks: [vec![vec![0, 1, 2, 3]], vec![vec![0, 1, 2, 3]]],
            round,
            rounds,
            known: [vec![true], vec![true]],
            closed: [vec![true], vec![true]],
            readout: [vec![vec![0, 1], vec![0, 2]], vec![vec![0, 2], vec![0, 1]]],
            first_outcomes: [vec![vec![]; 2], vec![vec![]; 2]],
            prepared: vec![],
            measured: vec![],
            remote: vec![(4, 3)],
        }
    }

    #[test]
    fn effects_match_forward_propagation() {
        let e = four_two_two(3);
        let steps = e.steps();
        let records = e.records(&steps);
        let mut seen = 0;
        let noise = CircuitNoise { data: 0.1, bell: 0.1, ..CircuitNoise::uniform(0.1) };
        e.visit(&noise, &mut |site| {
            for (fault, targets) in site.faults.iter().zip(&site.outcomes) {
                let mut frame = PauliFrame::new(6);
                fault.iter().for_each(|&(q, p)| frame.apply_pauli(q, p));
                let mut want = Vec::new();
                let mut record = steps[..=site.step].iter().flatten().filter(|i| matches!(i, Instruction::Measure { .. })).count();
                for instruction in steps[site.step + 1..].iter().flatten() {
                    let flipped = frame.propagate_instruction(instruction).is_some();
                    if matches!(instruction, Instruction::Measure { .. }) {
                        if flipped {
                            want = xor(&want, &records[record]);
                        }
                        record += 1;
                    }
                }
                for q in 0..4 {
                    let (x, z) = frame.get(q).to_xz();
                    if x {
                        want = xor(&want, &e.final_targets(Z_CHECKS, q));
                    }
                    if z {
                        want = xor(&want, &e.final_targets(X_CHECKS, q));
                    }
                }
                assert_eq!(*targets, want, "step {} fault {fault:?}", site.step);
                seen += 1;
            }
        });
        // Per round: 4 data, 2 resets, 2 H and 8 CNOTs (one remote), and one idle
        // location for each of the 6 * 11 qubit-steps not covered by an operation.
        assert_eq!(seen, 3 * (4 * 3 + 2 + 2 * 3 + 8 * 15 + 3 + (66 - 2 - 2 - 16 - 2) * 3));
    }

    #[test]
    fn the_noiseless_circuit_is_deterministic_and_wrong_ones_are_caught() {
        for seed in 0..5 {
            assert_eq!(four_two_two(2).verify_noiseless(seed), Ok(()));
        }
        // Interleaving the two checks in an order that crosses breaks them.
        let mut crossed = four_two_two(2);
        let steps = crossed.round.clone();
        crossed.round = [0, 1, 2, 7, 3, 8, 9, 4, 5].iter().map(|&i| steps[i].clone()).collect();
        crossed.round.push(steps[6].clone());
        crossed.round.push(steps[10].clone());
        assert!((0..5).any(|seed| crossed.verify_noiseless(seed).is_err()));
        let mut clash = four_two_two(1);
        clash.round[3].extend(steps[2].clone());
        assert!(clash.verify_noiseless(0).unwrap_err().contains("twice"));
    }

    #[test]
    fn channel_probabilities_combine_exactly() {
        let m = four_two_two(1).noisy(&CircuitNoise { data: 0.3, ..Default::default() });
        assert_eq!(m.channels.len(), 4);
        // Two of the three Paulis on a qubit flip each sector.
        assert!(m.sector_faults(Z_CHECKS).iter().all(|f| (f.p - 0.2).abs() < 1e-12));
        // This distance-2 code detects single faults but cannot correct them.
        assert!(!m.corrects_single_faults());
        assert!(four_two_two(1).noisy(&CircuitNoise::default()).channels.is_empty());
        assert!(CircuitNoise { idle: f64::NAN, ..Default::default() }.validate().is_err());
    }

    #[test]
    fn samples_follow_the_sector_probabilities() {
        let m = four_two_two(1).noisy(&CircuitNoise { data: 0.06, measurement: 0.1, ..Default::default() });
        let mut rng = StdRng::seed_from_u64(3);
        let n = 40_000;
        let hits = (0..n).filter(|_| m.sample(&mut rng)[Z_CHECKS].defects.contains(&0)).count();
        let want = [0.04, 0.04, 0.04, 0.04, 0.1].into_iter().fold(0.0, either);
        // Five standard deviations.
        assert!((hits as f64 / n as f64 - want).abs() < 5.0 * (want * (1.0 - want) / n as f64).sqrt(), "{hits} {want}");
    }
}
