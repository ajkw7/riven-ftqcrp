//! The operations of [`crate::spacetime`] under circuit-level noise.
//!
//! Each operation is the same code deformation, but every round is an explicit
//! 8-step circuit with one ancilla per check: reset the ancillas, Hadamard on the
//! X ancillas, four CNOT steps shared by X and Z checks, Hadamard, measure.
//! Faults follow [`CircuitNoise`]. The encoded patches before the first round and
//! the check and logical values after the last one are perfect; the seam qubits
//! are reset to |0> in the first step and measured in the last, both noisily.
//!
//! The CNOT order (row by row for X checks, column by column for Z checks) keeps
//! two-qubit hook errors perpendicular to the logical operators, so the fault
//! distance is that of the phenomenological model. In each sector a fault
//! triggers at most two detectors, so the same matching decoder applies. It
//! decodes X and Z errors separately, ignoring correlations between them.

use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;
use riven_circuit::Instruction;
use riven_syndrome::circuit_noise::{CircuitModel, CircuitNoise, ExtractionExperiment, Step, X_CHECKS, Z_CHECKS};

use crate::patch::{Basis, Region};
use crate::spacetime::{Fault, FaultModel, Matcher};

type Cell = (usize, usize);

/// Which corner of its plaquette each cell of a check is: 0 to 3 for north-west,
/// north-east, south-west, south-east.
fn corners(region: &Region, cells: &[Cell]) -> Vec<(usize, Cell)> {
    let (first, last) = (cells.iter().min().expect("checks are not empty"), cells.iter().max().expect("checks are not empty"));
    // The south-east cell of the plaquette; pairs on the south or east edge lack it.
    let mut corner = *last;
    if cells.len() == 2 {
        if first.0 == last.0 && first.0 != region.row {
            corner.0 += 1;
        } else if first.1 == last.1 && first.1 != region.col {
            corner.1 += 1;
        }
    }
    cells.iter().map(|&(r, c)| (2 * (r + 1 - corner.0) + (c + 1 - corner.1), (r, c))).collect()
}

/// An operation on one merged patch. The closures get the basis of the check.
struct Operation<'a> {
    region: Region,
    rounds: usize,
    known: &'a dyn Fn(Basis, &[Cell]) -> bool,
    closed: &'a dyn Fn(Basis, &[Cell]) -> bool,
    readout: &'a dyn Fn(Basis, Cell) -> bool,
    in_result: &'a dyn Fn(Basis, &[Cell]) -> bool,
    prepared: &'a dyn Fn(Cell) -> bool,
    measured: &'a dyn Fn(Cell) -> bool,
    /// Whether a CNOT between a check's ancilla and this cell crosses modules.
    remote: &'a dyn Fn(&[Cell], Cell) -> bool,
}

impl Operation<'_> {
    fn experiment(&self) -> ExtractionExperiment {
        assert!(self.rounds > 0, "rounds must be > 0");
        let data: Vec<Cell> = self.region.cells().collect();
        let index = |cell: Cell| (cell.0 - self.region.row) * self.region.cols + cell.1 - self.region.col;
        let bases = [Basis::X, Basis::Z];
        let all = self.region.checks();
        let cells = bases.map(|b| all.iter().filter(|c| c.0 == b).map(|c| c.1.clone()).collect::<Vec<_>>());

        let gate = |name: &str, qubits: Vec<usize>| Instruction::Gate { name: name.into(), qubits };
        let mut cnots: Vec<Step> = vec![Vec::new(); 4];
        let mut remote = Vec::new();
        let ancillas = (data.len()..).zip(cells.iter().enumerate().flat_map(|(s, group)| group.iter().map(move |c| (s, c))));
        for (ancilla, (sector, check)) in ancillas.clone() {
            for (corner, cell) in corners(&self.region, check) {
                let (step, pair) = if sector == X_CHECKS {
                    (corner, (ancilla, index(cell)))
                } else {
                    ([0, 2, 1, 3][corner], (index(cell), ancilla))
                };
                cnots[step].push(gate("cnot", vec![pair.0, pair.1]));
                if (self.remote)(check, cell) {
                    remote.push(pair);
                }
            }
        }
        let end = data.len() + all.len();
        let hadamards: Step = (data.len()..data.len() + cells[0].len()).map(|a| gate("h", vec![a])).collect();
        let mut round: Vec<Step> = vec![(data.len()..end).map(|qubit| Instruction::Reset { qubit }).collect(), hadamards.clone()];
        round.extend(cnots);
        round.push(hadamards);
        round.push((data.len()..end).map(|qubit| Instruction::Measure { qubit }).collect());

        let flags = |f: &dyn Fn(Basis, &[Cell]) -> bool| [X_CHECKS, Z_CHECKS].map(|s| cells[s].iter().map(|c| f(bases[s], c)).collect::<Vec<bool>>());
        let pick = |f: &dyn Fn(Cell) -> bool| data.iter().filter(|&&c| f(c)).map(|&c| index(c)).collect::<Vec<usize>>();
        ExtractionExperiment {
            num_data: data.len(),
            round,
            rounds: self.rounds,
            known: flags(self.known),
            closed: flags(self.closed),
            readout: bases.map(|b| vec![pick(&|c| (self.readout)(b, c))]),
            first_outcomes: flags(self.in_result).map(|on| vec![(0..on.len()).filter(|&i| on[i]).collect()]),
            prepared: pick(self.prepared),
            measured: pick(self.measured),
            remote,
            checks: cells.map(|group| group.iter().map(|c| c.iter().map(|&q| index(q)).collect()).collect()),
        }
    }
}

/// Holding a distance-`d` patch. As [`crate::spacetime::memory`].
pub fn memory(d: usize, rounds: usize) -> ExtractionExperiment {
    ExtractionExperiment { remote: Vec::new(), ..distributed_memory(d, rounds) }
}

/// As [`crate::spacetime::distributed_memory`]: CNOTs between an ancilla in the
/// left module and data in the right one also suffer [`CircuitNoise::bell`].
pub fn distributed_memory(d: usize, rounds: usize) -> ExtractionExperiment {
    let split = d.div_ceil(2);
    Operation {
        region: Region::square(0, 0, d),
        rounds,
        known: &|_, _| true,
        closed: &|_, _| true,
        readout: &|b, (r, c)| if b == Basis::X { c == 0 } else { r == 0 },
        in_result: &|_, _| false,
        prepared: &|_| false,
        measured: &|_| false,
        remote: &|check, cell| cell.1 >= split && check.iter().any(|c| c.1 < split),
    }
    .experiment()
}

/// `X_a X_b` measured by merging two patches. As [`crate::spacetime::lattice_surgery`].
pub fn lattice_surgery(d: usize, rounds: usize) -> ExtractionExperiment {
    let on_seam = move |cells: &[Cell]| cells.iter().any(|c| c.1 == d);
    Operation {
        region: Region { row: 0, col: 0, rows: d, cols: 2 * d + 1 },
        rounds,
        known: &|b, c| b == Basis::Z || !on_seam(c),
        closed: &|b, c| b == Basis::Z || !on_seam(c),
        readout: &|b, (r, _)| b == Basis::Z && r == 0,
        in_result: &|b, c| b == Basis::X && on_seam(c),
        prepared: &|c| c.1 == d,
        measured: &|c| c.1 == d,
        remote: &|_, _| false,
    }
    .experiment()
}

/// Moving a patch sideways by `shift` columns. As [`crate::spacetime::movement`].
pub fn movement(d: usize, shift: usize, rounds: usize) -> ExtractionExperiment {
    let from = move |c: &[Cell]| c.iter().all(|q| q.1 < d);
    let to = move |c: &[Cell]| c.iter().all(|q| q.1 >= shift);
    Operation {
        region: Region { row: 0, col: 0, rows: d, cols: d + shift },
        rounds,
        known: &|b, c| b == Basis::Z || from(c),
        closed: &|b, c| b == Basis::Z || to(c),
        readout: &|b, (r, c)| if b == Basis::X { c == shift } else { r == 0 },
        in_result: &|b, c| b == Basis::X && !from(c) && c.iter().all(|q| q.1 <= shift),
        prepared: &|c| c.1 >= d,
        measured: &|c| c.1 < shift,
        remote: &|_, _| false,
    }
    .experiment()
}

/// The X-check and Z-check sectors of a surface-code model as separate matching
/// problems, in the order of the pairs in [`crate::spacetime`].
pub fn fault_models(model: &CircuitModel) -> [FaultModel; 2] {
    [X_CHECKS, Z_CHECKS].map(|s| FaultModel {
        num_detectors: model.num_detectors[s],
        faults: model
            .sector_faults(s)
            .into_iter()
            .map(|f| Fault { flips_logical: f.observables == [0], detectors: f.detectors, p: f.p })
            .collect(),
    })
}

/// Share of shots in which either sector is decoded wrongly.
pub fn failure_rate(operation: &ExtractionExperiment, noise: &CircuitNoise, trials: usize, seed: u64) -> f64 {
    let model = operation.noisy(noise);
    let matchers = fault_models(&model).map(|m| Matcher::new(&m));
    const CHUNK: usize = 500;
    let failures: usize = (0..trials.div_ceil(CHUNK))
        .into_par_iter()
        .map(|c| {
            let mut rng = StdRng::seed_from_u64(seed ^ (c as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            (0..CHUNK.min(trials - c * CHUNK))
                .filter(|_| model.sample(&mut rng).iter().zip(&matchers).any(|(shot, m)| m.decode(&shot.defects) != shot.flipped[0]))
                .count()
        })
        .sum();
    failures as f64 / trials.max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spacetime::{self, tests::distance};

    fn operations(d: usize, rounds: usize) -> [(ExtractionExperiment, [FaultModel; 2]); 4] {
        let (p, q) = (0.02, 0.03);
        [
            (memory(d, rounds), spacetime::memory(d, rounds, p, q)),
            (distributed_memory(d, rounds), spacetime::distributed_memory(d, rounds, p, q, 0.0)),
            (lattice_surgery(d, rounds), spacetime::lattice_surgery(d, rounds, p, q)),
            (movement(d, d + 1, rounds), spacetime::movement(d, d + 1, rounds, p, q)),
        ]
    }

    #[test]
    fn circuits_measure_what_they_should() {
        for (d, rounds) in [(2, 1), (3, 1), (3, 3), (4, 2), (5, 2)] {
            for (i, (e, _)) in operations(d, rounds).iter().enumerate() {
                assert_eq!(e.round.len(), 8);
                assert_eq!(e.verify_noiseless(7), Ok(()), "operation {i}, d = {d}, rounds = {rounds}");
            }
        }
        assert_eq!(movement(3, 1, 3).verify_noiseless(1), Ok(()));
        assert_eq!(distributed_memory(5, 1).remote.len(), spacetime::bell_pairs_per_round(5));
    }

    #[test]
    fn without_gate_noise_the_phenomenological_model_comes_back() {
        for (i, (e, old)) in operations(3, 3).iter().enumerate() {
            // Depolarizing noise shows two of its three Paulis to each sector.
            let new = fault_models(&e.noisy(&CircuitNoise { data: 0.03, measurement: 0.03, ..Default::default() }));
            for s in [X_CHECKS, Z_CHECKS] {
                let merge = |m: &FaultModel| {
                    let mut out = std::collections::BTreeMap::new();
                    for f in m.faults.iter().filter(|f| !f.detectors.is_empty() || f.flips_logical) {
                        let mut detectors = f.detectors.clone();
                        detectors.sort_unstable();
                        let p = out.entry((detectors, f.flips_logical)).or_insert(0.0);
                        *p = spacetime::either(*p, f.p);
                    }
                    out
                };
                assert_eq!(new[s].num_detectors, old[s].num_detectors);
                let (mut new, old) = (merge(&new[s]), merge(&old[s]));
                for (effect, p) in &old {
                    let q = new.remove(effect).unwrap_or_else(|| panic!("operation {i}: missing {effect:?}"));
                    assert!((p - q).abs() < 1e-12, "operation {i}: {effect:?} has {q}, not {p}");
                }
                // Only misreading a qubit that is measured out at the end is new:
                // it flips the final value of the Z checks and readout it belongs to.
                let misread = |&q: &usize| Fault {
                    detectors: (0..e.checks[s].len()).filter(|&c| e.checks[s][c].contains(&q)).map(|c| e.rounds * e.checks[s].len() + c).collect(),
                    flips_logical: e.readout[s][0].contains(&q),
                    p: 0.03,
                };
                let faults = if s == Z_CHECKS { e.measured.iter().map(misread).collect() } else { Vec::new() };
                assert_eq!(new, merge(&FaultModel { num_detectors: 0, faults }), "operation {i}");
            }
        }
    }

    #[test]
    fn circuit_noise_keeps_the_fault_distance() {
        let noise = CircuitNoise { bell: 0.01, ..CircuitNoise::uniform(0.01) };
        for d in [3, 5] {
            let of = |e: ExtractionExperiment| fault_models(&e.noisy(&noise)).each_ref().map(distance);
            assert_eq!(of(memory(d, d)), [d, d]);
            assert_eq!(of(distributed_memory(d, d)), [d, d]);
            assert_eq!(of(movement(d, d + 1, d)), [d, d]);
            for rounds in 1..=d {
                assert_eq!(of(lattice_surgery(d, rounds)), [rounds, d]);
            }
        }
    }

    #[test]
    fn single_faults_are_always_corrected() {
        let noise = CircuitNoise { data: 1e-3, bell: 1e-3, ..CircuitNoise::uniform(1e-3) };
        for (i, (e, _)) in operations(3, 3).iter().enumerate() {
            let model = e.noisy(&noise);
            assert!(model.corrects_single_faults(), "operation {i}");
            for m in fault_models(&model) {
                let decoder = Matcher::new(&m);
                assert!(m.faults.iter().all(|f| decoder.decode(&f.detectors) == f.flips_logical), "operation {i}");
            }
        }
    }

    #[test]
    fn no_noise_means_no_failures() {
        for (e, _) in operations(3, 2) {
            assert_eq!(failure_rate(&e, &CircuitNoise::default(), 200, 1), 0.0);
        }
    }

    #[test]
    fn failure_rates_agree_with_the_phenomenological_simulation() {
        // Independent sampling code on both sides; within five standard deviations.
        let n = 20_000;
        let old = spacetime::failure_rate(&spacetime::memory(3, 3, 0.02, 0.03)[..1], n, 1);
        let e = memory(3, 3);
        let noise = CircuitNoise { data: 0.03, measurement: 0.03, ..Default::default() };
        let model = e.noisy(&noise);
        let decoder = Matcher::new(&fault_models(&model)[0]);
        let mut rng = StdRng::seed_from_u64(2);
        let failures = (0..n)
            .filter(|_| {
                let shot = &model.sample(&mut rng)[0];
                decoder.decode(&shot.defects) != shot.flipped[0]
            })
            .count();
        let new = failures as f64 / n as f64;
        assert!(old > 0.01 && (old - new).abs() < 5.0 * (2.0 * old * (1.0 - old) / n as f64).sqrt(), "{old} {new}");
    }

    /// The same counts are pinned in `python/tests/test_logical.py`.
    #[test]
    fn seeded_rates_shared_with_the_python_tests() {
        let count = |e: ExtractionExperiment| (failure_rate(&e, &CircuitNoise::uniform(0.005), 2000, 4) * 2000.0).round() as usize;
        assert_eq!([memory(3, 3), lattice_surgery(3, 3), movement(3, 4, 3)].map(count), [191, 377, 382]);
    }

    #[test]
    fn distance_helps_at_low_circuit_noise() {
        let rate = |d, p| failure_rate(&memory(d, d), &CircuitNoise::uniform(p), 20_000, 3);
        let (d3, d5) = (rate(3, 0.002), rate(5, 0.002));
        assert!(d5 < 0.6 * d3, "{d3} {d5}");
        assert_eq!(rate(3, 0.002), d3, "seeded");
        let seam = |bell| failure_rate(&distributed_memory(3, 3), &CircuitNoise { bell, ..CircuitNoise::uniform(0.002) }, 20_000, 3);
        assert!(seam(0.0) == d3 && seam(0.05) > 1.5 * d3);
    }
}
