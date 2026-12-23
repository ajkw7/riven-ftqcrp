//! CSS codes under circuit-level noise: repeated bare-ancilla syndrome
//! extraction, decoded with BP+OSD over all fault mechanisms.
//!
//! The noise model is [`CircuitNoise`]: depolarizing faults after every gate and
//! on every idle qubit, and flips on reset and measurement, between a perfect
//! encoded state and a perfect final readout. X errors (seen by Z checks) and Z
//! errors are sampled together and decoded separately. BP+OSD can miss the best
//! explanation of a syndrome, even one caused by a single fault, so it competes
//! with the likeliest single fault that fits. Noise acts in the CSS
//! frame; since it is depolarizing, the XZZX code behaves like the rotated
//! surface code here.

use std::collections::HashMap;

use rand::Rng;
use riven_circuit::Instruction;
use riven_decoders::{BpOsdDecoder, Decoder, DecodingProblem, ParityCheckMatrix};
use riven_syndrome::circuit_noise::{CircuitModel, CircuitNoise, ExtractionExperiment, SectorFault, Step, X_CHECKS, Z_CHECKS};

use crate::CssCode;

/// Assigns every CNOT the earliest step in which its data qubit is free and the
/// check's previous CNOT is done. Checks of one type commute, so any
/// assignment measures them correctly. `[step][i] = (check, qubit)`.
fn cnot_steps(num_qubits: usize, orders: &[Vec<usize>]) -> Vec<Vec<(usize, usize)>> {
    let mut steps: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut busy: Vec<Vec<bool>> = Vec::new();
    for (check, order) in orders.iter().enumerate() {
        let mut from = 0;
        for &q in order {
            let step = (from..busy.len()).find(|&s| !busy[s][q]).unwrap_or(busy.len());
            if step == busy.len() {
                busy.push(vec![false; num_qubits]);
                steps.push(Vec::new());
            }
            busy[step][q] = true;
            steps[step].push((check, q));
            from = step + 1;
        }
    }
    steps
}

impl CssCode {
    /// One round of syndrome extraction in time steps: reset the X ancillas,
    /// Hadamards, CNOTs of the X checks, Hadamards (while the Z ancillas are
    /// reset), CNOTs of the Z checks (the X ancillas are measured during the
    /// first of them), and measurement of the Z ancillas.
    pub fn extraction_steps(&self) -> Vec<Step> {
        let (x0, z0) = (self.num_qubits, self.num_qubits + self.x_checks.len());
        let (x, z) = (x0..z0, z0..z0 + self.z_checks.len());
        let gate = |name: &str, qubits: Vec<usize>| Instruction::Gate { name: name.into(), qubits };
        let mut out: Vec<Step> = vec![x.clone().map(|qubit| Instruction::Reset { qubit }).collect()];
        out.push(x.clone().map(|a| gate("h", vec![a])).collect());
        for step in cnot_steps(self.num_qubits, &self.cnot_order[X_CHECKS]) {
            out.push(step.into_iter().map(|(c, q)| gate("cnot", vec![x0 + c, q])).collect());
        }
        let mut turn: Step = x.clone().map(|a| gate("h", vec![a])).collect();
        turn.extend(z.clone().map(|qubit| Instruction::Reset { qubit }));
        out.push(turn);
        let first = out.len();
        for step in cnot_steps(self.num_qubits, &self.cnot_order[Z_CHECKS]) {
            out.push(step.into_iter().map(|(c, q)| gate("cnot", vec![q, z0 + c])).collect());
        }
        out.push(z.map(|qubit| Instruction::Measure { qubit }).collect());
        out[first].extend(x.map(|qubit| Instruction::Measure { qubit }));
        out.retain(|step| !step.is_empty());
        out
    }

    /// Holding the encoded qubits for `rounds` rounds of [`Self::extraction_steps`].
    pub fn memory_experiment(&self, rounds: usize) -> ExtractionExperiment {
        assert!(rounds > 0, "rounds must be > 0");
        let checks = [self.x_checks.clone(), self.z_checks.clone()];
        let all = checks.each_ref().map(|c| vec![true; c.len()]);
        let none = vec![Vec::new(); self.num_logical()];
        ExtractionExperiment {
            num_data: self.num_qubits,
            checks,
            round: self.extraction_steps(),
            rounds,
            known: all.clone(),
            closed: all,
            readout: [self.logical_x.clone(), self.logical_z.clone()],
            first_outcomes: [none.clone(), none],
            prepared: Vec::new(),
            measured: Vec::new(),
            remote: Vec::new(),
        }
    }
}

/// BP+OSD for one sector of a [`CircuitModel`]. Its "bits" are the distinct
/// fault mechanisms, each with its own prior.
struct SectorDecoder {
    decoder: BpOsdDecoder,
    faults: Vec<SectorFault>,
    /// The likeliest single fault behind each syndrome that one fault can cause.
    single: HashMap<Vec<usize>, usize>,
    num_observables: usize,
}

impl SectorDecoder {
    fn new(model: &CircuitModel, sector: usize) -> Self {
        let faults = model.sector_faults(sector);
        let mut checks = vec![Vec::new(); model.num_detectors[sector]];
        let mut logical_tests = vec![Vec::new(); model.num_observables[sector]];
        for (i, f) in faults.iter().enumerate() {
            f.detectors.iter().for_each(|&d| checks[d].push(i));
            f.observables.iter().for_each(|&o| logical_tests[o].push(i));
        }
        let problem = DecodingProblem { checks: ParityCheckMatrix::new(faults.len(), checks), logical_tests, logical_ops: Vec::new() };
        let mut single: HashMap<Vec<usize>, usize> = HashMap::new();
        for (i, f) in faults.iter().enumerate().filter(|(_, f)| !f.detectors.is_empty()) {
            let best = single.entry(f.detectors.clone()).or_insert(i);
            if f.p > faults[*best].p {
                *best = i;
            }
        }
        let rates = faults.iter().map(|f| f.p).collect();
        Self { decoder: BpOsdDecoder::with_rates(problem, rates, 30), num_observables: model.num_observables[sector], faults, single }
    }

    fn decode(&self, defects: &[usize]) -> Vec<bool> {
        let mut flipped = vec![false; self.num_observables];
        let mut chosen = self.decoder.decode(defects);
        if let Some(&i) = self.single.get(defects) {
            let cost = |set: &[usize]| set.iter().map(|&i| ((1.0 - self.faults[i].p) / self.faults[i].p).ln()).sum::<f64>();
            if cost(&[i]) < cost(&chosen) {
                chosen = vec![i];
            }
        }
        for i in chosen {
            self.faults[i].observables.iter().for_each(|&o| flipped[o] ^= true);
        }
        flipped
    }
}

/// A CSS code memory with its noise and decoders, ready to run shots.
pub struct CssCircuitTrial {
    model: CircuitModel,
    decoders: [SectorDecoder; 2],
}

impl CssCircuitTrial {
    pub fn new(code: &CssCode, rounds: usize, noise: &CircuitNoise) -> Self {
        let model = code.memory_experiment(rounds).noisy(noise);
        Self { decoders: [X_CHECKS, Z_CHECKS].map(|s| SectorDecoder::new(&model, s)), model }
    }

    /// One shot; true if any logical qubit is flipped after correction.
    pub fn run(&self, rng: &mut impl Rng) -> bool {
        let shots = self.model.sample(rng);
        shots.iter().zip(&self.decoders).any(|(s, d)| d.decode(&s.defects) != s.flipped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::css::{code_capacity_trial, PauliNoise};
    use crate::CheckKind;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn failures(trial: &CssCircuitTrial, shots: usize, seed: u64) -> usize {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..shots).filter(|_| trial.run(&mut rng)).count()
    }

    #[test]
    fn schedules_measure_the_checks() {
        for code in [
            CssCode::rotated_surface(3),
            CssCode::rotated_surface(4),
            CssCode::toric(3),
            CssCode::color_666(5),
            CssCode::hamming_product(),
            CssCode::bb_72(),
        ] {
            assert_eq!(code.memory_experiment(2).verify_noiseless(1), Ok(()), "{}", code.name);
        }
        // X phase, Z phase, and four steps for resets, Hadamards and the last measurement.
        assert_eq!(CssCode::rotated_surface(5).extraction_steps().len(), 12);
    }

    #[test]
    fn no_noise_means_no_failures() {
        for code in [CssCode::toric(3), CssCode::bb_72()] {
            assert_eq!(failures(&CssCircuitTrial::new(&code, 3, &CircuitNoise::default()), 50, 1), 0);
        }
    }

    /// Whether the decoder gets every single fault mechanism right.
    fn decodes_every_single_fault(t: &CssCircuitTrial) -> bool {
        t.decoders.iter().all(|d| {
            d.faults.iter().all(|f| {
                let mut want = vec![false; d.num_observables];
                f.observables.iter().for_each(|&o| want[o] = true);
                d.decode(&f.detectors) == want
            })
        })
    }

    #[test]
    fn single_faults_are_corrected_where_the_schedule_allows_it() {
        let noise = CircuitNoise::uniform(1e-3);
        for code in [CssCode::rotated_surface(3), CssCode::rotated_surface(4), CssCode::xzzx(3), CssCode::toric(3), CssCode::color_666(5)] {
            let t = CssCircuitTrial::new(&code, 3, &noise);
            assert!(t.model.corrects_single_faults(), "{}", code.name);
            assert!(decodes_every_single_fault(&t), "{}", code.name);
        }
        for code in [CssCode::hamming_product(), CssCode::bb_72()] {
            assert!(code.memory_experiment(2).noisy(&noise).corrects_single_faults(), "{}", code.name);
        }
        // Bare ancillas: in the distance-3 color code a hook error of weight 2 looks
        // like a single error on the third qubit of a weight-3 logical operator. At
        // distance 5, the two would have to add up to weight 5, and they do not.
        assert!(!CssCode::color_666(3).memory_experiment(3).noisy(&noise).corrects_single_faults());
        // The same goes for the surface code with its CNOTs in the wrong order.
        let mut bad = CssCode::rotated_surface(3);
        bad.cnot_order[0] = bad.x_checks.clone();
        assert!(!bad.memory_experiment(3).noisy(&noise).corrects_single_faults());
    }

    #[test]
    fn data_noise_alone_is_the_code_capacity_model() {
        let p = 0.09;
        let code = CssCode::toric(3);
        let t = CssCircuitTrial::new(&code, 1, &CircuitNoise { data: p, ..Default::default() });
        let noise = PauliNoise::biased(p, 0.5);
        for (sector, kind) in [(X_CHECKS, CheckKind::X), (Z_CHECKS, CheckKind::Z)] {
            // Same mechanisms: one per qubit, with the same syndrome, effect and rate.
            let pr = code.problem(kind);
            let touching = |rows: &[Vec<usize>], q| (0..rows.len()).filter(|&i| rows[i].contains(&q)).collect::<Vec<_>>();
            let mut want: Vec<_> = (0..code.num_qubits).map(|q| (touching(&pr.checks.checks, q), touching(&pr.logical_tests, q))).collect();
            want.sort();
            let faults = t.model.sector_faults(sector);
            assert!(faults.iter().all(|f| (f.p - (noise.x + noise.y)).abs() < 1e-12));
            assert_eq!(faults.into_iter().map(|f| (f.detectors, f.observables)).collect::<Vec<_>>(), want);
        }
        // And the same failure rate, within five standard deviations of the difference.
        let n = 4000;
        let [dx, dz] = [CheckKind::Z, CheckKind::X].map(|k| BpOsdDecoder::new(code.problem(k), noise.x + noise.y, 30));
        let mut rng = StdRng::seed_from_u64(2);
        let capacity = (0..n).filter(|_| code_capacity_trial(&code, &noise, &dx, &dz, &mut rng)).count() as f64 / n as f64;
        let circuit = failures(&t, n, 3) as f64 / n as f64;
        let sigma = (2.0 * capacity * (1.0 - capacity) / n as f64).sqrt();
        assert!(capacity > 0.02 && (capacity - circuit).abs() < 5.0 * sigma, "{capacity} {circuit}");
    }

    #[test]
    fn gate_faults_make_the_code_worse() {
        let code = CssCode::rotated_surface(3);
        let rate = |noise| failures(&CssCircuitTrial::new(&code, 3, &noise), 1500, 5);
        let p = 0.01;
        let phenomenological = rate(CircuitNoise { data: p, measurement: p, ..Default::default() });
        assert!(rate(CircuitNoise::uniform(p)) > 2 * phenomenological.max(5));
        assert!(rate(CircuitNoise::uniform(p / 10.0)) < rate(CircuitNoise::uniform(p)) / 10);
    }
}
