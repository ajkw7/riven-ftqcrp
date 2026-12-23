//! Shor's 9-qubit code \[\[9,1,3\]\]: the first code shown to correct an
//! arbitrary single-qubit error, built by concatenating the phase-flip code
//! (outer, 3 "blocks") with the bit-flip code (inner, 3 qubits per block).
//!
//! Layout: data qubits 0-8 in three blocks {0,1,2}, {3,4,5}, {6,7,8} (block
//! leaders 0, 3, 6); inner syndrome ancillas 9-14 (two per block, bit-flip
//! style); outer syndrome ancillas 15-16 (weight-6 X-parity between block
//! pairs, phase-flip style). 17 qubits total.

use rand::Rng;
use riven_circuit::{execute_in_shot, last_outcomes, Circuit, NoiseConfig, ShotState};
use riven_decoders::MajorityVoteDecoder3;
use riven_hardware::DeviceProfile;
use riven_stabilizer::StabilizerTableau;
use std::collections::HashMap;

const BLOCKS: [[usize; 3]; 3] = [[0, 1, 2], [3, 4, 5], [6, 7, 8]];
const LEADERS: [usize; 3] = [0, 3, 6];
const NUM_QUBITS: usize = 17;

#[derive(Debug, Clone)]
pub struct ShorTrialResult {
    pub logical_bit_in: bool,
    pub logical_bit_out: bool,
    pub inner_syndromes: [(bool, bool); 3],
    pub outer_syndrome: (bool, bool),
    pub inner_corrections: [Option<usize>; 3],
    pub outer_correction: Option<usize>,
}

impl ShorTrialResult {
    pub fn logical_error(&self) -> bool {
        self.logical_bit_in != self.logical_bit_out
    }
}

fn append_x_parity(circuit: &mut Circuit, anc: usize, qubits: &[usize]) {
    circuit.h(anc);
    for &q in qubits {
        circuit.cnot(anc, q);
    }
    circuit.h(anc);
    circuit.measure(anc);
}

/// Encodes the outer leaders' shared phase-flip-style state, spreads each
/// leader into its block via bit-flip-style CNOTs, then injects independent
/// depolarizing noise (uniformly X, Y, or Z with total probability `p`) on
/// every data qubit.
pub(crate) fn build_encode_and_noise_circuit(
    logical_bit_in: bool,
    p: f64,
    rng: &mut impl Rng,
) -> Circuit {
    let mut c = Circuit::new(NUM_QUBITS);
    if logical_bit_in {
        c.x(0);
    }
    c.cnot(0, 3).cnot(0, 6).h(0).h(3).h(6);
    for &[l, a, b] in &BLOCKS {
        c.cnot(l, a).cnot(l, b);
    }
    for block in &BLOCKS {
        for &q in block {
            if !rng.gen_bool(p) {
                continue;
            }
            let r: f64 = rng.gen();
            if r < 1.0 / 3.0 {
                c.x(q);
            } else if r < 2.0 / 3.0 {
                c.y(q);
            } else {
                c.z(q);
            }
        }
    }
    c
}

pub(crate) fn build_inner_syndrome_circuit() -> Circuit {
    let mut c = Circuit::new(NUM_QUBITS);
    for (i, block) in BLOCKS.iter().enumerate() {
        let anc0 = 9 + 2 * i;
        let anc1 = 10 + 2 * i;
        c.cnot(block[0], anc0).cnot(block[1], anc0);
        c.cnot(block[1], anc1).cnot(block[2], anc1);
        c.measure(anc0).measure(anc1);
    }
    c
}

pub(crate) fn decode_inner(
    outcomes: &HashMap<usize, u8>,
) -> ([(bool, bool); 3], [Option<usize>; 3]) {
    let mut syndromes = [(false, false); 3];
    let mut corrections = [None; 3];
    for i in 0..3 {
        let s0 = outcomes[&(9 + 2 * i)] == 1;
        let s1 = outcomes[&(10 + 2 * i)] == 1;
        syndromes[i] = (s0, s1);
        corrections[i] = MajorityVoteDecoder3
            .decode(s0, s1)
            .map(|local| BLOCKS[i][local]);
    }
    (syndromes, corrections)
}

pub(crate) fn build_inner_correction_circuit(corrections: &[Option<usize>; 3]) -> Circuit {
    let mut c = Circuit::new(NUM_QUBITS);
    for &correction in corrections {
        if let Some(q) = correction {
            c.x(q);
        }
    }
    c
}

pub(crate) fn build_outer_syndrome_circuit() -> Circuit {
    let mut c = Circuit::new(NUM_QUBITS);
    append_x_parity(&mut c, 15, &[0, 1, 2, 3, 4, 5]);
    append_x_parity(&mut c, 16, &[3, 4, 5, 6, 7, 8]);
    c
}

pub(crate) fn decode_outer(outcomes: &HashMap<usize, u8>) -> ((bool, bool), Option<usize>) {
    let s01 = outcomes[&15] == 1;
    let s12 = outcomes[&16] == 1;
    let correction = MajorityVoteDecoder3.decode(s01, s12);
    ((s01, s12), correction)
}

pub(crate) fn build_outer_correction_circuit(correction: Option<usize>) -> Circuit {
    let mut c = Circuit::new(NUM_QUBITS);
    if let Some(block_idx) = correction {
        c.z(LEADERS[block_idx]);
    }
    c
}

pub(crate) fn build_readout_circuit() -> Circuit {
    let mut c = Circuit::new(NUM_QUBITS);
    for block in &BLOCKS {
        for &q in block {
            c.h(q).measure(q);
        }
    }
    c
}

/// Each block, after inner correction, sits in a GHZ-like state
/// (|000>+/-|111>)/sqrt2; measuring all 3 qubits in the X basis gives a
/// uniformly random string of the corresponding parity, not a consistent
/// per-qubit value. The block's outer (X-basis) logical bit is that parity,
/// not a majority vote of individual qubits -- the majority vote happens one
/// level up, across the 3 blocks' parities.
pub(crate) fn decode_readout(outcomes: &HashMap<usize, u8>) -> bool {
    let mut block_parity_ones = 0u32;
    for block in &BLOCKS {
        let mut parity = 0u32;
        for &q in block {
            parity += u32::from(outcomes[&q]);
        }
        block_parity_ones += parity % 2;
    }
    block_parity_ones >= 2
}

pub fn run_shor_trial(p: f64, rng: &mut impl Rng) -> ShorTrialResult {
    let device = crate::default_device(NUM_QUBITS);
    let noise = NoiseConfig::default();
    run_shor_trial_with_noise(p, &device, &noise, rng)
}

/// Runs one full trial: encode, inject noise, inner-correct, outer-correct,
/// read out -- each phase a `Circuit` scheduled and replayed onto the
/// tableau via `execute_in_shot`, so `device`/`noise` (hardware timing,
/// crosstalk, leakage, drift, ...) apply throughout.
pub fn run_shor_trial_with_noise(
    p: f64,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    rng: &mut impl Rng,
) -> ShorTrialResult {
    assert!((0.0..=1.0).contains(&p), "p must be in [0,1]");
    let logical_bit_in = rng.gen_bool(0.5);
    let mut t = StabilizerTableau::new(NUM_QUBITS);
    let mut shot = ShotState::for_trial(NUM_QUBITS, 6);

    let encode_and_noise = build_encode_and_noise_circuit(logical_bit_in, p, rng);
    execute_in_shot(&encode_and_noise, device, noise, &mut shot, &mut t, rng);

    let inner_outcomes = last_outcomes(&execute_in_shot(
        &build_inner_syndrome_circuit().starting_round(0),
        device,
        noise,
        &mut shot,
        &mut t,
        rng,
    ));
    let (inner_syndromes, inner_corrections) = decode_inner(&inner_outcomes);
    execute_in_shot(
        &build_inner_correction_circuit(&inner_corrections),
        device,
        noise,
        &mut shot,
        &mut t,
        rng,
    );

    let outer_outcomes = last_outcomes(&execute_in_shot(
        &build_outer_syndrome_circuit(),
        device,
        noise,
        &mut shot,
        &mut t,
        rng,
    ));
    let (outer_syndrome, outer_correction) = decode_outer(&outer_outcomes);
    execute_in_shot(
        &build_outer_correction_circuit(outer_correction),
        device,
        noise,
        &mut shot,
        &mut t,
        rng,
    );

    let readout_outcomes = last_outcomes(&execute_in_shot(
        &build_readout_circuit(),
        device,
        noise,
        &mut shot,
        &mut t,
        rng,
    ));
    let logical_bit_out = decode_readout(&readout_outcomes);
    shot.assert_complete();

    ShorTrialResult {
        logical_bit_in,
        logical_bit_out,
        inner_syndromes,
        outer_syndrome,
        inner_corrections,
        outer_correction,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn no_noise_never_fails() {
        let mut rng = StdRng::seed_from_u64(31);
        for _ in 0..100 {
            let r = run_shor_trial(0.0, &mut rng);
            assert!(!r.logical_error());
            assert_eq!(r.outer_syndrome, (false, false));
            assert!(r.inner_syndromes.iter().all(|&s| s == (false, false)));
        }
    }

    #[test]
    fn low_noise_logical_error_rate_beats_physical_rate() {
        let mut rng = StdRng::seed_from_u64(32);
        let p = 0.02;
        let trials = 4_000;
        let failures = (0..trials)
            .filter(|_| run_shor_trial(p, &mut rng).logical_error())
            .count();
        let empirical = failures as f64 / trials as f64;
        // Not asserting a closed form (concatenated-code combinatorics are
        // involved); the code-level guarantee we actually care about is
        // that error correction helps: logical error rate should be well
        // below the physical rate at small p.
        assert!(
            empirical < p,
            "expected QEC to suppress errors: empirical={empirical}, physical p={p}"
        );
    }
}
