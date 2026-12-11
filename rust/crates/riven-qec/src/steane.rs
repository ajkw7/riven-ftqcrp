//! Steane's \[\[7,1,3\]\] code: a CSS code built from the classical \[7,4,3\]
//! Hamming code, using the same parity-check matrix H for both the X-type
//! and Z-type stabilizers (H is self-orthogonal over GF(2): every pair of
//! rows has even overlap, so all six stabilizers commute). H's columns are
//! the nonzero 3-bit strings 1..7 in order, so decoding a 3-bit syndrome is
//! just reading it as a binary integer -- no lookup table needed, unlike a
//! general CSS code.
//!
//! Layout: data qubits 0-6; X-check ancillas 7-9 (detect Z errors); Z-check
//! ancillas 10-12 (detect X errors). 13 qubits total. Each check's data
//! qubits are one row of H, read off its columns' 3-bit values.

use rand::Rng;
use riven_circuit::{execute_on_tableau, last_outcomes, Circuit, NoiseConfig};
use riven_hardware::DeviceProfile;
use riven_stabilizer::StabilizerTableau;
use std::collections::HashMap;

const NUM_QUBITS: usize = 13;
const NUM_DATA: usize = 7;

/// Row `k`'s data qubits: 0-indexed positions whose (1-indexed) column value
/// has bit `2-k` set, i.e. row 0 = bit 2 (values 4-7), row 1 = bit 1 (values
/// 2,3,6,7), row 2 = bit 0 (values 1,3,5,7).
const CHECKS: [[usize; 4]; 3] = [[3, 4, 5, 6], [1, 2, 5, 6], [0, 2, 4, 6]];

#[derive(Debug, Clone, Copy)]
pub struct SteaneTrialResult {
    pub logical_bit_in: bool,
    pub logical_bit_out: bool,
    pub x_syndrome: (bool, bool, bool),
    pub z_syndrome: (bool, bool, bool),
    pub x_correction: Option<usize>,
    pub z_correction: Option<usize>,
}

impl SteaneTrialResult {
    pub fn logical_error(&self) -> bool {
        self.logical_bit_in != self.logical_bit_out
    }
}

/// Resets the ancilla before use: it's reused across the prep round and
/// the main syndrome round, and a stale post-measurement state would XOR
/// its own history into the next reading instead of reporting the current
/// check parity.
fn append_x_check(circuit: &mut Circuit, anc: usize, row: usize) {
    circuit.reset(anc);
    circuit.h(anc);
    for &q in &CHECKS[row] {
        circuit.cnot(anc, q);
    }
    circuit.h(anc);
    circuit.measure(anc);
}

fn append_z_check(circuit: &mut Circuit, anc: usize, row: usize) {
    circuit.reset(anc);
    for &q in &CHECKS[row] {
        circuit.cnot(q, anc);
    }
    circuit.measure(anc);
}

pub(crate) fn build_prep_syndrome_circuit() -> Circuit {
    let mut c = Circuit::new(NUM_QUBITS);
    for row in 0..3 {
        append_x_check(&mut c, 7 + row, row);
    }
    c
}

/// Reads a 3-bit syndrome as a binary integer (row 0 = MSB) and returns the
/// 0-indexed data qubit whose Hamming-code column matches it, or `None` for
/// an all-zero (no-error) syndrome.
pub(crate) fn decode_hamming(s: (bool, bool, bool)) -> Option<usize> {
    let value = (usize::from(s.0) << 2) | (usize::from(s.1) << 1) | usize::from(s.2);
    if value == 0 {
        None
    } else {
        Some(value - 1)
    }
}

pub(crate) fn read_x_syndrome(outcomes: &HashMap<usize, u8>) -> (bool, bool, bool) {
    (outcomes[&7] == 1, outcomes[&8] == 1, outcomes[&9] == 1)
}

pub(crate) fn read_z_syndrome(outcomes: &HashMap<usize, u8>) -> (bool, bool, bool) {
    (outcomes[&10] == 1, outcomes[&11] == 1, outcomes[&12] == 1)
}

pub(crate) fn build_z_correction_circuit(correction: Option<usize>) -> Circuit {
    let mut c = Circuit::new(NUM_QUBITS);
    if let Some(q) = correction {
        c.z(q);
    }
    c
}

pub(crate) fn build_full_correction_circuit(
    x_correction: Option<usize>,
    z_correction: Option<usize>,
) -> Circuit {
    let mut c = Circuit::new(NUM_QUBITS);
    if let Some(q) = x_correction {
        c.x(q);
    }
    if let Some(q) = z_correction {
        c.z(q);
    }
    c
}

pub(crate) fn build_logical_x_and_noise_circuit(
    logical_bit_in: bool,
    p: f64,
    rng: &mut impl Rng,
) -> Circuit {
    debug_assert!((0.0..=1.0).contains(&p), "p must be in [0,1]");
    let mut c = Circuit::new(NUM_QUBITS);
    if logical_bit_in {
        for q in 0..NUM_DATA {
            c.x(q);
        }
    }
    for q in 0..NUM_DATA {
        if rng.gen_bool(p) {
            c.x(q);
        }
        if rng.gen_bool(p) {
            c.z(q);
        }
    }
    c
}

pub(crate) fn build_syndrome_circuit() -> Circuit {
    let mut c = Circuit::new(NUM_QUBITS);
    for row in 0..3 {
        append_x_check(&mut c, 7 + row, row);
    }
    for row in 0..3 {
        append_z_check(&mut c, 10 + row, row);
    }
    c
}

pub(crate) fn build_readout_circuit() -> Circuit {
    let mut c = Circuit::new(NUM_QUBITS);
    for q in 0..NUM_DATA {
        c.measure(q);
    }
    c
}

pub(crate) fn decode_readout(outcomes: &HashMap<usize, u8>) -> bool {
    let parity: u32 = (0..NUM_DATA).map(|q| u32::from(outcomes[&q])).sum();
    parity % 2 == 1
}

pub fn run_steane_trial(p: f64, rng: &mut impl Rng) -> SteaneTrialResult {
    let device = crate::default_device(NUM_QUBITS);
    let noise = NoiseConfig::default();
    run_steane_trial_with_noise(p, &device, &noise, rng)
}

/// Prepares |0_L> by measuring the X-stabilizers on |0>^7 (already a +1
/// eigenstate of every Z-stabilizer) and Z-correcting via the Hamming
/// decode, injects independent per-qubit X and Z noise at rate `p`,
/// measures both stabilizer types, corrects, then reads out the logical
/// bit as the transversal Z-basis parity -- each phase a `Circuit` run
/// through `execute_on_tableau` against the same live tableau.
pub fn run_steane_trial_with_noise(
    p: f64,
    device: &DeviceProfile,
    noise: &NoiseConfig,
    rng: &mut impl Rng,
) -> SteaneTrialResult {
    assert!((0.0..=1.0).contains(&p), "p must be in [0,1]");
    let mut t = StabilizerTableau::new(NUM_QUBITS);

    let prep_outcomes = last_outcomes(&execute_on_tableau(
        &build_prep_syndrome_circuit(),
        device,
        noise,
        &mut t,
        rng,
    ));
    let prep_syndrome = read_x_syndrome(&prep_outcomes);
    execute_on_tableau(
        &build_z_correction_circuit(decode_hamming(prep_syndrome)),
        device,
        noise,
        &mut t,
        rng,
    );

    let logical_bit_in = rng.gen_bool(0.5);
    let noise_circuit = build_logical_x_and_noise_circuit(logical_bit_in, p, rng);
    execute_on_tableau(&noise_circuit, device, noise, &mut t, rng);

    let outcomes = last_outcomes(&execute_on_tableau(
        &build_syndrome_circuit(),
        device,
        noise,
        &mut t,
        rng,
    ));
    let x_syndrome = read_x_syndrome(&outcomes);
    let z_syndrome = read_z_syndrome(&outcomes);
    let z_correction = decode_hamming(x_syndrome);
    let x_correction = decode_hamming(z_syndrome);
    execute_on_tableau(
        &build_full_correction_circuit(x_correction, z_correction),
        device,
        noise,
        &mut t,
        rng,
    );

    let readout_outcomes = last_outcomes(&execute_on_tableau(
        &build_readout_circuit(),
        device,
        noise,
        &mut t,
        rng,
    ));
    let logical_bit_out = decode_readout(&readout_outcomes);

    SteaneTrialResult {
        logical_bit_in,
        logical_bit_out,
        x_syndrome,
        z_syndrome,
        x_correction,
        z_correction,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn state_prep_produces_a_valid_stabilizer_state() {
        let mut rng = StdRng::seed_from_u64(41);
        let device = crate::default_device(NUM_QUBITS);
        let noise = NoiseConfig::default();
        let mut t = StabilizerTableau::new(NUM_QUBITS);
        let prep_outcomes = last_outcomes(&execute_on_tableau(
            &build_prep_syndrome_circuit(),
            &device,
            &noise,
            &mut t,
            &mut rng,
        ));
        let prep_syndrome = read_x_syndrome(&prep_outcomes);
        execute_on_tableau(
            &build_z_correction_circuit(decode_hamming(prep_syndrome)),
            &device,
            &noise,
            &mut t,
            &mut rng,
        );

        let check_outcomes = last_outcomes(&execute_on_tableau(
            &build_syndrome_circuit(),
            &device,
            &noise,
            &mut t,
            &mut rng,
        ));
        assert_eq!(read_x_syndrome(&check_outcomes), (false, false, false));
        assert_eq!(read_z_syndrome(&check_outcomes), (false, false, false));
    }

    #[test]
    fn no_noise_never_fails() {
        let mut rng = StdRng::seed_from_u64(42);
        for _ in 0..200 {
            let r = run_steane_trial(0.0, &mut rng);
            assert!(!r.logical_error());
            assert_eq!(r.x_syndrome, (false, false, false));
            assert_eq!(r.z_syndrome, (false, false, false));
        }
    }

    #[test]
    fn single_qubit_error_is_always_corrected() {
        let device = crate::default_device(NUM_QUBITS);
        let noise = NoiseConfig::default();
        for target in 0..NUM_DATA {
            for pauli in ["x", "z"] {
                let mut rng = StdRng::seed_from_u64(43);
                let mut t = StabilizerTableau::new(NUM_QUBITS);
                let prep_outcomes = last_outcomes(&execute_on_tableau(
                    &build_prep_syndrome_circuit(),
                    &device,
                    &noise,
                    &mut t,
                    &mut rng,
                ));
                let prep_syndrome = read_x_syndrome(&prep_outcomes);
                execute_on_tableau(
                    &build_z_correction_circuit(decode_hamming(prep_syndrome)),
                    &device,
                    &noise,
                    &mut t,
                    &mut rng,
                );

                let mut inject = Circuit::new(NUM_QUBITS);
                if pauli == "x" {
                    inject.x(target);
                } else {
                    inject.z(target);
                }
                execute_on_tableau(&inject, &device, &noise, &mut t, &mut rng);

                let outcomes = last_outcomes(&execute_on_tableau(
                    &build_syndrome_circuit(),
                    &device,
                    &noise,
                    &mut t,
                    &mut rng,
                ));
                let x_syndrome = read_x_syndrome(&outcomes);
                let z_syndrome = read_z_syndrome(&outcomes);
                let z_correction = decode_hamming(x_syndrome);
                let x_correction = decode_hamming(z_syndrome);
                execute_on_tableau(
                    &build_full_correction_circuit(x_correction, z_correction),
                    &device,
                    &noise,
                    &mut t,
                    &mut rng,
                );

                let readout_outcomes = last_outcomes(&execute_on_tableau(
                    &build_readout_circuit(),
                    &device,
                    &noise,
                    &mut t,
                    &mut rng,
                ));
                assert!(
                    !decode_readout(&readout_outcomes),
                    "pauli={pauli}, target={target}"
                );
            }
        }
    }

    #[test]
    fn low_noise_logical_error_rate_beats_physical_rate() {
        let mut rng = StdRng::seed_from_u64(44);
        let p = 0.02;
        let trials = 4_000;
        let failures = (0..trials)
            .filter(|_| run_steane_trial(p, &mut rng).logical_error())
            .count();
        let empirical = failures as f64 / trials as f64;
        assert!(
            empirical < p,
            "expected QEC to suppress errors: empirical={empirical}, physical p={p}"
        );
    }
}
