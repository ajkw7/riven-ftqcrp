//! Hardware calibration profiles.
//!
//! A `DeviceProfile` is a static snapshot of everything the noise engine and
//! circuit scheduler need to turn an abstract circuit into a realistic,
//! technology-specific execution: per-gate durations, relaxation/dephasing
//! times, fidelities, qubit connectivity, and native gate set. Presets below
//! are literature-informed order-of-magnitude values for each qubit
//! modality, not calibration data from a real device.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Durations in nanoseconds, times in microseconds, frequencies in GHz,
/// and temperature in millikelvin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceProfile {
    pub name: String,
    pub num_qubits: usize,

    /// Duration of each native gate, in nanoseconds.
    pub gate_durations_ns: HashMap<String, f64>,
    pub readout_duration_ns: f64,

    /// Per-qubit T1 (energy relaxation) and T2 (dephasing), in microseconds.
    /// Uniform across qubits in a preset; per-qubit overrides go in
    /// `t1_us_overrides` / `t2_us_overrides`.
    pub t1_us: f64,
    pub t2_us: f64,
    pub t1_us_overrides: HashMap<usize, f64>,
    pub t2_us_overrides: HashMap<usize, f64>,

    /// Qubit frequency in GHz, uniform with per-qubit overrides (frequency
    /// spread matters for crosstalk and frequency-collision modeling).
    pub frequency_ghz: f64,
    pub frequency_ghz_overrides: HashMap<usize, f64>,

    /// Average fidelity per native gate (1-qubit and 2-qubit entries keyed
    /// by gate name), plus readout and reset fidelity.
    pub gate_fidelities: HashMap<String, f64>,
    pub measurement_fidelity: f64,
    pub reset_fidelity: f64,

    /// Undirected qubit connectivity graph (which qubit pairs support a
    /// native 2-qubit gate).
    pub connectivity: Vec<(usize, usize)>,

    pub temperature_mk: f64,
    pub native_gate_set: Vec<String>,

    /// Timing jitter (standard deviation, ns) applied to pulse start times --
    /// feeds the pulse-error noise model.
    pub pulse_timing_jitter_ns: f64,
}

impl DeviceProfile {
    pub fn t1_us(&self, qubit: usize) -> f64 {
        assert!(
            qubit < self.num_qubits,
            "qubit {qubit} out of range for device with {} qubits",
            self.num_qubits
        );
        *self.t1_us_overrides.get(&qubit).unwrap_or(&self.t1_us)
    }

    pub fn t2_us(&self, qubit: usize) -> f64 {
        assert!(
            qubit < self.num_qubits,
            "qubit {qubit} out of range for device with {} qubits",
            self.num_qubits
        );
        *self.t2_us_overrides.get(&qubit).unwrap_or(&self.t2_us)
    }

    pub fn frequency_ghz(&self, qubit: usize) -> f64 {
        assert!(
            qubit < self.num_qubits,
            "qubit {qubit} out of range for device with {} qubits",
            self.num_qubits
        );
        *self
            .frequency_ghz_overrides
            .get(&qubit)
            .unwrap_or(&self.frequency_ghz)
    }

    pub fn gate_duration_ns(&self, gate: &str) -> f64 {
        *self.gate_durations_ns.get(gate).unwrap_or_else(|| {
            panic!(
                "no duration calibrated for gate '{gate}' on device '{}'",
                self.name
            )
        })
    }

    /// Unlike `gate_duration_ns`, an uncalibrated gate here is not an error:
    /// zero-duration virtual gates (e.g. `"id"`) are intentionally absent
    /// from `gate_fidelities` and default to perfect fidelity, since a gate
    /// that never actually executes on hardware has no error to calibrate.
    pub fn gate_fidelity(&self, gate: &str) -> f64 {
        *self.gate_fidelities.get(gate).unwrap_or(&1.0)
    }

    pub fn are_connected(&self, a: usize, b: usize) -> bool {
        self.connectivity
            .iter()
            .any(|&(x, y)| (x, y) == (a, b) || (x, y) == (b, a))
    }

    /// Neighbors of `qubit` in the connectivity graph.
    pub fn neighbors(&self, qubit: usize) -> Vec<usize> {
        let mut out = HashSet::new();
        for &(a, b) in &self.connectivity {
            if a == qubit {
                out.insert(b);
            } else if b == qubit {
                out.insert(a);
            }
        }
        let mut v: Vec<usize> = out.into_iter().collect();
        v.sort_unstable();
        v
    }

    fn linear_chain(n: usize) -> Vec<(usize, usize)> {
        (0..n.saturating_sub(1)).map(|i| (i, i + 1)).collect()
    }

    fn square_lattice(rows: usize, cols: usize) -> Vec<(usize, usize)> {
        let idx = |r: usize, c: usize| r * cols + c;
        let mut edges = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                if c + 1 < cols {
                    edges.push((idx(r, c), idx(r, c + 1)));
                }
                if r + 1 < rows {
                    edges.push((idx(r, c), idx(r + 1, c)));
                }
            }
        }
        edges
    }

    fn all_to_all(n: usize) -> Vec<(usize, usize)> {
        let mut edges = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                edges.push((i, j));
            }
        }
        edges
    }

    /// A superconducting-transmon-style device: fixed-frequency fixed
    /// coupling on a square lattice, fast (10s of ns) gates, T1/T2 in the
    /// 50-150us range, moderate connectivity.
    pub fn superconducting_transmon(rows: usize, cols: usize) -> Self {
        assert!(
            rows > 0 && cols > 0,
            "superconducting_transmon: rows and cols must both be > 0"
        );
        let n = rows * cols;
        let mut gate_durations_ns = HashMap::new();
        gate_durations_ns.insert("id".into(), 0.0);
        gate_durations_ns.insert("x".into(), 20.0);
        gate_durations_ns.insert("sx".into(), 20.0);
        gate_durations_ns.insert("rz".into(), 0.0);
        gate_durations_ns.insert("cx".into(), 300.0);

        let mut gate_fidelities = HashMap::new();
        gate_fidelities.insert("x".into(), 0.9995);
        gate_fidelities.insert("sx".into(), 0.9995);
        gate_fidelities.insert("rz".into(), 0.99999);
        gate_fidelities.insert("cx".into(), 0.995);

        Self {
            name: format!("superconducting_transmon_{rows}x{cols}"),
            num_qubits: n,
            gate_durations_ns,
            readout_duration_ns: 800.0,
            t1_us: 100.0,
            t2_us: 80.0,
            t1_us_overrides: HashMap::new(),
            t2_us_overrides: HashMap::new(),
            frequency_ghz: 5.0,
            frequency_ghz_overrides: HashMap::new(),
            gate_fidelities,
            measurement_fidelity: 0.98,
            reset_fidelity: 0.995,
            connectivity: Self::square_lattice(rows, cols),
            temperature_mk: 15.0,
            native_gate_set: vec![
                "id".into(),
                "x".into(),
                "sx".into(),
                "rz".into(),
                "cx".into(),
            ],
            pulse_timing_jitter_ns: 0.5,
        }
    }

    /// A trapped-ion-style device: all-to-all connectivity, slow (10s of
    /// us) gates, very long T1/T2 (seconds), high fidelity.
    pub fn trapped_ion(n: usize) -> Self {
        assert!(n > 0, "trapped_ion: n must be > 0");
        let mut gate_durations_ns = HashMap::new();
        gate_durations_ns.insert("rx".into(), 5_000.0);
        gate_durations_ns.insert("rz".into(), 0.0);
        gate_durations_ns.insert("ms".into(), 200_000.0); // Molmer-Sorensen entangling gate

        let mut gate_fidelities = HashMap::new();
        gate_fidelities.insert("rx".into(), 0.9999);
        gate_fidelities.insert("rz".into(), 0.99999);
        gate_fidelities.insert("ms".into(), 0.99);

        Self {
            name: format!("trapped_ion_{n}"),
            num_qubits: n,
            gate_durations_ns,
            readout_duration_ns: 300_000.0,
            t1_us: 10_000_000.0,
            t2_us: 1_000_000.0,
            t1_us_overrides: HashMap::new(),
            t2_us_overrides: HashMap::new(),
            frequency_ghz: 0.001, // hyperfine qubit, MHz-scale splitting
            frequency_ghz_overrides: HashMap::new(),
            gate_fidelities,
            measurement_fidelity: 0.997,
            reset_fidelity: 0.999,
            connectivity: Self::all_to_all(n),
            temperature_mk: 0.1,
            native_gate_set: vec!["rx".into(), "rz".into(), "ms".into()],
            pulse_timing_jitter_ns: 50.0,
        }
    }

    /// A neutral-atom-style device: reconfigurable (approximated here as
    /// all-to-all) connectivity via optical tweezers, us-scale gates,
    /// Rydberg-blockade entangling gates.
    pub fn neutral_atom(n: usize) -> Self {
        assert!(n > 0, "neutral_atom: n must be > 0");
        let mut gate_durations_ns = HashMap::new();
        gate_durations_ns.insert("rx".into(), 1_000.0);
        gate_durations_ns.insert("rz".into(), 0.0);
        gate_durations_ns.insert("cz".into(), 400.0);

        let mut gate_fidelities = HashMap::new();
        gate_fidelities.insert("rx".into(), 0.999);
        gate_fidelities.insert("rz".into(), 0.9999);
        gate_fidelities.insert("cz".into(), 0.995);

        Self {
            name: format!("neutral_atom_{n}"),
            num_qubits: n,
            gate_durations_ns,
            readout_duration_ns: 20_000.0,
            t1_us: 1_500.0,
            t2_us: 800.0,
            t1_us_overrides: HashMap::new(),
            t2_us_overrides: HashMap::new(),
            frequency_ghz: 6.8, // caesium hyperfine ground-state splitting order of magnitude
            frequency_ghz_overrides: HashMap::new(),
            gate_fidelities,
            measurement_fidelity: 0.99,
            reset_fidelity: 0.99,
            connectivity: Self::all_to_all(n),
            temperature_mk: 1e-4, // laser-cooled to uK, expressed in mK
            native_gate_set: vec!["rx".into(), "rz".into(), "cz".into()],
            pulse_timing_jitter_ns: 5.0,
        }
    }

    /// A spin-qubit (silicon quantum dot) style device: nearest-neighbor
    /// connectivity, fast electrical gates, short-ish T2 dominated by
    /// charge noise unless isotopically purified.
    pub fn spin_qubit(n: usize) -> Self {
        assert!(n > 0, "spin_qubit: n must be > 0");
        let mut gate_durations_ns = HashMap::new();
        gate_durations_ns.insert("x".into(), 50.0);
        gate_durations_ns.insert("rz".into(), 0.0);
        gate_durations_ns.insert("cz".into(), 100.0);

        let mut gate_fidelities = HashMap::new();
        gate_fidelities.insert("x".into(), 0.999);
        gate_fidelities.insert("rz".into(), 0.9999);
        gate_fidelities.insert("cz".into(), 0.99);

        Self {
            name: format!("spin_qubit_{n}"),
            num_qubits: n,
            gate_durations_ns,
            readout_duration_ns: 2_000.0,
            t1_us: 1_000.0,
            t2_us: 50.0,
            t1_us_overrides: HashMap::new(),
            t2_us_overrides: HashMap::new(),
            frequency_ghz: 18.0,
            frequency_ghz_overrides: HashMap::new(),
            gate_fidelities,
            measurement_fidelity: 0.97,
            reset_fidelity: 0.98,
            connectivity: Self::linear_chain(n),
            temperature_mk: 100.0,
            native_gate_set: vec!["x".into(), "rz".into(), "cz".into()],
            pulse_timing_jitter_ns: 1.0,
        }
    }

    /// A photonic-style device with all-to-all interferometer connectivity,
    /// long effective T1/T2 (photons are detected rather than held), and
    /// detection-dominated readout error.
    pub fn photonic(n: usize) -> Self {
        assert!(n > 0, "photonic: n must be > 0");
        let mut gate_durations_ns = HashMap::new();
        gate_durations_ns.insert("phase_shift".into(), 1.0);
        gate_durations_ns.insert("bs".into(), 1.0); // beamsplitter

        let mut gate_fidelities = HashMap::new();
        gate_fidelities.insert("phase_shift".into(), 0.9999);
        gate_fidelities.insert("bs".into(), 0.999);

        Self {
            name: format!("photonic_{n}"),
            num_qubits: n,
            gate_durations_ns,
            readout_duration_ns: 1.0,
            t1_us: 1e6,
            t2_us: 1e6,
            t1_us_overrides: HashMap::new(),
            t2_us_overrides: HashMap::new(),
            frequency_ghz: 400_000.0, // ~750nm optical photon
            frequency_ghz_overrides: HashMap::new(),
            gate_fidelities,
            measurement_fidelity: 0.9,
            reset_fidelity: 1.0,
            connectivity: Self::all_to_all(n),
            temperature_mk: 293_000.0, // room temperature
            native_gate_set: vec!["phase_shift".into(), "bs".into()],
            pulse_timing_jitter_ns: 0.01,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn superconducting_lattice_connectivity() {
        let dev = DeviceProfile::superconducting_transmon(2, 3);
        assert_eq!(dev.num_qubits, 6);
        assert!(dev.are_connected(0, 1));
        assert!(dev.are_connected(0, 3));
        assert!(!dev.are_connected(0, 4));
        assert_eq!(dev.neighbors(0), vec![1, 3]);
    }

    #[test]
    fn trapped_ion_is_all_to_all() {
        let dev = DeviceProfile::trapped_ion(5);
        assert_eq!(dev.connectivity.len(), 5 * 4 / 2);
        for q in 0..5 {
            assert_eq!(dev.neighbors(q).len(), 4);
        }
    }

    #[test]
    fn per_qubit_overrides_fall_back_to_uniform() {
        let mut dev = DeviceProfile::spin_qubit(3);
        assert_eq!(dev.t1_us(0), dev.t1_us);
        dev.t1_us_overrides.insert(0, 5.0);
        assert_eq!(dev.t1_us(0), 5.0);
        assert_eq!(dev.t1_us(1), dev.t1_us);
    }

    #[test]
    fn all_presets_construct_and_report_gate_durations() {
        for dev in [
            DeviceProfile::superconducting_transmon(3, 3),
            DeviceProfile::trapped_ion(4),
            DeviceProfile::neutral_atom(4),
            DeviceProfile::spin_qubit(4),
            DeviceProfile::photonic(4),
        ] {
            for gate in dev.native_gate_set.clone() {
                let _ = dev.gate_duration_ns(&gate);
                assert!(dev.gate_fidelity(&gate) > 0.0 && dev.gate_fidelity(&gate) <= 1.0);
            }
        }
    }
}
