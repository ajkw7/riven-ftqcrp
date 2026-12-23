//! Physical cost of a fault-tolerant algorithm on surface-code patches.
//!
//! Follows Litinski, "A Game of Surface Codes" (2019): the algorithm is a
//! sequence of T gates (Cliffords are absorbed), each consuming one magic state
//! from 15-to-1 factories next to a data block. Logical errors follow the usual
//! fit `0.1 (p / p_th)^((d + 1) / 2)` per tile and code cycle.

use crate::magic::distill_15_to_1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataBlock {
    /// Fewest tiles, one T gate per `9 d` cycles.
    Compact,
    /// One T gate per `5 d` cycles.
    Intermediate,
    /// One T gate per `d` cycles.
    Fast,
}

impl DataBlock {
    fn tiles(self, n: usize) -> usize {
        match self {
            Self::Compact => (3 * n).div_ceil(2) + 3,
            Self::Intermediate => 2 * n + 4,
            Self::Fast => 2 * n + (8.0 * n as f64).sqrt().ceil() as usize + 1,
        }
    }

    fn rounds_per_t(self) -> usize {
        match self {
            Self::Compact => 9,
            Self::Intermediate => 5,
            Self::Fast => 1,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Algorithm {
    pub logical_qubits: usize,
    pub t_gates: u64,
    /// Toffoli gates, counted as four T gates each.
    pub toffoli_gates: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct Machine {
    pub physical_error: f64,
    pub threshold: f64,
    pub cycle_seconds: f64,
    pub block: DataBlock,
    pub factories: usize,
    /// Allowed probability that the whole run fails.
    pub failure_budget: f64,
}

impl Default for Machine {
    fn default() -> Self {
        Self { physical_error: 1e-3, threshold: 1e-2, cycle_seconds: 1e-6, block: DataBlock::Compact, factories: 1, failure_budget: 0.01 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    pub distance: usize,
    pub distillation_levels: usize,
    pub t_state_error: f64,
    pub tiles: usize,
    pub physical_qubits: usize,
    pub code_cycles: f64,
    pub seconds: f64,
    pub failure_probability: f64,
}

/// Tiles of one 15-to-1 factory, and code distances it runs for per output.
const FACTORY_TILES: usize = 11;
const FACTORY_ROUNDS: usize = 11;

pub fn logical_error_per_cycle(p: f64, threshold: f64, d: usize) -> f64 {
    0.1 * (p / threshold).powf((d as f64 + 1.0) / 2.0)
}

/// Smallest odd distance that keeps the run within its failure budget.
///
/// Half the budget goes to imperfect T states and half to the patches. A second
/// distillation level uses 15 first-level factories per second-level one, all
/// at the full distance, which overestimates the footprint of an optimised design.
pub fn estimate(a: &Algorithm, m: &Machine) -> Result<Estimate, String> {
    if a.logical_qubits == 0 || m.factories == 0 {
        return Err("need at least one logical qubit and one factory".into());
    }
    if !(m.physical_error > 0.0 && m.physical_error < m.threshold) {
        return Err(format!("physical error rate must be between 0 and the threshold {}", m.threshold));
    }
    if !(m.failure_budget > 0.0 && m.failure_budget < 1.0) || m.cycle_seconds <= 0.0 {
        return Err("failure budget must be in (0, 1) and the cycle time positive".into());
    }
    let t = a.t_gates as f64 + 4.0 * a.toffoli_gates as f64;
    let (mut levels, mut t_error, mut accept) = (0, m.physical_error, 1.0);
    while t * t_error > m.failure_budget / 2.0 {
        let d = distill_15_to_1(t_error);
        (levels, t_error, accept) = (levels + 1, d.output_error, accept * d.accept);
        if levels > 4 {
            return Err("magic states cannot be distilled to the required accuracy".into());
        }
    }
    let per_factory = (0..levels).map(|l| 15usize.pow(l)).sum::<usize>() * FACTORY_TILES;
    let tiles = m.block.tiles(a.logical_qubits) + m.factories * per_factory;
    let consume = m.block.rounds_per_t() as f64;
    let produce = if levels == 0 { 0.0 } else { FACTORY_ROUNDS as f64 / (m.factories as f64 * accept) };
    // An algorithm without T gates still needs the patches for one round of surgery.
    let steps = (t * consume.max(produce)).max(1.0);
    for d in (3..=201).step_by(2) {
        let cycles = steps * d as f64;
        let failure = cycles * tiles as f64 * logical_error_per_cycle(m.physical_error, m.threshold, d) + t * t_error;
        if failure <= m.failure_budget {
            return Ok(Estimate {
                distance: d,
                distillation_levels: levels as usize,
                t_state_error: t_error,
                tiles,
                physical_qubits: tiles * 2 * d * d,
                code_cycles: cycles,
                seconds: cycles * m.cycle_seconds,
                failure_probability: failure,
            });
        }
    }
    Err("no distance up to 201 meets the failure budget; the physical error rate is too close to threshold".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reproduces_litinskis_worked_example() {
        // 100 qubits, 10^8 T gates, p = 10^-4: 164 tiles at d = 13, about 55,000 qubits and 4 hours.
        let a = Algorithm { logical_qubits: 100, t_gates: 100_000_000, toffoli_gates: 0 };
        let e = estimate(&a, &Machine { physical_error: 1e-4, ..Default::default() }).unwrap();
        assert_eq!((e.distance, e.distillation_levels, e.tiles), (13, 1, 164));
        assert_eq!(e.physical_qubits, 55_432);
        assert!((e.seconds / 3600.0 - 4.0).abs() < 0.1, "{}", e.seconds / 3600.0);
    }

    #[test]
    fn trends() {
        let a = Algorithm { logical_qubits: 50, t_gates: 1_000_000, toffoli_gates: 1000 };
        let base = estimate(&a, &Machine::default()).unwrap();
        let better = estimate(&a, &Machine { physical_error: 1e-4, ..Default::default() }).unwrap();
        assert!(better.distance < base.distance && better.physical_qubits < base.physical_qubits);
        let faster = estimate(&a, &Machine { factories: 11, block: DataBlock::Fast, ..Default::default() }).unwrap();
        assert!(faster.seconds < base.seconds / 5.0 && faster.physical_qubits > base.physical_qubits);
    }

    #[test]
    fn impossible_requests_are_errors() {
        let a = Algorithm { logical_qubits: 5, t_gates: 10, toffoli_gates: 0 };
        assert!(estimate(&a, &Machine { physical_error: 0.02, ..Default::default() }).is_err());
        assert!(estimate(&a, &Machine { physical_error: 0.0, ..Default::default() }).is_err());
        assert!(estimate(&Algorithm { logical_qubits: 0, ..a }, &Machine::default()).is_err());
    }
}
