//! Gate scheduling: turns a `Circuit` (program order only) into a `Schedule`
//! (absolute start times in nanoseconds, derived from a `DeviceProfile`),
//! plus derived idle-time and crosstalk-candidate views used by the noise
//! engine.
//!
//! Gate durations are looked up by exact name against the device's native
//! gate set where possible; unmatched names fall back to the arithmetic mean
//! of calibrated 1-qubit or 2-qubit gate durations on the device.

use crate::ir::{Circuit, Instruction};
use riven_hardware::DeviceProfile;

pub(crate) const TWO_QUBIT_NATIVE_NAMES: &[&str] = &["cx", "cz", "ms", "bs"];

fn representative_duration_ns(device: &DeviceProfile, two_qubit: bool) -> f64 {
    // Zero-duration entries are virtual/frame gates (e.g. a software-only
    // rz), not real timing data, so they're excluded from the average.
    let matches: Vec<f64> = device
        .gate_durations_ns
        .iter()
        .filter(|(name, &d)| {
            TWO_QUBIT_NATIVE_NAMES.contains(&name.as_str()) == two_qubit && d > 0.0
        })
        .map(|(_, &d)| d)
        .collect();
    if matches.is_empty() {
        return device
            .gate_durations_ns
            .values()
            .cloned()
            .fold(0.0, f64::max);
    }
    matches.iter().sum::<f64>() / matches.len() as f64
}

fn duration_of(instr: &Instruction, device: &DeviceProfile) -> f64 {
    match instr {
        Instruction::Gate { name, qubits } => {
            if let Some(&d) = device.gate_durations_ns.get(name) {
                d
            } else {
                representative_duration_ns(device, qubits.len() == 2)
            }
        }
        Instruction::Measure { .. } => device.readout_duration_ns,
        Instruction::Reset { .. } => representative_duration_ns(device, false),
        Instruction::Barrier { .. } | Instruction::SyndromeRound { .. } => 0.0,
    }
}

#[derive(Debug, Clone)]
pub struct ScheduledOp {
    pub instruction: Instruction,
    pub start_ns: f64,
    pub duration_ns: f64,
}

#[derive(Debug, Clone)]
pub struct Schedule {
    pub ops: Vec<ScheduledOp>,
    pub total_duration_ns: f64,
}

/// Greedy list scheduling: each instruction starts as soon as every qubit it
/// touches is free, respecting program order per qubit. A `SyndromeRound`
/// marker waits for all qubits and holds back everything after it.
pub fn schedule(circuit: &Circuit, device: &DeviceProfile) -> Schedule {
    let mut qubit_free_at = vec![0.0_f64; circuit.num_qubits];
    let mut ops = Vec::with_capacity(circuit.instructions.len());

    for instr in &circuit.instructions {
        let sync_qubits: Vec<usize> = match instr {
            Instruction::Barrier { qubits } if qubits.is_empty() => {
                (0..circuit.num_qubits).collect()
            }
            Instruction::SyndromeRound { .. } => (0..circuit.num_qubits).collect(),
            other => other.qubits(),
        };
        let start = sync_qubits
            .iter()
            .map(|&q| qubit_free_at[q])
            .fold(0.0_f64, f64::max);
        let duration = duration_of(instr, device);
        for &q in &sync_qubits {
            qubit_free_at[q] = start + duration;
        }
        ops.push(ScheduledOp {
            instruction: instr.clone(),
            start_ns: start,
            duration_ns: duration,
        });
    }

    let total_duration_ns = qubit_free_at.iter().cloned().fold(0.0_f64, f64::max);
    Schedule {
        ops,
        total_duration_ns,
    }
}

#[derive(Debug, Clone)]
pub struct IdleWindow {
    pub qubit: usize,
    pub start_ns: f64,
    pub duration_ns: f64,
}

/// Gaps in each qubit's timeline (including before its first op and after
/// its last, up to the circuit's total duration) over which idle decay applies.
pub fn idle_windows(schedule: &Schedule, num_qubits: usize) -> Vec<IdleWindow> {
    let mut per_qubit: Vec<Vec<(f64, f64)>> = vec![Vec::new(); num_qubits];
    for op in &schedule.ops {
        for q in op.instruction.qubits() {
            per_qubit[q].push((op.start_ns, op.start_ns + op.duration_ns));
        }
    }

    let mut windows = Vec::new();
    for (q, intervals) in per_qubit.iter_mut().enumerate() {
        intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut cursor = 0.0_f64;
        for &(s, e) in intervals.iter() {
            if s > cursor {
                windows.push(IdleWindow {
                    qubit: q,
                    start_ns: cursor,
                    duration_ns: s - cursor,
                });
            }
            cursor = cursor.max(e);
        }
        if schedule.total_duration_ns > cursor {
            windows.push(IdleWindow {
                qubit: q,
                start_ns: cursor,
                duration_ns: schedule.total_duration_ns - cursor,
            });
        }
    }
    windows
}

#[derive(Debug, Clone)]
pub struct CrosstalkEvent {
    pub qubit_a: usize,
    pub qubit_b: usize,
    pub start_ns: f64,
    pub end_ns: f64,
}

/// Pairs of device-adjacent qubits driven by overlapping two-qubit gates
/// (candidate sites for crosstalk noise).
pub fn detect_crosstalk(schedule: &Schedule, device: &DeviceProfile) -> Vec<CrosstalkEvent> {
    let two_qubit_ops: Vec<&ScheduledOp> = schedule
        .ops
        .iter()
        .filter(|op| Circuit::is_two_qubit(&op.instruction))
        .collect();

    let mut events = Vec::new();
    for i in 0..two_qubit_ops.len() {
        for j in (i + 1)..two_qubit_ops.len() {
            let a = two_qubit_ops[i];
            let b = two_qubit_ops[j];
            let overlap_start = a.start_ns.max(b.start_ns);
            let overlap_end = (a.start_ns + a.duration_ns).min(b.start_ns + b.duration_ns);
            if overlap_end <= overlap_start {
                continue;
            }
            for &x in &a.instruction.qubits() {
                for &y in &b.instruction.qubits() {
                    if x != y && device.are_connected(x, y) {
                        events.push(CrosstalkEvent {
                            qubit_a: x,
                            qubit_b: y,
                            start_ns: overlap_start,
                            end_ns: overlap_end,
                        });
                    }
                }
            }
        }
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_device() -> DeviceProfile {
        DeviceProfile::superconducting_transmon(1, 4)
    }

    #[test]
    fn sequential_gates_on_same_qubit_do_not_overlap() {
        let mut c = Circuit::new(2);
        c.h(0).h(0).h(0);
        let sched = schedule(&c, &test_device());
        assert_eq!(sched.ops[0].start_ns, 0.0);
        assert_eq!(sched.ops[1].start_ns, sched.ops[0].duration_ns);
        assert_eq!(
            sched.ops[2].start_ns,
            sched.ops[1].start_ns + sched.ops[1].duration_ns
        );
    }

    #[test]
    fn independent_qubits_schedule_in_parallel() {
        let mut c = Circuit::new(2);
        c.h(0).h(1);
        let sched = schedule(&c, &test_device());
        assert_eq!(sched.ops[0].start_ns, 0.0);
        assert_eq!(sched.ops[1].start_ns, 0.0);
    }

    #[test]
    fn round_markers_keep_their_place_in_the_program() {
        let mut c = Circuit::new(3);
        c.h(0).h(0).cnot(0, 1).syndrome_round(1).h(2).h(0);
        let sched = schedule(&c, &test_device());
        let marker = sched.ops[3].start_ns;
        assert!(marker > 0.0);
        assert!(sched.ops[..3].iter().all(|op| op.start_ns + op.duration_ns <= marker));
        assert!(sched.ops[4..].iter().all(|op| op.start_ns >= marker));

        // In front of a circuit it changes nothing.
        let mut plain = Circuit::new(3);
        plain.h(0).cnot(0, 1).h(2);
        let marked = schedule(&plain.clone().starting_round(0), &test_device());
        let starts = |s: &Schedule| s.ops.iter().map(|op| op.start_ns).collect::<Vec<_>>();
        assert_eq!(starts(&marked)[1..], starts(&schedule(&plain, &test_device()))[..]);
    }

    #[test]
    fn idle_windows_cover_full_duration() {
        let mut c = Circuit::new(2);
        c.h(0);
        c.cnot(0, 1);
        let device = test_device();
        let sched = schedule(&c, &device);
        let windows = idle_windows(&sched, 2);
        // qubit 1 should have exactly one idle window before the CNOT starts.
        let q1_windows: Vec<&IdleWindow> = windows.iter().filter(|w| w.qubit == 1).collect();
        assert_eq!(q1_windows.len(), 1);
        assert_eq!(q1_windows[0].duration_ns, sched.ops[0].duration_ns);
    }

    #[test]
    fn crosstalk_detected_for_adjacent_simultaneous_two_qubit_gates() {
        let mut c = Circuit::new(4);
        c.cnot(0, 1);
        c.cnot(2, 3);
        let device = DeviceProfile::superconducting_transmon(1, 4); // linear-ish 1x4 -> adjacency 0-1,1-2,2-3
        let sched = schedule(&c, &device);
        let events = detect_crosstalk(&sched, &device);
        assert!(events
            .iter()
            .any(|e| (e.qubit_a == 1 && e.qubit_b == 2) || (e.qubit_a == 2 && e.qubit_b == 1)));
    }
}
