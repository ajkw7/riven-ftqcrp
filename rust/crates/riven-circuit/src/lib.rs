//! Circuit compiler, scheduler, and noisy circuit simulator.
//! `ir` defines a backend-agnostic circuit; `schedule` turns it into
//! device-timed operations plus idle-window and crosstalk-candidate views;
//! `noise` replays a scheduled circuit onto a stabilizer tableau while
//! injecting configured hardware noise effects.

pub mod ir;
pub mod noise;
pub mod schedule;

pub use ir::{Circuit, Instruction};
pub use noise::{
    execute_on_tableau, last_outcomes, CorrelatedErrorGroup, ExecutionResult, NoiseConfig,
};
pub use schedule::{
    detect_crosstalk, idle_windows, schedule, CrosstalkEvent, IdleWindow, Schedule, ScheduledOp,
};
