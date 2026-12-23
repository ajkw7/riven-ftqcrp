//! Computing with logical qubits.
//!
//! - [`frame`]: tracks stabilizers and logical operators through Pauli
//!   measurements, which is how every code deformation below is checked.
//! - [`patch`]: rotated surface-code patches: lattice surgery, movement, CNOT.
//! - [`braid`]: hole-pair (defect) qubits and CNOT by braiding.
//! - [`spacetime`]: noisy versions of the above as fault models with matching
//!   decoding, including seams between separate modules.
//! - [`circuit_level`]: the same operations with faults in every gate of the
//!   syndrome extraction circuit.
//! - [`adaptive`]: learns fault rates from syndrome data and re-weights the decoder.
//! - [`magic`]: 15-to-1 distillation and T-gate injection.
//! - [`resources`]: physical qubits and run time of a fault-tolerant algorithm.

pub mod adaptive;
pub mod braid;
pub mod circuit_level;
pub mod frame;
pub mod magic;
pub mod patch;
pub mod resources;
pub mod spacetime;
