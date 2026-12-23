//! Pure-state circuit simulation beyond the Clifford group: a dense state
//! vector, a matrix-product-state (MPS) simulator, and automatic dispatch
//! between them and the stabilizer tableau.

use nalgebra::Complex;

pub mod dispatch;
pub mod gates;
pub mod mps;
pub mod statevector;
mod svd;

pub use dispatch::{run_circuit, select_backend, trace_circuit, Backend, BackendChoice, RunResult, SimOptions, Step};
pub use mps::{Mps, MpsOptions};
pub use statevector::StateVector;

pub type C64 = Complex<f64>;
