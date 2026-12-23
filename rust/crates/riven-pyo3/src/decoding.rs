//! Fault models with matching decoders, including the one that learns the
//! noise from syndrome data. The classes validate everything the Rust types
//! assert, so bad input raises `ValueError`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;
use riven_logical::adaptive::AdaptiveDecoder;
use riven_logical::spacetime::{Fault, FaultModel, Matcher};

use crate::{no_panic, validate_positive, validate_probability};

/// The decoders store 16 bytes for every pair of detectors, so this is 800 MB.
const MAX_DETECTORS: usize = 7_000;

/// `(detectors, flips_logical, probability)`.
type FaultTuple = (Vec<usize>, bool, f64);

#[pyclass(name = "FaultModel", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct PyFaultModel {
    pub inner: FaultModel,
}

#[pymethods]
impl PyFaultModel {
    #[new]
    fn new(num_detectors: usize, faults: Vec<FaultTuple>) -> PyResult<Self> {
        if num_detectors > MAX_DETECTORS {
            return Err(PyValueError::new_err(format!("at most {MAX_DETECTORS} detectors are supported, got {num_detectors}")));
        }
        let faults = faults
            .into_iter()
            .enumerate()
            .map(|(i, (detectors, flips_logical, p))| {
                validate_probability(p, &format!("fault {i}"))?;
                if detectors.len() > 2 {
                    return Err(PyValueError::new_err(format!("fault {i} triggers {} detectors; matching needs at most 2", detectors.len())));
                }
                check_defects(&detectors, num_detectors, &format!("fault {i}"))?;
                Ok(Fault { detectors, flips_logical, p })
            })
            .collect::<PyResult<_>>()?;
        Ok(Self { inner: FaultModel { num_detectors, faults } })
    }

    #[getter]
    fn num_detectors(&self) -> usize {
        self.inner.num_detectors
    }

    /// `[(detectors, flips_logical, probability), ...]`
    #[getter]
    fn faults(&self) -> Vec<FaultTuple> {
        self.inner.faults.iter().map(|f| (f.detectors.clone(), f.flips_logical, f.p)).collect()
    }

    /// `(defects of each shot, whether the logical outcome flipped)`.
    #[pyo3(signature = (shots, seed=0))]
    fn sample(&self, py: Python<'_>, shots: usize, seed: u64) -> PyResult<(Vec<Vec<usize>>, Vec<bool>)> {
        validate_positive(shots, "shots")?;
        no_panic(|| {
            py.detach(|| {
                let mut rng = StdRng::seed_from_u64(seed);
                (0..shots).map(|_| self.inner.sample(&mut rng)).unzip()
            })
        })
    }
}

fn check_defects(defects: &[usize], num_detectors: usize, what: &str) -> PyResult<()> {
    for (i, &d) in defects.iter().enumerate() {
        if d >= num_detectors {
            return Err(PyValueError::new_err(format!("{what}: detector {d} out of range for {num_detectors} detectors")));
        }
        if defects[..i].contains(&d) {
            return Err(PyValueError::new_err(format!("{what}: detector {d} is listed twice")));
        }
    }
    Ok(())
}

fn check_shots(shots: &[Vec<usize>], num_detectors: usize) -> PyResult<()> {
    shots.iter().enumerate().try_for_each(|(i, s)| check_defects(s, num_detectors, &format!("shot {i}")))
}

/// Minimum-weight matching with fixed weights.
#[pyclass(name = "MatchingDecoder", frozen)]
pub struct PyMatchingDecoder {
    inner: Matcher,
    num_detectors: usize,
}

#[pymethods]
impl PyMatchingDecoder {
    #[new]
    fn new(py: Python<'_>, model: &PyFaultModel) -> PyResult<Self> {
        let inner = no_panic(|| py.detach(|| Matcher::new(&model.inner)))?;
        Ok(Self { inner, num_detectors: model.inner.num_detectors })
    }

    /// Predicts whether the logical outcome flipped.
    fn decode(&self, defects: Vec<usize>) -> PyResult<bool> {
        check_defects(&defects, self.num_detectors, "decode")?;
        no_panic(|| self.inner.decode(&defects))
    }

    fn decode_batch(&self, py: Python<'_>, shots: Vec<Vec<usize>>) -> PyResult<Vec<bool>> {
        check_shots(&shots, self.num_detectors)?;
        no_panic(|| py.detach(|| shots.iter().map(|s| self.inner.decode(s)).collect()))
    }
}

/// Matching whose weights follow the fault rates seen in the syndrome data.
#[pyclass(name = "AdaptiveDecoder")]
pub struct PyAdaptiveDecoder {
    inner: AdaptiveDecoder,
    num_detectors: usize,
}

#[pymethods]
impl PyAdaptiveDecoder {
    #[new]
    #[pyo3(signature = (prior, memory_shots=4000.0, refresh=500))]
    fn new(py: Python<'_>, prior: &PyFaultModel, memory_shots: f64, refresh: usize) -> PyResult<Self> {
        if !(memory_shots >= 1.0 && memory_shots.is_finite()) {
            return Err(PyValueError::new_err(format!("memory_shots must be a finite number >= 1, got {memory_shots}")));
        }
        validate_positive(refresh, "refresh")?;
        let inner = no_panic(|| py.detach(|| AdaptiveDecoder::new(prior.inner.clone(), memory_shots, refresh)))?;
        Ok(Self { inner, num_detectors: prior.inner.num_detectors })
    }

    /// Predicts whether the logical outcome flipped, then learns from the shot.
    fn decode(&mut self, py: Python<'_>, defects: Vec<usize>) -> PyResult<bool> {
        check_defects(&defects, self.num_detectors, "decode")?;
        let inner = &mut self.inner;
        no_panic(|| py.detach(|| inner.decode(&defects)))
    }

    /// Decodes shots in order, learning from each. Nothing is learned if any shot is invalid.
    fn decode_batch(&mut self, py: Python<'_>, shots: Vec<Vec<usize>>) -> PyResult<Vec<bool>> {
        check_shots(&shots, self.num_detectors)?;
        let inner = &mut self.inner;
        no_panic(|| py.detach(|| shots.iter().map(|s| inner.decode(s)).collect()))
    }

    /// The fault model with the rates learned so far.
    fn learned(&self, py: Python<'_>) -> PyResult<PyFaultModel> {
        Ok(PyFaultModel { inner: no_panic(|| py.detach(|| self.inner.learned()))? })
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFaultModel>()?;
    m.add_class::<PyMatchingDecoder>()?;
    m.add_class::<PyAdaptiveDecoder>()?;
    Ok(())
}
