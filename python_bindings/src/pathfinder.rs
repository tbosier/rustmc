//! `PathfinderResult`: the Python view of a core `ModelPathfinder`, and the
//! `init=` argument the sampling entry points share.
use crate::generic_results;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rustmc_core::model::ModelPathfinder;
use rustmc_core::pathfinder::PathfinderConfig;
use rustmc_core::psis::TailFit;
use std::sync::Arc;

/// How chains start: at random (`None`), at the caller's positions, or at
/// Pathfinder draws (`"pathfinder"`).
pub(crate) enum Init {
    Random,
    Positions(Vec<Vec<f64>>),
    Pathfinder,
}

impl Init {
    pub(crate) fn parse(value: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let Some(value) = value else {
            return Ok(Self::Random);
        };
        if value.is_none() {
            return Ok(Self::Random);
        }
        if let Ok(text) = value.extract::<String>() {
            return match text.as_str() {
                "pathfinder" => Ok(Self::Pathfinder),
                _ => Err(PyValueError::new_err(format!(
                    "init must be None, \"pathfinder\", or one unconstrained vector per chain; \
                     got {text:?}"
                ))),
            };
        }
        // As pyo3's own argument extraction does, an error of exactly type
        // TypeError gets the argument's name, and any other error (an
        // OverflowError from a huge int, or a TypeError subclass) passes
        // through unchanged.
        let py = value.py();
        match value.extract::<Vec<Vec<f64>>>() {
            Ok(positions) => Ok(Self::Positions(positions)),
            Err(error) if error.get_type(py).is(py.get_type::<PyTypeError>()) => {
                let remapped = PyTypeError::new_err(format!(
                    "argument 'init': expected None, \"pathfinder\", or one unconstrained \
                     vector per chain ({error})"
                ));
                remapped.set_cause(py, error.cause(py));
                Err(remapped)
            }
            Err(error) => Err(error),
        }
    }
}

/// Pathfinder settings for `init="pathfinder"`: Stan's defaults with the
/// fit's seed and thread count. Pathfinder's streams are keyed apart from
/// the sampler's, so sharing the seed does not correlate them.
pub(crate) fn init_config(seed: u64, threads: usize) -> PathfinderConfig {
    PathfinderConfig {
        seed,
        num_threads: threads,
        ..Default::default()
    }
}

/// Draws and diagnostics of a Pathfinder run, from
/// `CompiledModel.pathfinder()`.
#[pyclass(name = "PathfinderResult", frozen, module = "rustmc")]
#[derive(Clone)]
pub(crate) struct PyPathfinderResult {
    pub(crate) inner: Arc<ModelPathfinder>,
}

#[pymethods]
impl PyPathfinderResult {
    /// Reported parameter names, in the order of `get_samples()`.
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.samples.param_names.clone()
    }

    /// `{name: array(draws,)}` on the constrained scale.
    fn get_samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        generic_results::samples_flat(&self.inner.samples, py)
    }

    /// `(draws, n_unconstrained)` array of the raw sampler-space draws, in
    /// `CompiledModel.param_names` order.
    fn get_unconstrained<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let draws = &self.inner.result.draws;
        let n = self.inner.result.param_names.len();
        let flat: Vec<f64> = draws.iter().flatten().copied().collect();
        let array = ndarray::Array2::from_shape_vec((draws.len(), n), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(array.into_pyarray(py).into_any())
    }

    fn mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let samples = &self.inner.samples;
        generic_results::named_values(py, &samples.param_names, samples.mean())
    }

    fn std<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let samples = &self.inner.samples;
        generic_results::named_values(py, &samples.param_names, samples.std())
    }

    /// `log p` at each draw (unnormalized), `-inf` outside the support.
    #[getter]
    fn log_density<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.result.log_density.clone())
    }

    /// Each draw's log density under the approximation that produced it.
    #[getter]
    fn log_approx_density<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.result.log_approx_density.clone())
    }

    /// The path each draw came from.
    #[getter]
    fn draw_path(&self) -> Vec<usize> {
        self.inner.result.draw_path.clone()
    }

    /// The k-hat of the pooled importance ratios, or None when the tail fit
    /// was not possible (see `pareto_k_tail`).
    #[getter]
    fn pareto_k(&self) -> Option<f64> {
        self.inner.result.pareto_k
    }

    /// Why `pareto_k` is or is not available: `"fitted"`, `"no_tail"` (the
    /// largest importance ratios are equal), `"too_short"` or
    /// `"fit_failed"`. Judged on the pooled draws before resampling.
    #[getter]
    fn pareto_k_tail(&self) -> &'static str {
        self.inner.result.pareto_k_tail.as_str()
    }

    /// The k-hat above which the draws are unreliable,
    /// `min(1 - 1 / log10(S), 0.7)` for `S` pooled draws, or 0 when `S <= 10`.
    #[getter]
    fn pareto_k_threshold(&self) -> f64 {
        self.inner.result.pareto_k_threshold()
    }

    #[getter]
    fn resampled(&self) -> bool {
        self.inner.result.resampled
    }

    #[getter]
    fn distinct_draws(&self) -> usize {
        self.inner.result.distinct_draws
    }

    /// One dict per path, failed ones included.
    fn paths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for path in &self.inner.result.paths {
            let item = PyDict::new(py);
            item.set_item("path", path.path)?;
            item.set_item("succeeded", path.succeeded())?;
            item.set_item("error", path.error.as_deref())?;
            item.set_item("termination", path.termination.map(|t| t.as_str()))?;
            item.set_item("iterations", path.iterations)?;
            item.set_item("best_iteration", path.best_iteration)?;
            item.set_item("elbo", path.best_elbo.is_finite().then_some(path.best_elbo))?;
            item.set_item("elbo_trace", PyArray1::from_vec(py, path.elbo.clone()))?;
            item.set_item("approximation_failures", path.approximation_failures)?;
            item.set_item("pareto_k", path.pareto_k)?;
            item.set_item("draws_outside_support", path.draws_outside_support)?;
            let evaluations = PyDict::new(py);
            evaluations.set_item("optimization", path.evaluations.optimization)?;
            evaluations.set_item("elbo", path.evaluations.elbo)?;
            evaluations.set_item("draws", path.evaluations.draws)?;
            evaluations.set_item("total", path.evaluations.total())?;
            item.set_item("evaluations", evaluations)?;
            item.set_item(
                "initial_position",
                path.initial_position
                    .as_ref()
                    .map(|p| PyArray1::from_vec(py, p.clone())),
            )?;
            list.append(item)?;
        }
        Ok(list)
    }

    /// Every reason not to trust the draws, one dict per finding: a failed
    /// path, a k-hat above the threshold, or a k-hat that could not be
    /// estimated. An empty list means every path succeeded and k-hat is
    /// below the threshold (or the largest ratios were equal). It does not
    /// mean the draws are right: k-hat only sees where the draws landed, so
    /// it cannot flag a mode that no path found.
    fn warnings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let result = &self.inner.result;
        let list = PyList::empty(py);
        let threshold = result.pareto_k_threshold();
        for path in result.paths.iter().filter(|p| !p.succeeded()) {
            let item = PyDict::new(py);
            item.set_item("code", "path_failed")?;
            item.set_item("status", "fail")?;
            item.set_item("path", path.path)?;
            item.set_item("value", py.None())?;
            item.set_item("threshold", py.None())?;
            item.set_item(
                "message",
                format!(
                    "path {}: {}",
                    path.path,
                    path.error.as_deref().unwrap_or("")
                ),
            )?;
            list.append(item)?;
        }
        let outside: usize = result.paths.iter().map(|p| p.draws_outside_support).sum();
        if !result.resampled && outside > 0 {
            let item = PyDict::new(py);
            item.set_item("code", "draws_outside_support")?;
            item.set_item("status", "dropped")?;
            item.set_item("path", py.None())?;
            item.set_item("value", outside)?;
            item.set_item("threshold", py.None())?;
            item.set_item(
                "message",
                format!(
                    "{outside} of {} draws had a log density of -inf (outside the target's \
                     support) and were left out, so {} draws are returned",
                    result.pooled_draws,
                    result.draws.len()
                ),
            )?;
            list.append(item)?;
        }
        let item = PyDict::new(py);
        match (result.pareto_k, result.pareto_k_tail) {
            (Some(k), _) if k <= threshold => return Ok(list),
            // The largest importance ratios are equal: nothing heavy-tailed.
            (None, TailFit::NoTail) => return Ok(list),
            (Some(k), _) => {
                item.set_item("code", "pareto_k")?;
                item.set_item("status", "fail")?;
                item.set_item("value", k)?;
                item.set_item(
                    "message",
                    format!(
                        "Pareto k-hat {k:.2} is above {threshold:.2}: the approximation is far \
                         from the target and the draws are not a reliable stand-in for it"
                    ),
                )?;
            }
            (None, tail) => {
                item.set_item("code", "pareto_k_unavailable")?;
                item.set_item("status", "unavailable")?;
                item.set_item("value", py.None())?;
                let why = match tail {
                    TailFit::TooShort => {
                        "fewer than five importance ratios lie in the tail (too few draws, or a \
                         few draws dominate the weights)"
                    }
                    _ => "the tail fit gave no estimate",
                };
                item.set_item(
                    "message",
                    format!("Pareto k-hat could not be estimated: {why}"),
                )?;
            }
        }
        item.set_item("path", py.None())?;
        item.set_item("threshold", threshold)?;
        list.append(item)?;
        Ok(list)
    }

    fn __len__(&self) -> usize {
        self.inner.result.draws.len()
    }

    fn __repr__(&self) -> String {
        let result = &self.inner.result;
        format!(
            "PathfinderResult(draws={}, paths={}/{} succeeded, pareto_k={})",
            result.draws.len(),
            result.successful_paths(),
            result.paths.len(),
            result
                .pareto_k
                .map_or("None".to_string(), |k| format!("{k:.3}"))
        )
    }
}
