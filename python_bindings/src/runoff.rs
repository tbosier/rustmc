use crate::forecast_support::{real_matrix, real_vector};
use crate::InferenceError;
use ndarray::{Array2, Array3, Array4};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyArray4};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rustmc_core::runoff::{
    fit_runoff, PaymentTriangle, RunoffConfig, RunoffError, RunoffPosterior,
};

/// Pooled Dirichlet lag probabilities for integer payment-event counts.
/// The last alpha entry is an unscheduled tail. Unknown ultimate counts use an
/// independent Gamma(total_shape, rate=total_rate) Poisson intensity per cohort.
/// This model does not accept currency as multinomial event counts.
#[pyclass(name = "DirichletMultinomialRunoff", frozen, module = "rustmc")]
pub(crate) struct PyRunoff {
    alpha: Vec<f64>,
    total_shape: f64,
    total_rate: f64,
}

#[pymethods]
impl PyRunoff {
    #[new]
    #[pyo3(signature = (alpha, *, total_shape=2.0, total_rate=0.1))]
    fn new(alpha: &Bound<'_, PyAny>, total_shape: f64, total_rate: f64) -> PyResult<Self> {
        let alpha = real_vector(alpha, "alpha")?;
        if alpha.len() < 2
            || alpha.iter().any(|a| !a.is_finite() || *a <= 0.0)
            || !alpha.iter().sum::<f64>().is_finite()
            || !total_shape.is_finite()
            || total_shape <= 0.0
            || !total_rate.is_finite()
            || total_rate <= 0.0
        {
            return Err(InferenceError::new_err("alpha requires at least two finite positive entries; total_shape and total_rate must be finite and positive"));
        }
        Ok(Self {
            alpha,
            total_shape,
            total_rate,
        })
    }

    /// Fit incremental counts[cohort, lag], with NaN for future/unobserved cells.
    /// Elapsed regular lags must be observed, including exact zeros. The last column
    /// is an unobserved tail unless explicitly closed. Origins/valuation use integer
    /// periods and lag zero occurs at origin. None totals infer unknown ultimates.
    /// All-known totals use exact independent draws; warmup is ignored in that case.
    #[pyo3(signature = (counts, origins, valuation, totals=None, *, draws=1000, warmup=500, chains=4, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &self,
        py: Python<'_>,
        counts: &Bound<'_, PyAny>,
        origins: Vec<i64>,
        valuation: i64,
        totals: Option<Vec<Option<u64>>>,
        draws: usize,
        warmup: usize,
        chains: usize,
        seed: u64,
    ) -> PyResult<PyRunoffFit> {
        let counts = real_matrix(counts, "counts")?.into_iter().map(|row| {
            row.iter().map(|n| {
                if n.is_nan() {
                    Ok(None)
                } else if !n.is_finite() || *n < 0.0 || n.fract() != 0.0 || *n > ((1_u64 << 53) - 1) as f64 {
                    Err(InferenceError::new_err("counts must be nonnegative integers <= 2**53 - 1, or NaN for unobserved cells"))
                } else {
                    Ok(Some(*n as u64))
                }
            }).collect::<PyResult<Vec<_>>>()
        }).collect::<PyResult<Vec<_>>>()?;
        let triangle = PaymentTriangle {
            known_totals: totals.unwrap_or_else(|| vec![None; counts.len()]),
            counts,
            origins,
            valuation,
        };
        let config = RunoffConfig {
            alpha: self.alpha.clone(),
            total_shape: self.total_shape,
            total_rate: self.total_rate,
            draws,
            warmup,
            chains,
            seed,
        };
        let inner = py
            .allow_threads(|| fit_runoff(&triangle, &config))
            .map_err(runoff_error)?;
        Ok(PyRunoffFit { inner })
    }
}

/// Both kinds raise `InferenceError`, a `ValueError` subclass, so callers
/// that caught `ValueError` before the core error was typed still do.
fn runoff_error(error: RunoffError) -> PyErr {
    InferenceError::new_err(error.to_string())
}

#[pyclass(name = "RunoffFit", frozen, module = "rustmc")]
pub(crate) struct PyRunoffFit {
    inner: RunoffPosterior,
}

/// The core keeps every draw the same shape; a ragged one is refused rather
/// than allowed to panic the interpreter.
fn not_rectangular(error: ndarray::ShapeError) -> PyErr {
    InferenceError::new_err(format!("runoff draws are not rectangular: {error}"))
}

fn array3<'py, T: numpy::Element>(
    py: Python<'py>,
    data: Vec<Vec<Vec<T>>>,
) -> PyResult<Bound<'py, PyArray3<T>>> {
    let first = data.first().and_then(|chain| chain.first());
    let shape = (
        data.len(),
        data.first().map_or(0, Vec::len),
        first.map_or(0, Vec::len),
    );
    Array3::from_shape_vec(shape, data.into_iter().flatten().flatten().collect())
        .map(|array| array.into_pyarray(py))
        .map_err(not_rectangular)
}

#[pymethods]
impl PyRunoffFit {
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        crate::forecast_diagnostics::diagnostics_list(py, &self.inner.diagnostics())
    }

    /// Every failed or unavailable check of this fit, one dict per check;
    /// see the fit warnings section of the reference.
    fn warnings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let warnings = py.allow_threads(|| self.checks());
        crate::forecast_diagnostics::warnings_list(py, &warnings)
    }

    fn summary(&self) -> String {
        self.inner.diagnostics().to_table_with_warnings(
            Some(&format!("Sampler: {}", self.sampler())),
            &self.checks(),
        )
    }

    #[getter]
    fn sampler_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::forecast_diagnostics::sampler_stats(
            py,
            self.sampler(),
            self.inner.chains.len(),
            self.inner.chains.first().map_or(0, Vec::len),
            "shared lag probabilities; unknown cohort intensities and ultimate counts",
        )
    }

    /// Complete integer allocations, shape (chain, draw, cohort, lag including tail).
    #[getter]
    fn allocation_samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray4<u64>>> {
        let shape = (
            self.inner.chains.len(),
            self.inner.chains.first().map_or(0, Vec::len),
            self.inner.triangle.counts.len(),
            self.inner.triangle.counts.first().map_or(0, Vec::len),
        );
        let data = self
            .inner
            .chains
            .iter()
            .flatten()
            .flat_map(|d| d.counts.iter().flatten().copied())
            .collect();
        Array4::from_shape_vec(shape, data)
            .map(|array| array.into_pyarray(py))
            .map_err(not_rectangular)
    }

    /// Shared lag probabilities, shape (chain, draw, lag including tail).
    #[getter]
    fn lag_probability_samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        array3(
            py,
            self.inner
                .chains
                .iter()
                .map(|c| c.iter().map(|d| d.lag_probabilities.clone()).collect())
                .collect(),
        )
    }

    /// Ultimate event counts, shape (chain, draw, cohort).
    #[getter]
    fn ultimate_samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<u64>>> {
        array3(
            py,
            self.inner
                .chains
                .iter()
                .map(|c| c.iter().map(|d| d.totals.clone()).collect())
                .collect(),
        )
    }

    /// Gamma-Poisson intensity draws; known-total cohorts have NaN, not a parameter.
    #[getter]
    fn intensity_samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        array3(
            py,
            self.inner
                .chains
                .iter()
                .map(|c| {
                    c.iter()
                        .map(|d| {
                            d.intensities
                                .iter()
                                .map(|v| v.unwrap_or(f64::NAN))
                                .collect()
                        })
                        .collect()
                })
                .collect(),
        )
    }

    /// Remaining unscheduled tail counts, shape (chain, draw, cohort).
    #[getter]
    fn tail_samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<u64>>> {
        array3(py, self.inner.tail_samples())
    }

    /// Aggregate future regular-lag paths at valuation+1,...,valuation+steps.
    /// Tail counts and regular cells beyond steps are excluded; use tail_samples
    /// and allocation_samples to account for the full reserve.
    fn calendar_samples<'py>(
        &self,
        py: Python<'py>,
        steps: usize,
    ) -> PyResult<Bound<'py, PyArray3<u64>>> {
        let values = self.inner.calendar_samples(steps).map_err(runoff_error)?;
        array3(py, values)
    }

    #[getter]
    fn observed_mask<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let rows = &self.inner.triangle.counts;
        Array2::from_shape_vec(
            (rows.len(), rows.first().map_or(0, Vec::len)),
            rows.iter().flatten().map(Option::is_some).collect(),
        )
        .map(|array| array.into_pyarray(py))
        .map_err(not_rectangular)
    }

    #[getter]
    fn origins(&self) -> Vec<i64> {
        self.inner.triangle.origins.clone()
    }

    #[getter]
    fn valuation(&self) -> i64 {
        self.inner.triangle.valuation
    }

    #[getter]
    fn sampler(&self) -> &'static str {
        if self.inner.exact {
            "independent_conjugate"
        } else {
            "latent_count_gibbs"
        }
    }
}

impl PyRunoffFit {
    /// Every failed or unavailable check of this fit, by the core rule.
    fn checks(&self) -> Vec<rustmc_core::diagnostics::FitWarning> {
        let report = self.inner.diagnostics();
        // An ultimate is a count: known exactly for a closed cohort, and
        // its posterior can sit on one value, so constant draws are not
        // a failure. Lag probabilities and intensities are continuous.
        let constant: Vec<String> = report
            .params
            .iter()
            .map(|p| p.name.clone())
            .filter(|name| name.starts_with("ultimate["))
            .collect();
        rustmc_core::diagnostics::fit_warnings(
            &report,
            rustmc_core::diagnostics::SamplerTelemetry::NonHamiltonian {
                sampler: self.sampler(),
                constant: &constant,
            },
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRunoff>()?;
    m.add_class::<PyRunoffFit>()?;
    Ok(())
}
