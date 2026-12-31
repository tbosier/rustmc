//! Helpers shared by the forecasting bindings.
//!
//! Every forecasting error follows one rule, and all three classes are
//! `ValueError`s, so `except ValueError` still catches any of them:
//!
//! - `InferenceError`: a Bayesian forecasting model refused its priors,
//!   configuration or data, or failed numerically - in its constructor,
//!   `fit`, `forecast`, a `fit_batch` cell, or an accessor of the fit or
//!   forecast it returned. This covers the local-level, seasonal, trend, AR,
//!   hierarchical-mean, hurdle, regression (`exog`), structural, dynamic GLM
//!   and runoff models and their priors.
//! - `StateSpaceError`: the fixed-parameter `LinearGaussianStateSpace` layer
//!   (construction, filtering, smoothing and forecasting) and structural
//!   model specifications (`VarianceParameter`, `StructuralComponent`,
//!   `StructuralModel` and its JSON).
//! - plain `ValueError`: argument checks every model shares - array
//!   conversion, the column names of a design, interval levels, quantile
//!   probabilities, batch options such as `errors=` and `threads=`, and
//!   `fourier_design`, `DesignTerm` and `TimeDesign` arguments; and every
//!   refusal from forecast reconciliation, which fits no model.
use crate::data_input::{column_names, real_numbers};
use crate::{arviz_from_groups, forecast_diagnostics, InferenceError, StateSpaceError};
use ndarray::{Array2, Array3, ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rustmc_core::bayesian_forecast::{
    BayesianForecastError as CoreBayesianForecastError, ForecastQuantile,
    InverseGammaPrior as CoreInverseGammaPrior,
};
use rustmc_core::data::{check_column_names, match_column_names};
pub(crate) use rustmc_core::diagnostics::DiagnosticsReport;
use rustmc_core::diagnostics::{fit_warnings, FitWarning, SamplerTelemetry};
use rustmc_core::forecast_common::{
    checked_value_count, sorted_quantile, ShiftedBetaPrior as CoreShiftedBetaPrior,
    MAX_MATERIALIZED_VALUES,
};
use rustmc_core::seeding::default_forecast_seed;
use rustmc_core::state_space::StateSpaceError as CoreStateSpaceError;
use std::sync::Arc;

pub(crate) type PyIntervalArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);
pub(crate) type PyIntervalMatrices<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);

/// A fixed-parameter state-space or structural specification error.
pub(crate) fn state_space_error(error: CoreStateSpaceError) -> PyErr {
    StateSpaceError::new_err(error.to_string())
}

/// A Bayesian forecasting model's refusal or failure, whatever its core type.
pub(crate) fn inference_error(error: impl std::fmt::Display) -> PyErr {
    InferenceError::new_err(error.to_string())
}

pub(crate) fn bayesian_forecast_error(error: CoreBayesianForecastError) -> PyErr {
    inference_error(error)
}

/// The default `initial_seasonal_effects`: one cycle of zeros.
///
/// `period` is unchecked here, so this makes the check the core constructor
/// makes on its `period x period` matrices before allocating the cycle. An
/// allocation that fails aborts the interpreter.
pub(crate) fn zero_seasonal_effects(period: usize) -> Result<Vec<f64>, CoreStateSpaceError> {
    checked_value_count(
        "seasonal state-space matrices",
        &[period, period],
        MAX_MATERIALIZED_VALUES,
    )?;
    Ok(vec![0.0; period])
}

/// Real numbers with exactly `ndim` axes from any numeric array-like, by the
/// same exact conversion as model data ([`real_numbers`]).
///
/// `NaN` passes through for the models that read it as missing; each model
/// still rejects the values it cannot use. Values float64 would not hold
/// exactly, ragged nesting and the wrong number of axes raise a `ValueError`
/// naming `name`, where PyO3's own conversion would only say "cannot be
/// converted to 'PyArray<T, D>'". An empty sequence is accepted as an empty
/// array of any dimension.
fn real_array(value: &Bound<'_, PyAny>, name: &str, ndim: usize) -> PyResult<ArrayD<f64>> {
    let (values, shape) = real_numbers(value, name)?;
    let actual = shape.len();
    if actual != ndim && !(actual == 1 && values.is_empty()) {
        let expected = match ndim {
            1 => "one-dimensional",
            2 => "two-dimensional",
            _ => "three-dimensional",
        };
        return Err(PyValueError::new_err(format!(
            "{name} must be {expected}; got {actual} dimension(s)"
        )));
    }
    if actual != ndim {
        return Ok(ArrayD::zeros(IxDyn(&vec![0; ndim])));
    }
    ArrayD::from_shape_vec(IxDyn(&shape), values)
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))
}

/// A real one-dimensional array; see [`real_array`].
pub(crate) fn real_vector(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    Ok(real_array(value, name, 1)?.into_iter().collect())
}

/// The rows of a real two-dimensional array; see [`real_array`].
pub(crate) fn real_matrix(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Vec<f64>>> {
    let array = real_array(value, name, 2)?;
    Ok(array
        .outer_iter()
        .map(|row| row.iter().copied().collect())
        .collect())
}

/// The names of a design's columns, `None` for one that has none.
pub(crate) type Columns = Option<Arc<[String]>>;

/// The names a fit keeps of `design`, a training design with these `rows`.
pub(crate) fn training_columns(
    design: &Bound<'_, PyAny>,
    rows: &[Vec<f64>],
    name: &str,
) -> PyResult<Columns> {
    let columns = column_names(design)?;
    if let Some(columns) = &columns {
        // No rows, no width: a state-space model may have none yet.
        let width = rows.first().map_or(columns.len(), Vec::len);
        check_column_names(name, columns, width)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
    }
    Ok(columns)
}

/// Refuse a future design with other columns than the `trained` ones, or with
/// them in another order. Names on one side only are held to no rule.
pub(crate) fn match_columns(
    trained: Option<&[String]>,
    design: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<()> {
    let Some(trained) = trained else {
        return Ok(());
    };
    match column_names(design)? {
        Some(given) => match_column_names(name, trained, &given).map_err(PyValueError::new_err),
        None => Ok(()),
    }
}

/// [`real_matrix`] of an optional argument.
pub(crate) fn optional_matrix(
    value: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<Option<Vec<Vec<f64>>>> {
    value.map(|value| real_matrix(value, name)).transpose()
}

/// A real three-dimensional array as nested rows; see [`real_array`].
pub(crate) fn real_cube(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Vec<Vec<f64>>>> {
    let array = real_array(value, name, 3)?;
    Ok(array
        .outer_iter()
        .map(|matrix| {
            matrix
                .outer_iter()
                .map(|row| row.iter().copied().collect())
                .collect()
        })
        .collect())
}

/// `(chains, draws)` of chain-major draws; chains all hold the same count.
pub(crate) fn chain_shape<T>(chains: &[Vec<T>]) -> (usize, usize) {
    (chains.len(), chains.first().map_or(0, Vec::len))
}

/// A scalar of every posterior draw, shaped `(chain, draw)`.
pub(crate) fn draw_array<'py, D>(
    py: Python<'py>,
    chains: &[Vec<D>],
    value: impl Fn(&D) -> f64,
) -> Bound<'py, PyArray2<f64>> {
    Array2::from_shape_fn(chain_shape(chains), |(chain, draw)| {
        value(&chains[chain][draw])
    })
    .into_pyarray(py)
}

/// A `width`-vector of every posterior draw, shaped `(chain, draw, width)`.
pub(crate) fn draw_vector_array<'py, D>(
    py: Python<'py>,
    chains: &[Vec<D>],
    width: usize,
    value: impl Fn(&D, usize) -> f64,
) -> Bound<'py, PyArray3<f64>> {
    let (chain_count, draw_count) = chain_shape(chains);
    Array3::from_shape_fn((chain_count, draw_count, width), |(chain, draw, index)| {
        value(&chains[chain][draw], index)
    })
    .into_pyarray(py)
}

/// Forecast paths indexed `[chain][draw][step]`, shaped `(chain, draw, step)`.
pub(crate) fn path_array<'py>(
    py: Python<'py>,
    paths: &[Vec<Vec<f64>>],
) -> Bound<'py, PyArray3<f64>> {
    let horizon = paths
        .first()
        .and_then(|chain| chain.first())
        .map_or(0, Vec::len);
    draw_vector_array(py, paths, horizon, |path, step| path[step])
}

/// The Gibbs schedule a forecasting model's `fit` or `fit_batch` was called
/// with. `fit_batch` replaces `seed` with each cell's own seed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Schedule {
    pub(crate) chains: usize,
    pub(crate) draws: usize,
    pub(crate) warmup: usize,
    pub(crate) thin: usize,
    pub(crate) seed: u64,
}

impl Schedule {
    /// The `fit` defaults: `chains=4, draws=1000, warmup=500, thin=1, seed=42`.
    /// A model stores its core config with this schedule until a call
    /// replaces it.
    pub(crate) const DEFAULT: Self = Self {
        chains: 4,
        draws: 1000,
        warmup: 500,
        thin: 1,
        seed: 42,
    };
}

/// A core Gibbs config with its schedule replaced.
pub(crate) trait WithSchedule {
    fn with_schedule(&self, schedule: Schedule) -> Self;
}

macro_rules! impl_with_schedule {
    ($($config:ty),+ $(,)?) => {$(
        impl WithSchedule for $config {
            fn with_schedule(&self, schedule: Schedule) -> Self {
                Self {
                    num_chains: schedule.chains,
                    num_draws: schedule.draws,
                    num_warmup: schedule.warmup,
                    thinning: schedule.thin,
                    seed: schedule.seed,
                    ..self.clone()
                }
            }
        }
    )+};
}

impl_with_schedule!(
    rustmc_core::bayesian_forecast::BayesianLocalLevelConfig,
    rustmc_core::bayesian_seasonal::BayesianSeasonalLocalLevelConfig,
    rustmc_core::bayesian_trend::BayesianLocalLinearTrendConfig,
    rustmc_core::hurdle::HurdleLogNormalConfig,
);

pub(crate) fn validate_probability(probability: f64) -> PyResult<()> {
    if probability.is_finite() && (0.0..=1.0).contains(&probability) {
        Ok(())
    } else {
        Err(PyValueError::new_err(
            "probability must be finite and between zero and one",
        ))
    }
}

/// Inverse-gamma prior for a variance, parameterized by shape and scale.
/// The density is proportional to x^(-shape-1) exp(-scale/x).
#[pyclass(name = "InverseGammaPrior", frozen, module = "rustmc")]
#[derive(Clone, Copy)]
pub(crate) struct PyInverseGammaPrior {
    pub(crate) inner: CoreInverseGammaPrior,
}

#[pymethods]
impl PyInverseGammaPrior {
    #[new]
    fn new(shape: f64, scale: f64) -> PyResult<Self> {
        Ok(Self {
            inner: CoreInverseGammaPrior::new(shape, scale).map_err(bayesian_forecast_error)?,
        })
    }

    #[getter]
    fn shape(&self) -> f64 {
        self.inner.shape
    }

    #[getter]
    fn scale(&self) -> f64 {
        self.inner.scale
    }

    fn __repr__(&self) -> String {
        format!(
            "InverseGammaPrior(shape={}, scale={})",
            self.inner.shape, self.inner.scale
        )
    }
}

/// Prior on a coefficient in (-1, 1): Beta(alpha, beta) stretched onto
/// (-1, 1), so the coefficient is 2 B - 1 with B ~ Beta(alpha, beta). The
/// density is proportional to (1 + r)^(alpha - 1) (1 - r)^(beta - 1). Both
/// shapes must be finite, at least 1 and at most 1e6.
#[pyclass(name = "ShiftedBetaPrior", frozen, module = "rustmc")]
#[derive(Clone, Copy)]
pub(crate) struct PyShiftedBetaPrior {
    pub(crate) inner: CoreShiftedBetaPrior,
}

#[pymethods]
impl PyShiftedBetaPrior {
    #[new]
    fn new(alpha: f64, beta: f64) -> PyResult<Self> {
        Ok(Self {
            inner: CoreShiftedBetaPrior::new(alpha, beta).map_err(bayesian_forecast_error)?,
        })
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn beta(&self) -> f64 {
        self.inner.beta
    }

    fn __repr__(&self) -> String {
        format!(
            "ShiftedBetaPrior(alpha={}, beta={})",
            self.inner.alpha, self.inner.beta
        )
    }
}

pub(crate) fn validate_interval_level(level: f64) -> PyResult<()> {
    if !level.is_finite() || level <= 0.0 || level >= 1.0 {
        return Err(PyValueError::new_err(
            "level must be finite and strictly between 0 and 1",
        ));
    }
    Ok(())
}

/// The tail probabilities of a central interval at `level`.
pub(crate) fn interval_probabilities(level: f64) -> PyResult<[f64; 2]> {
    validate_interval_level(level)?;
    Ok([(1.0 - level) / 2.0, (1.0 + level) / 2.0])
}

/// Validate `probabilities`, then return the values of each core quantile.
pub(crate) fn quantile_values<const N: usize>(
    probabilities: [f64; N],
    quantiles: impl FnOnce(&[f64]) -> Result<Vec<ForecastQuantile>, CoreBayesianForecastError>,
) -> PyResult<[Vec<f64>; N]> {
    for probability in probabilities {
        validate_probability(probability)?;
    }
    let values: Vec<Vec<f64>> = quantiles(&probabilities)
        .map_err(bayesian_forecast_error)?
        .into_iter()
        .map(|quantile| quantile.values)
        .collect();
    values
        .try_into()
        .map_err(|_| InferenceError::new_err("core returned the wrong number of quantiles"))
}

/// One quantile across the horizon as a NumPy array.
pub(crate) fn quantile_array<'py>(
    py: Python<'py>,
    probability: f64,
    quantiles: impl FnOnce(&[f64]) -> Result<Vec<ForecastQuantile>, CoreBayesianForecastError>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let [values] = quantile_values([probability], quantiles)?;
    Ok(values.into_pyarray(py))
}

/// A central equal-tailed interval across the horizon from core quantiles.
pub(crate) fn quantile_interval<'py>(
    py: Python<'py>,
    level: f64,
    quantiles: impl FnOnce(&[f64]) -> Result<Vec<ForecastQuantile>, CoreBayesianForecastError>,
) -> PyResult<PyIntervalArrays<'py>> {
    let [lower, upper] = quantile_values(interval_probabilities(level)?, quantiles)?;
    Ok(interval_arrays(py, (lower, upper)))
}

/// A core summary across the horizon as a NumPy array.
pub(crate) fn summary_array<'py>(
    py: Python<'py>,
    summary: Result<Vec<f64>, CoreBayesianForecastError>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(summary.map_err(bayesian_forecast_error)?.into_pyarray(py))
}

/// What a forecast made without a seed draws with when its fit does not know
/// the seed it was sampled with: the fixed default every forecasting fit used
/// through 0.16.0. Only a structural fit loaded from a version 1 artifact is
/// in that position.
pub(crate) const UNSEEDED_FIT_FORECAST_SEED: u64 = 43;

/// The seed a forecast draws with: `explicit` when the caller passed one,
/// otherwise [`default_forecast_seed`] of the seed the fit was sampled with,
/// or [`UNSEEDED_FIT_FORECAST_SEED`] for a fit that does not record its seed.
pub(crate) fn forecast_seed(explicit: Option<u64>, fit_seed: Option<u64>) -> u64 {
    explicit.unwrap_or_else(|| fit_seed.map_or(UNSEEDED_FIT_FORECAST_SEED, default_forecast_seed))
}

/// What the `summary`, `diagnostics`, `sampler_stats` and `to_arviz` methods
/// every forecasting fit shares need to know about it. PyO3 cannot inherit
/// methods between `#[pyclass]`es, so each class keeps one-line wrappers
/// around the `fit_*` functions below.
pub(crate) trait ForecastFit {
    /// The sampler named in `sampler_stats`.
    fn sampler(&self) -> &'static str;
    /// Which retained quantities the diagnostics cover.
    fn coverage(&self) -> &'static str;
    fn report(&self) -> DiagnosticsReport;
    /// `(chains, draws)` of the retained posterior.
    fn shape(&self) -> (usize, usize);
    /// The seed the posterior was sampled with; for a batch cell, the cell's
    /// own fit seed.
    fn fit_seed(&self) -> u64;
    /// The seed `forecast` draws with when the caller passes none.
    fn default_forecast_seed(&self) -> u64 {
        forecast_seed(None, Some(self.fit_seed()))
    }
    /// Parameter draws keyed by name, each with leading `(chain, draw)` axes.
    fn posterior<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>>;

    /// Every failed or unavailable check of this fit, by the core rule. No
    /// forecasting sampler is Hamiltonian, so the divergence, E-BFMI and
    /// tree-depth checks are reported as unavailable.
    fn warnings(&self) -> Vec<FitWarning> {
        fit_warnings(
            &self.report(),
            SamplerTelemetry::NonHamiltonian {
                sampler: self.sampler(),
                constant: &[],
            },
        )
    }

    /// The sampler line printed under the summary table.
    fn summary_line(&self) -> String {
        format!(
            "Sampler: {}; acceptance and divergences unavailable",
            self.sampler()
        )
    }
}

pub(crate) fn fit_summary(fit: &impl ForecastFit) -> String {
    fit.report()
        .to_table_with_warnings(Some(&fit.summary_line()), &fit.warnings())
}

pub(crate) fn fit_diagnostics<'py>(
    py: Python<'py>,
    fit: &impl ForecastFit,
) -> PyResult<Bound<'py, PyList>> {
    forecast_diagnostics::diagnostics_list(py, &fit.report())
}

pub(crate) fn fit_warning_list<'py>(
    py: Python<'py>,
    fit: &(impl ForecastFit + Sync),
) -> PyResult<Bound<'py, PyList>> {
    let warnings = py.allow_threads(|| fit.warnings());
    forecast_diagnostics::warnings_list(py, &warnings)
}

pub(crate) fn fit_sampler_stats<'py>(
    py: Python<'py>,
    fit: &impl ForecastFit,
) -> PyResult<Bound<'py, PyDict>> {
    let (chains, draws) = fit.shape();
    forecast_diagnostics::sampler_stats(py, fit.sampler(), chains, draws, fit.coverage())
}

/// Export the parameter draws and the fitted series to ArviZ.
pub(crate) fn fit_to_arviz<'py>(
    py: Python<'py>,
    fit: &impl ForecastFit,
    observations: &[f64],
) -> PyResult<Bound<'py, PyAny>> {
    let az = py.import("arviz")?;
    let groups = PyDict::new(py);
    groups.set_item("posterior", fit.posterior(py)?)?;
    let observed = PyDict::new(py);
    observed.set_item("y", PyArray1::from_slice(py, observations))?;
    groups.set_item("observed_data", observed)?;
    arviz_from_groups(&az, groups)
}

/// Count of non-missing observations.
pub(crate) fn observed_count(observations: &[f64]) -> usize {
    observations.iter().filter(|value| !value.is_nan()).count()
}

/// Lower and upper bounds as a pair of NumPy arrays.
pub(crate) fn interval_arrays<'py>(
    py: Python<'py>,
    (lower, upper): (Vec<f64>, Vec<f64>),
) -> PyIntervalArrays<'py> {
    (lower.into_pyarray(py), upper.into_pyarray(py))
}

/// Empirical quantiles of each column of `draws`, shaped `(sample, target)`,
/// returned shaped `(probability, target)`.
///
/// `rustmc.evaluation` and `rustmc.forecasting` summarize arrays through this
/// so that every interval, native or Python, uses the one core rule.
#[pyfunction(name = "_empirical_quantiles")]
fn empirical_quantiles<'py>(
    py: Python<'py>,
    draws: &Bound<'py, PyAny>,
    probabilities: Vec<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let columns = real_array(draws, "draws", 2)?;
    if columns.shape()[0] == 0 {
        return Err(PyValueError::new_err("draws must hold at least one sample"));
    }
    // The shared rule orders draws, which NaN does not allow.
    if columns.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err("draws must be finite"));
    }
    for &probability in &probabilities {
        validate_probability(probability)?;
    }
    let targets = columns.shape()[1];
    let mut result = Array2::zeros((probabilities.len(), targets));
    for (target, column) in columns.axis_iter(ndarray::Axis(1)).enumerate() {
        let mut ordered: Vec<f64> = column.iter().copied().collect();
        ordered.sort_by(f64::total_cmp);
        for (row, &probability) in probabilities.iter().enumerate() {
            result[(row, target)] = sorted_quantile(&ordered, probability);
        }
    }
    Ok(result.into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(empirical_quantiles, m)?)?;
    m.add_class::<PyInverseGammaPrior>()?;
    m.add_class::<PyShiftedBetaPrior>()?;
    Ok(())
}

/// Warn that the getter `old` is deprecated in favor of `new`, which
/// returns the same array.
pub(crate) fn warn_renamed(py: Python<'_>, old: &str, new: &str) -> PyResult<()> {
    let message = std::ffi::CString::new(format!(
        "`{old}` is deprecated and will be removed; use `{new}`, which returns the same draws"
    ))
    .expect("getter names contain no NUL byte");
    PyErr::warn(
        py,
        &py.get_type::<pyo3::exceptions::PyDeprecationWarning>(),
        &message,
        1,
    )
}
