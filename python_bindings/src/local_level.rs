//! Bayesian local-level bindings.
use crate::forecast_support::*;
use crate::InferenceError;
use crate::{forecast_batch, regression};
use numpy::{PyArray1, PyArray3};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rustmc_core::bayesian_forecast::{
    fit_bayesian_local_level, BayesianLocalLevelConfig as CoreBayesianLocalLevelConfig,
    LocalLevelPosterior as CoreLocalLevelPosterior,
    PosteriorPredictiveForecast as CorePosteriorPredictiveForecast, SAMPLER_NAME,
};
use rustmc_core::bayesian_regression::RegressionConfig;
use std::sync::Arc;

/// Bayesian scalar Gaussian local-level model. It integrates the level out with a
/// Kalman filter and updates the two variances by slice steps.
#[pyclass(name = "BayesianLocalLevel", frozen, module = "rustmc")]
#[derive(Clone)]
pub(crate) struct PyBayesianLocalLevel {
    /// The model, on the default schedule until a call replaces it.
    pub(crate) config: CoreBayesianLocalLevelConfig,
}

#[pymethods]
impl PyBayesianLocalLevel {
    /// Fit independent ragged cells on one bounded native worker pool.
    #[pyo3(signature = (observations, ids, *, models=None, exog=None, coefficient_priors=None, chains=4, draws=1000, warmup=None, thin=None, seed=42, threads=1, chunk_size=64, errors="raise"))]
    #[allow(clippy::too_many_arguments)]
    fn fit_batch(
        &self,
        py: Python<'_>,
        observations: &Bound<'_, PyAny>,
        ids: Vec<String>,
        models: Option<&Bound<'_, PyAny>>,
        exog: Option<&Bound<'_, PyAny>>,
        coefficient_priors: Option<&Bound<'_, PyAny>>,
        chains: usize,
        draws: usize,
        warmup: Option<usize>,
        thin: Option<usize>,
        seed: u64,
        threads: usize,
        chunk_size: usize,
        errors: &str,
    ) -> PyResult<forecast_batch::PyForecastBatchFit> {
        forecast_batch::fit_batch(
            py,
            self,
            observations,
            ids,
            models,
            exog,
            coefficient_priors,
            chains,
            draws,
            warmup,
            thin,
            seed,
            threads,
            chunk_size,
            errors,
        )
    }

    #[new]
    #[pyo3(signature = (process_variance_prior, observation_variance_prior, initial_mean=0.0, initial_variance=100.0))]
    fn new(
        process_variance_prior: PyRef<'_, PyInverseGammaPrior>,
        observation_variance_prior: PyRef<'_, PyInverseGammaPrior>,
        initial_mean: f64,
        initial_variance: f64,
    ) -> PyResult<Self> {
        if !initial_mean.is_finite() {
            return Err(InferenceError::new_err(
                "invalid configuration: initial mean must be finite",
            ));
        }
        if !initial_variance.is_finite() || initial_variance <= 0.0 {
            return Err(InferenceError::new_err(
                "invalid configuration: initial variance must be finite and strictly positive",
            ));
        }
        let Schedule {
            chains,
            draws,
            warmup,
            thin,
            seed,
        } = Schedule::DEFAULT;
        Ok(Self {
            config: CoreBayesianLocalLevelConfig {
                initial_mean,
                initial_variance,
                process_variance_prior: process_variance_prior.inner,
                observation_variance_prior: observation_variance_prior.inner,
                num_chains: chains,
                num_warmup: warmup,
                num_draws: draws,
                thinning: thin,
                seed,
            },
        })
    }

    #[getter]
    fn initial_mean(&self) -> f64 {
        self.config.initial_mean
    }

    #[getter]
    fn initial_variance(&self) -> f64 {
        self.config.initial_variance
    }

    #[getter]
    fn process_variance_prior(&self) -> PyInverseGammaPrior {
        PyInverseGammaPrior {
            inner: self.config.process_variance_prior,
        }
    }

    #[getter]
    fn observation_variance_prior(&self) -> PyInverseGammaPrior {
        PyInverseGammaPrior {
            inner: self.config.observation_variance_prior,
        }
    }

    #[pyo3(signature = (observations, chains=4, draws=1000, warmup=500, thin=1, seed=42, *, exog=None, coefficient_prior=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &self,
        py: Python<'_>,
        observations: &Bound<'_, PyAny>,
        chains: usize,
        draws: usize,
        warmup: usize,
        thin: usize,
        seed: u64,
        exog: Option<&Bound<'_, PyAny>>,
        coefficient_prior: Option<PyRef<'_, regression::PyGaussianCoefficientPrior>>,
    ) -> PyResult<PyObject> {
        let observations = real_vector(observations, "observations")?;
        let config = self.config.with_schedule(Schedule {
            chains,
            draws,
            warmup,
            thin,
            seed,
        });
        if let Some(exog) = exog {
            return regression::fit(py, observations, exog, coefficient_prior, |prior| {
                RegressionConfig::from_local_level(&config, prior)
            });
        }
        if coefficient_prior.is_some() {
            return Err(InferenceError::new_err("coefficient_prior requires exog"));
        }
        let posterior = py
            .allow_threads(|| fit_bayesian_local_level(&observations, &config))
            .map_err(bayesian_forecast_error)?;
        Ok(Py::new(
            py,
            PyBayesianLocalLevelFit {
                posterior: Arc::new(posterior),
                observations: observations.into(),
                config,
            },
        )?
        .into_any())
    }

    fn __repr__(&self) -> String {
        format!(
            "BayesianLocalLevel(initial_mean={}, initial_variance={}, process_variance_prior=({}, {}), observation_variance_prior=({}, {}))",
            self.config.initial_mean,
            self.config.initial_variance,
            self.config.process_variance_prior.shape,
            self.config.process_variance_prior.scale,
            self.config.observation_variance_prior.shape,
            self.config.observation_variance_prior.scale,
        )
    }
}

#[pyclass(name = "BayesianLocalLevelFit", frozen, module = "rustmc")]
#[derive(Clone)]
pub(crate) struct PyBayesianLocalLevelFit {
    pub(crate) posterior: Arc<CoreLocalLevelPosterior>,
    pub(crate) observations: Arc<[f64]>,
    pub(crate) config: CoreBayesianLocalLevelConfig,
}

impl ForecastFit for PyBayesianLocalLevelFit {
    fn fit_seed(&self) -> u64 {
        self.config.seed
    }
    fn sampler(&self) -> &'static str {
        SAMPLER_NAME
    }
    fn coverage(&self) -> &'static str {
        "variance parameters and terminal level; historical states are not retained"
    }
    fn report(&self) -> DiagnosticsReport {
        self.posterior.diagnostics()
    }
    fn warnings(&self) -> Vec<rustmc_core::diagnostics::FitWarning> {
        self.posterior.warnings()
    }
    fn shape(&self) -> (usize, usize) {
        chain_shape(&self.posterior.chains)
    }
    fn posterior<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let chains = &self.posterior.chains;
        let samples = PyDict::new(py);
        samples.set_item(
            "process_variance",
            draw_array(py, chains, |draw| draw.process_variance),
        )?;
        samples.set_item(
            "observation_variance",
            draw_array(py, chains, |draw| draw.observation_variance),
        )?;
        samples.set_item(
            "process_sd",
            draw_array(py, chains, |draw| draw.process_variance.sqrt()),
        )?;
        samples.set_item(
            "observation_sd",
            draw_array(py, chains, |draw| draw.observation_variance.sqrt()),
        )?;
        samples.set_item(
            "terminal_level",
            draw_array(py, chains, |draw| draw.terminal_level),
        )?;
        Ok(samples)
    }
}

#[pymethods]
impl PyBayesianLocalLevelFit {
    /// Rank-normalized folded split R-hat, bulk/tail ESS, MCSE and HDIs.
    fn summary(&self) -> String {
        fit_summary(self)
    }

    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        fit_diagnostics(py, self)
    }

    /// Every failed or unavailable check of this fit, one dict per check;
    /// see the fit warnings section of the reference.
    fn warnings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        fit_warning_list(py, self)
    }

    #[getter]
    fn sampler_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        fit_sampler_stats(py, self)
    }

    #[getter]
    fn chains(&self) -> usize {
        self.shape().0
    }

    #[getter]
    fn draws(&self) -> usize {
        self.shape().1
    }

    #[getter]
    fn observed_count(&self) -> usize {
        observed_count(&self.observations)
    }

    #[getter]
    fn time_count(&self) -> usize {
        self.observations.len()
    }

    #[getter]
    fn warmup(&self) -> usize {
        self.config.num_warmup
    }

    #[getter]
    fn thin(&self) -> usize {
        self.config.thinning
    }

    fn get_samples_2d<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.posterior(py)
    }
    /// Draws with the chain and draw axes merged, chains concatenated.
    fn get_samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::generic_results::merge_chain_draw_axes(&self.posterior(py)?)
    }

    /// The seed `forecast` draws with when no seed is passed, derived from
    /// the seed this fit was sampled with.
    #[getter]
    fn default_forecast_seed(&self) -> u64 {
        ForecastFit::default_forecast_seed(self)
    }

    #[pyo3(signature = (steps, seed=None))]
    fn forecast(
        &self,
        py: Python<'_>,
        steps: usize,
        seed: Option<u64>,
    ) -> PyResult<PyBayesianForecastResult> {
        let seed = forecast_seed(seed, Some(self.fit_seed()));
        let forecast = py
            .allow_threads(|| self.posterior.forecast(steps, seed))
            .map_err(bayesian_forecast_error)?;
        Ok(PyBayesianForecastResult {
            inner: Arc::new(forecast),
        })
    }

    /// Export parameter draws and the fitted observations to ArviZ.
    fn to_arviz<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        fit_to_arviz(py, self, &self.observations)
    }

    fn __repr__(&self) -> String {
        format!(
            "BayesianLocalLevelFit(chains={}, draws={}, time_count={}, observed_count={})",
            self.chains(),
            self.draws(),
            self.time_count(),
            self.observed_count(),
        )
    }
}

#[pyclass(name = "BayesianForecastResult", frozen, module = "rustmc")]
pub(crate) struct PyBayesianForecastResult {
    pub(crate) inner: Arc<CorePosteriorPredictiveForecast>,
}

#[pymethods]
impl PyBayesianForecastResult {
    #[getter]
    fn chains(&self) -> usize {
        chain_shape(&self.inner.observation_paths).0
    }

    #[getter]
    fn draws(&self) -> usize {
        chain_shape(&self.inner.observation_paths).1
    }

    #[getter]
    fn steps(&self) -> usize {
        self.inner.horizon()
    }

    #[getter]
    fn state_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        path_array(py, &self.inner.state_paths)
    }

    /// The expected observation of each path: the level, so the same draws
    /// as `state_samples`.
    #[getter]
    fn mean_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        self.state_samples(py)
    }

    #[getter]
    fn observation_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        path_array(py, &self.inner.observation_paths)
    }

    #[getter]
    fn state_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        summary_array(py, self.inner.state_means())
    }

    #[getter]
    fn observation_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        summary_array(py, self.inner.observation_means())
    }

    fn state_quantile<'py>(
        &self,
        py: Python<'py>,
        probability: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        quantile_array(py, probability, |p| self.inner.state_quantiles(p))
    }

    fn observation_quantile<'py>(
        &self,
        py: Python<'py>,
        probability: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        quantile_array(py, probability, |p| self.inner.observation_quantiles(p))
    }

    /// Equal-tailed pointwise posterior interval for the latent state.
    #[pyo3(signature = (level=0.95))]
    fn state_interval<'py>(&self, py: Python<'py>, level: f64) -> PyResult<PyIntervalArrays<'py>> {
        quantile_interval(py, level, |p| self.inner.state_quantiles(p))
    }

    /// Equal-tailed pointwise posterior-predictive interval for observations.
    #[pyo3(signature = (level=0.95))]
    fn interval<'py>(&self, py: Python<'py>, level: f64) -> PyResult<PyIntervalArrays<'py>> {
        quantile_interval(py, level, |p| self.inner.observation_quantiles(p))
    }

    #[getter]
    fn uncertainty_kind(&self) -> &'static str {
        "parameter_integrated_posterior_predictive"
    }

    #[getter]
    fn interval_kind(&self) -> &'static str {
        "pointwise_equal_tailed"
    }

    fn __repr__(&self) -> String {
        format!(
            "BayesianForecastResult(chains={}, draws={}, steps={})",
            self.chains(),
            self.draws(),
            self.steps(),
        )
    }
}

impl forecast_batch::BatchModel for PyBayesianLocalLevel {
    fn batch_config(&self, schedule: Schedule) -> forecast_batch::Config {
        forecast_batch::Config::Local(self.config.with_schedule(schedule))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBayesianLocalLevel>()?;
    m.add_class::<PyBayesianLocalLevelFit>()?;
    m.add_class::<PyBayesianForecastResult>()?;
    Ok(())
}
