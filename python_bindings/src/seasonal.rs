//! Bayesian seasonal local-level bindings.
use crate::forecast_support::*;
use crate::InferenceError;
use crate::{forecast_batch, regression};
use numpy::{IntoPyArray, PyArray1, PyArray3};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rustmc_core::bayesian_regression::RegressionConfig;
use rustmc_core::bayesian_seasonal::{
    fit_bayesian_seasonal_local_level,
    BayesianSeasonalLocalLevelConfig as CoreBayesianSeasonalLocalLevelConfig, ObservationNoise,
    SeasonalLocalLevelPosterior as CoreSeasonalLocalLevelPosterior,
    SeasonalPosteriorPredictiveForecast as CoreSeasonalPosteriorPredictiveForecast,
};
use rustmc_core::forecast_common::ShiftedBetaPrior;
use rustmc_core::state_space::LinearGaussianStateSpace as CoreLinearGaussianStateSpace;
use std::sync::Arc;

/// Bayesian structural seasonal local-level model. With the default independent
/// noise it samples by conjugate Gibbs/FFBS. With ``observation_noise="ma1"`` it
/// integrates the states out with a square-root Kalman filter and updates the
/// three variances and the MA(1) coefficient by slice steps.
#[pyclass(name = "BayesianSeasonalLocalLevel", frozen, module = "rustmc")]
#[derive(Clone)]
pub(crate) struct PyBayesianSeasonalLocalLevel {
    /// The model, on the default schedule until a call replaces it.
    pub(crate) config: CoreBayesianSeasonalLocalLevelConfig,
}

#[pymethods]
impl PyBayesianSeasonalLocalLevel {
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
    #[pyo3(signature = (period, level_variance_prior, seasonal_variance_prior, observation_variance_prior, initial_level=0.0, initial_seasonal_effects=None, initial_level_variance=100.0, initial_seasonal_variance=10.0, observation_noise="iid", ma_coefficient_prior=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        period: usize,
        level_variance_prior: PyRef<'_, PyInverseGammaPrior>,
        seasonal_variance_prior: PyRef<'_, PyInverseGammaPrior>,
        observation_variance_prior: PyRef<'_, PyInverseGammaPrior>,
        initial_level: f64,
        initial_seasonal_effects: Option<&Bound<'_, PyAny>>,
        initial_level_variance: f64,
        initial_seasonal_variance: f64,
        observation_noise: &str,
        ma_coefficient_prior: Option<PyRef<'_, PyShiftedBetaPrior>>,
    ) -> PyResult<Self> {
        let observation_noise = match (observation_noise, ma_coefficient_prior) {
            ("iid", None) => ObservationNoise::Iid,
            ("iid", Some(_)) => {
                return Err(InferenceError::new_err(
                    "ma_coefficient_prior requires observation_noise='ma1'",
                ))
            }
            ("ma1", prior) => ObservationNoise::Ma1 {
                coefficient_prior: prior
                    .map_or(ShiftedBetaPrior::MA_COEFFICIENT_DEFAULT, |p| p.inner),
            },
            (other, _) => {
                return Err(InferenceError::new_err(format!(
                    "observation_noise must be 'iid' or 'ma1'; got {other:?}"
                )))
            }
        };
        let effects = match initial_seasonal_effects {
            Some(effects) => real_vector(effects, "initial_seasonal_effects")?,
            None => zero_seasonal_effects(period).map_err(inference_error)?,
        };
        // Reuse the fixed structural constructor for immediate shape,
        // sum-to-zero, and covariance validation.
        CoreLinearGaussianStateSpace::seasonal_local_level(
            period,
            level_variance_prior.inner.scale / (level_variance_prior.inner.shape + 1.0),
            seasonal_variance_prior.inner.scale / (seasonal_variance_prior.inner.shape + 1.0),
            observation_variance_prior.inner.scale / (observation_variance_prior.inner.shape + 1.0),
            initial_level,
            effects.clone(),
            initial_level_variance,
            initial_seasonal_variance,
        )
        .map_err(inference_error)?;
        let Schedule {
            chains,
            draws,
            warmup,
            thin,
            seed,
        } = Schedule::DEFAULT;
        Ok(Self {
            config: CoreBayesianSeasonalLocalLevelConfig {
                period,
                initial_level,
                initial_seasonal_effects: effects,
                initial_level_variance,
                initial_seasonal_variance,
                level_variance_prior: level_variance_prior.inner,
                seasonal_variance_prior: seasonal_variance_prior.inner,
                observation_variance_prior: observation_variance_prior.inner,
                observation_noise,
                num_chains: chains,
                num_warmup: warmup,
                num_draws: draws,
                thinning: thin,
                seed,
            },
        })
    }

    #[getter]
    fn period(&self) -> usize {
        self.config.period
    }

    #[getter]
    fn initial_seasonal_effects<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.config
            .initial_seasonal_effects
            .clone()
            .into_pyarray(py)
    }

    /// `"iid"` or `"ma1"`.
    #[getter]
    fn observation_noise(&self) -> &'static str {
        noise_name(self.config.observation_noise)
    }

    /// The prior on the MA(1) coefficient, or `None` for independent noise.
    #[getter]
    fn ma_coefficient_prior(&self) -> Option<PyShiftedBetaPrior> {
        match self.config.observation_noise {
            ObservationNoise::Iid => None,
            ObservationNoise::Ma1 { coefficient_prior } => Some(PyShiftedBetaPrior {
                inner: coefficient_prior,
            }),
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
            if config.observation_noise != ObservationNoise::Iid {
                return Err(InferenceError::new_err(
                    "exog is not supported with observation_noise='ma1'",
                ));
            }
            return regression::fit(py, observations, exog, coefficient_prior, |prior| {
                RegressionConfig::from_seasonal(&config, prior)
            });
        }
        if coefficient_prior.is_some() {
            return Err(InferenceError::new_err("coefficient_prior requires exog"));
        }
        let posterior = py
            .allow_threads(|| fit_bayesian_seasonal_local_level(&observations, &config))
            .map_err(bayesian_forecast_error)?;
        Ok(Py::new(
            py,
            PyBayesianSeasonalLocalLevelFit {
                posterior: Arc::new(posterior),
                observations: observations.into(),
                config,
            },
        )?
        .into_any())
    }

    fn __repr__(&self) -> String {
        let noise = match self.config.observation_noise {
            ObservationNoise::Iid => String::new(),
            ObservationNoise::Ma1 { .. } => ", observation_noise='ma1'".into(),
        };
        format!(
            "BayesianSeasonalLocalLevel(period={}, initial_level={}{noise})",
            self.config.period, self.config.initial_level
        )
    }
}

fn noise_name(noise: ObservationNoise) -> &'static str {
    match noise {
        ObservationNoise::Iid => "iid",
        ObservationNoise::Ma1 { .. } => "ma1",
    }
}

#[pyclass(name = "BayesianSeasonalLocalLevelFit", frozen, module = "rustmc")]
#[derive(Clone)]
pub(crate) struct PyBayesianSeasonalLocalLevelFit {
    pub(crate) posterior: Arc<CoreSeasonalLocalLevelPosterior>,
    pub(crate) observations: Arc<[f64]>,
    pub(crate) config: CoreBayesianSeasonalLocalLevelConfig,
}

impl ForecastFit for PyBayesianSeasonalLocalLevelFit {
    fn fit_seed(&self) -> u64 {
        self.config.seed
    }
    fn sampler(&self) -> &'static str {
        self.posterior.sampler_name()
    }
    fn coverage(&self) -> &'static str {
        if self.posterior.is_ma1() {
            "variance parameters, the MA(1) coefficient, all terminal seasonal state coordinates and the terminal noise innovation; historical states are not retained"
        } else {
            "variance parameters and all terminal seasonal state coordinates; historical states are not retained"
        }
    }
    fn report(&self) -> DiagnosticsReport {
        self.posterior.diagnostics()
    }
    /// The core rule plus the sampler's known mixing limitation.
    fn warnings(&self) -> Vec<rustmc_core::diagnostics::FitWarning> {
        self.posterior.warnings()
    }
    fn shape(&self) -> (usize, usize) {
        chain_shape(&self.posterior.chains)
    }
    fn posterior<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let chains = &self.posterior.chains;
        let samples = PyDict::new(py);
        for (name, values) in [
            (
                "level_variance",
                draw_array(py, chains, |draw| draw.level_variance),
            ),
            (
                "seasonal_variance",
                draw_array(py, chains, |draw| draw.seasonal_variance),
            ),
            (
                "observation_variance",
                draw_array(py, chains, |draw| draw.observation_variance),
            ),
            (
                "level_sd",
                draw_array(py, chains, |draw| draw.level_variance.sqrt()),
            ),
            (
                "seasonal_sd",
                draw_array(py, chains, |draw| draw.seasonal_variance.sqrt()),
            ),
            (
                "observation_sd",
                draw_array(py, chains, |draw| draw.observation_variance.sqrt()),
            ),
            (
                "terminal_level",
                draw_array(py, chains, |draw| draw.terminal_state[0]),
            ),
            (
                "terminal_seasonal",
                draw_array(py, chains, |draw| draw.terminal_state[1]),
            ),
        ] {
            samples.set_item(name, values)?;
        }
        if self.posterior.is_ma1() {
            // A draw without the MA(1) part cannot come from a fit; NaN
            // rather than a panic if one is ever built by hand.
            samples.set_item(
                "ma_coefficient",
                draw_array(py, chains, |draw| {
                    draw.ma1.map_or(f64::NAN, |noise| noise.coefficient)
                }),
            )?;
            samples.set_item(
                "terminal_noise_innovation",
                draw_array(py, chains, |draw| {
                    draw.ma1.map_or(f64::NAN, |noise| noise.terminal_innovation)
                }),
            )?;
        }
        Ok(samples)
    }
}

#[pymethods]
impl PyBayesianSeasonalLocalLevelFit {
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
    fn period(&self) -> usize {
        self.posterior.period
    }
    #[getter]
    fn time_count(&self) -> usize {
        self.observations.len()
    }
    #[getter]
    fn observed_count(&self) -> usize {
        observed_count(&self.observations)
    }
    #[getter]
    fn warmup(&self) -> usize {
        self.config.num_warmup
    }
    #[getter]
    fn thin(&self) -> usize {
        self.config.thinning
    }
    /// `"iid"` or `"ma1"`, as the model was configured.
    #[getter]
    fn observation_noise(&self) -> &'static str {
        noise_name(self.config.observation_noise)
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
    ) -> PyResult<PyBayesianSeasonalForecast> {
        let seed = forecast_seed(seed, Some(self.fit_seed()));
        let inner = py
            .allow_threads(|| self.posterior.forecast(steps, seed))
            .map_err(bayesian_forecast_error)?;
        Ok(PyBayesianSeasonalForecast {
            inner: Arc::new(inner),
        })
    }

    fn to_arviz<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        fit_to_arviz(py, self, &self.observations)
    }

    fn __repr__(&self) -> String {
        format!(
            "BayesianSeasonalLocalLevelFit(period={}, chains={}, draws={}, time_count={}, observed_count={})",
            self.period(), self.chains(), self.draws(), self.time_count(), self.observed_count()
        )
    }
}

#[pyclass(name = "BayesianSeasonalForecast", frozen, module = "rustmc")]
pub(crate) struct PyBayesianSeasonalForecast {
    pub(crate) inner: Arc<CoreSeasonalPosteriorPredictiveForecast>,
}

#[pymethods]
impl PyBayesianSeasonalForecast {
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
    fn level_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        path_array(py, &self.inner.level_paths)
    }
    #[getter]
    fn seasonal_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        path_array(py, &self.inner.seasonal_paths)
    }
    /// The expected observation of each path: level plus seasonal effect,
    /// plus under MA(1) noise the carried `ma_coefficient` times the last
    /// in-sample innovation at the first step.
    #[getter]
    fn mean_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        path_array(py, &self.inner.mean_paths())
    }
    #[getter]
    fn observation_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        path_array(py, &self.inner.observation_paths)
    }
    #[getter]
    fn cumulative_observation_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        path_array(py, &self.inner.cumulative_observation_paths)
    }
    #[getter]
    fn level_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        summary_array(py, self.inner.level_means())
    }
    #[getter]
    fn seasonal_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        summary_array(py, self.inner.seasonal_means())
    }
    #[getter]
    fn observation_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        summary_array(py, self.inner.observation_means())
    }
    #[getter]
    fn cumulative_observation_mean<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        summary_array(py, self.inner.cumulative_observation_means())
    }

    fn level_quantile<'py>(
        &self,
        py: Python<'py>,
        probability: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        quantile_array(py, probability, |p| self.inner.level_quantiles(p))
    }
    fn seasonal_quantile<'py>(
        &self,
        py: Python<'py>,
        probability: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        quantile_array(py, probability, |p| self.inner.seasonal_quantiles(p))
    }
    fn observation_quantile<'py>(
        &self,
        py: Python<'py>,
        probability: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        quantile_array(py, probability, |p| self.inner.observation_quantiles(p))
    }
    fn cumulative_observation_quantile<'py>(
        &self,
        py: Python<'py>,
        probability: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        quantile_array(py, probability, |p| {
            self.inner.cumulative_observation_quantiles(p)
        })
    }

    #[pyo3(signature = (level=0.95))]
    fn interval<'py>(&self, py: Python<'py>, level: f64) -> PyResult<PyIntervalArrays<'py>> {
        quantile_interval(py, level, |p| self.inner.observation_quantiles(p))
    }
    #[pyo3(signature = (level=0.95))]
    fn cumulative_interval<'py>(
        &self,
        py: Python<'py>,
        level: f64,
    ) -> PyResult<PyIntervalArrays<'py>> {
        quantile_interval(py, level, |p| {
            self.inner.cumulative_observation_quantiles(p)
        })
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
            "BayesianSeasonalForecast(chains={}, draws={}, steps={})",
            self.chains(),
            self.draws(),
            self.steps()
        )
    }
}

impl forecast_batch::BatchModel for PyBayesianSeasonalLocalLevel {
    fn batch_config(&self, schedule: Schedule) -> forecast_batch::Config {
        forecast_batch::Config::Seasonal(self.config.with_schedule(schedule))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBayesianSeasonalLocalLevel>()?;
    m.add_class::<PyBayesianSeasonalLocalLevelFit>()?;
    m.add_class::<PyBayesianSeasonalForecast>()?;
    Ok(())
}
