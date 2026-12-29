//! Python conversion for the native joint dynamic GLM kernel.
use crate::data_input::{column_names, holds_elements};
use crate::forecast_support::{
    bayesian_forecast_error, forecast_seed, interval_probabilities, match_columns, optional_matrix,
    real_cube, real_matrix, training_columns, Columns,
};
use crate::{arviz_from_groups, forecast_diagnostics};
use ndarray::{Array2, Array4};
use numpy::{IntoPyArray, PyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rustmc_core::dynamic_glm::{
    self, Design, DynamicGlmConfig, DynamicGlmForecast, DynamicGlmPosterior, Family, Panel, Paths,
};
use rustmc_core::forecast_common;

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDynamicGLM>()?;
    m.add_class::<PyDynamicGLMFit>()?;
    m.add_class::<PyDynamicGLMForecast>()?;
    m.add_function(wrap_pyfunction!(dynamic_poisson, m)?)?;
    m.add_function(wrap_pyfunction!(dynamic_negative_binomial, m)?)?;
    m.add_function(wrap_pyfunction!(dynamic_hurdle, m)?)?;
    m.add_function(wrap_pyfunction!(hierarchical_regression, m)?)?;
    Ok(())
}

/// Latent-Gaussian dynamic panel model. It is sampled by block elliptical slice
/// steps, or independently where the posterior is Gaussian and small enough.
/// Each input keeps a group axis, including a single series: y=[[...]].
/// Scales and NB dispersion are fixed; regression coefficients and state paths
/// are inferred jointly. The design automatically includes an intercept.
#[pyclass(name = "BayesianDynamicGLM", frozen, module = "rustmc")]
#[derive(Clone)]
pub(crate) struct PyDynamicGLM {
    config: DynamicGlmConfig,
}

#[pymethods]
impl PyDynamicGLM {
    #[pyo3(signature=(steps, *, groups=1, exog=None, exposure=None, chains=1, draws=1000, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn prior_predictive(
        &self,
        py: Python<'_>,
        steps: usize,
        groups: usize,
        exog: Option<&Bound<'_, PyAny>>,
        exposure: Option<&Bound<'_, PyAny>>,
        chains: usize,
        draws: usize,
        seed: u64,
    ) -> PyResult<PyDynamicGLMForecast> {
        let (exog, _, exposure) = training_panel(exog, exposure)?;
        let config = DynamicGlmConfig {
            chains,
            draws,
            seed,
            ..self.config.clone()
        };
        let inner = py
            .allow_threads(|| {
                dynamic_glm::prior_predictive(
                    &config,
                    groups,
                    steps,
                    exog.as_ref(),
                    exposure.as_ref(),
                )
            })
            .map_err(bayesian_forecast_error)?;
        Ok(PyDynamicGLMForecast {
            inner,
            uncertainty_kind: "parameter_integrated_prior_predictive_conditional_on_fixed_scales",
        })
    }
    #[new]
    #[pyo3(signature=(family="poisson", *, initial_mean=0.0, occurrence_initial_mean=0.0, coefficient_sd=1.0, group_sd=0.5, process_sd=0.1, shared_process_sd=0.0, observation_sd=1.0, dispersion=5.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        family: &str,
        initial_mean: f64,
        occurrence_initial_mean: f64,
        coefficient_sd: f64,
        group_sd: f64,
        process_sd: f64,
        shared_process_sd: f64,
        observation_sd: f64,
        dispersion: f64,
    ) -> PyResult<Self> {
        let family = match family {
            "poisson" => Family::Poisson,
            "negative_binomial" => Family::NegativeBinomial,
            "hurdle_lognormal" => Family::HurdleLogNormal,
            "gaussian" => Family::Gaussian,
            _ => {
                return Err(crate::InferenceError::new_err(
                    "family must be poisson, negative_binomial, hurdle_lognormal, or gaussian",
                ))
            }
        };
        let config = DynamicGlmConfig {
            family,
            initial_mean,
            occurrence_initial_mean,
            coefficient_sd,
            group_sd,
            process_sd,
            shared_process_sd,
            observation_sd,
            dispersion,
            ..Default::default()
        };
        config.validate().map_err(bayesian_forecast_error)?;
        Ok(Self { config })
    }
    #[pyo3(signature=(y, *, exog=None, exposure=None, chains=4, draws=1000, warmup=1000, thin=1, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &self,
        py: Python<'_>,
        y: &Bound<'_, PyAny>,
        exog: Option<&Bound<'_, PyAny>>,
        exposure: Option<&Bound<'_, PyAny>>,
        chains: usize,
        draws: usize,
        warmup: usize,
        thin: usize,
        seed: u64,
    ) -> PyResult<PyDynamicGLMFit> {
        let y = real_matrix(y, "y")?;
        let (exog, columns, exposure) = training_panel(exog, exposure)?;
        let config = DynamicGlmConfig {
            chains,
            draws,
            warmup,
            thin,
            seed,
            ..self.config.clone()
        };
        let mut posterior = py
            .allow_threads(|| {
                dynamic_glm::fit_dynamic_glm(&y, exog.as_ref(), exposure.as_ref(), &config)
            })
            .map_err(bayesian_forecast_error)?;
        posterior.exog_columns = columns.map(|names| names.to_vec());
        Ok(PyDynamicGLMFit {
            posterior,
            observations: y,
        })
    }
}

/// The optional `(group, time, feature)` design and `(group, time)` exposure.
fn panel_inputs(
    exog: Option<&Bound<'_, PyAny>>,
    exposure: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<Design>, Option<Panel>)> {
    Ok((
        exog.map(|exog| real_cube(exog, "exog")).transpose()?,
        optional_matrix(exposure, "exposure")?,
    ))
}

/// [`panel_inputs`] with the names of the design's columns. A panel can be a
/// sequence with one frame per series. Their columns share coefficients by
/// position, so every series must have the same ones in the same order.
fn training_panel(
    exog: Option<&Bound<'_, PyAny>>,
    exposure: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<Design>, Columns, Option<Panel>)> {
    let (design, exposure) = panel_inputs(exog, exposure)?;
    let mut series = Vec::new();
    if let (Some(exog), Some(design)) = (exog.filter(|exog| holds_elements(exog)), &design) {
        for (index, (frame, rows)) in exog.try_iter()?.zip(design).enumerate() {
            series.push(training_columns(&frame?, rows, &format!("exog[{index}]"))?);
        }
    }
    require_same_columns(&series)?;
    Ok((design, series.into_iter().next().flatten(), exposure))
}

fn require_same_columns(series: &[Columns]) -> PyResult<()> {
    if series.windows(2).any(|pair| pair[0] != pair[1]) {
        return Err(PyValueError::new_err(
            "every design of a panel must have the same column names in the same order",
        ));
    }
    Ok(())
}

/// Refuse a future panel with a series whose columns are not the `trained`
/// ones, or, as in training, whose series do not all have the same names. The
/// second also holds for a fit without names.
fn match_panel_columns(trained: Option<&[String]>, exog: &Bound<'_, PyAny>) -> PyResult<()> {
    if !holds_elements(exog) {
        return Ok(());
    }
    let mut series = Vec::new();
    for (index, frame) in exog.try_iter()?.enumerate() {
        let frame = frame?;
        match_columns(trained, &frame, &format!("exog[{index}]"))?;
        series.push(column_names(&frame)?);
    }
    require_same_columns(&series)
}

macro_rules! constructor {
    ($rust_name:ident, $python_name:literal, $family:literal) => {
        #[pyfunction(name=$python_name)]
        #[pyo3(signature=(*, initial_mean=0.0, occurrence_initial_mean=0.0, coefficient_sd=1.0, group_sd=0.5, process_sd=0.1, shared_process_sd=0.0, observation_sd=1.0, dispersion=5.0))]
        #[allow(clippy::too_many_arguments)]
        fn $rust_name(initial_mean: f64, occurrence_initial_mean: f64, coefficient_sd: f64, group_sd: f64, process_sd: f64, shared_process_sd: f64, observation_sd: f64, dispersion: f64) -> PyResult<PyDynamicGLM> {
            PyDynamicGLM::new($family, initial_mean, occurrence_initial_mean, coefficient_sd, group_sd, process_sd, shared_process_sd, observation_sd, dispersion)
        }
    };
}
constructor!(dynamic_poisson, "BayesianDynamicPoisson", "poisson");
constructor!(
    dynamic_negative_binomial,
    "BayesianDynamicNegativeBinomial",
    "negative_binomial"
);
constructor!(
    dynamic_hurdle,
    "BayesianDynamicHurdleLogNormal",
    "hurdle_lognormal"
);
constructor!(
    hierarchical_regression,
    "BayesianHierarchicalDynamicRegression",
    "gaussian"
);

#[pyclass(name = "DynamicGLMFit", frozen, module = "rustmc")]
#[derive(Clone)]
pub(crate) struct PyDynamicGLMFit {
    posterior: DynamicGlmPosterior,
    observations: Panel,
}
#[pymethods]
impl PyDynamicGLMFit {
    fn to_json(&self) -> PyResult<String> {
        self.posterior
            .to_json(&self.observations)
            .map_err(bayesian_forecast_error)
    }
    #[staticmethod]
    fn from_json(json: &str) -> PyResult<Self> {
        let (posterior, observations) =
            DynamicGlmPosterior::from_json(json).map_err(bayesian_forecast_error)?;
        Ok(Self {
            posterior,
            observations,
        })
    }
    #[getter]
    fn chains(&self) -> usize {
        self.posterior.chains.len()
    }
    #[getter]
    fn draws(&self) -> usize {
        self.posterior.config.draws
    }
    #[getter]
    fn groups(&self) -> usize {
        self.posterior.groups
    }
    #[getter]
    fn observed_count(&self) -> usize {
        self.posterior.observed_count
    }
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.posterior.parameter_names()
    }
    fn get_samples_2d<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new(py);
        let values = self.posterior.parameter_samples();
        for (j, name) in self.param_names().iter().enumerate() {
            let array =
                Array2::from_shape_fn((self.chains(), self.draws()), |(c, d)| values[c][d][j]);
            result.set_item(name, array.into_pyarray(py))?;
        }
        Ok(result)
    }
    fn get_samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new(py);
        let values = self.posterior.parameter_samples();
        for (j, name) in self.param_names().iter().enumerate() {
            let flat: Vec<_> = values.iter().flatten().map(|d| d[j]).collect();
            result.set_item(name, flat.into_pyarray(py))?;
        }
        Ok(result)
    }
    /// Training state paths [chain,draw,group,time]. Component 0 is severity or
    /// the count/Gaussian linear predictor; component 1 is hurdle occurrence.
    #[pyo3(signature=(component=0))]
    fn state_samples<'py>(
        &self,
        py: Python<'py>,
        component: usize,
    ) -> PyResult<Bound<'py, PyArray4<f64>>> {
        if component >= self.posterior.chains[0][0].states.len() {
            return Err(crate::InferenceError::new_err(format!(
                "invalid component index {component}; this model has {} state component(s)",
                self.posterior.chains[0][0].states.len()
            )));
        }
        let paths = self
            .posterior
            .chains
            .iter()
            .map(|c| c.iter().map(|d| d.states[component].clone()).collect())
            .collect();
        Ok(path_array(py, &paths))
    }
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        forecast_diagnostics::diagnostics_list(py, &self.posterior.diagnostics())
    }
    /// Every failed or unavailable check of this fit, one dict per check;
    /// see the fit warnings section of the reference.
    fn warnings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let warnings = py.allow_threads(|| self.posterior.warnings());
        forecast_diagnostics::warnings_list(py, &warnings)
    }
    fn summary(&self) -> String {
        let sampler = format!(
            "Sampler: {}; scales and dispersion fixed",
            self.posterior.sampler_description()
        );
        let diagnostics = self.posterior.diagnostics();
        diagnostics.to_table_with_warnings(Some(&sampler), &self.posterior.warnings())
    }
    #[getter]
    fn sampler_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stats = forecast_diagnostics::sampler_stats(
            py,
            &self.posterior.sampler_name(),
            self.chains(),
            self.draws(),
            "population and group coefficients and terminal states; not every historical state",
        )?;
        stats.set_item(
            "likelihood_evaluations",
            &self.posterior.likelihood_evaluations,
        )?;
        stats.set_item("likelihood_evaluations_include_warmup", true)?;
        stats.set_item("fallback_reason", self.posterior.fallback_reason())?;
        let fixed = PyDict::new(py);
        let cfg = &self.posterior.config;
        for (name, value) in [
            ("coefficient_sd", cfg.coefficient_sd),
            ("group_sd", cfg.group_sd),
            ("process_sd", cfg.process_sd),
            ("shared_process_sd", cfg.shared_process_sd),
            ("observation_sd", cfg.observation_sd),
            ("dispersion", cfg.dispersion),
        ] {
            fixed.set_item(name, value)?;
        }
        stats.set_item("fixed_parameters", fixed)?;
        stats.set_item("joint_group_draws", true)?;
        Ok(stats)
    }
    /// The seed `forecast` draws with when no seed is passed, derived from
    /// the seed this fit was sampled with, which its artifact records.
    #[getter]
    fn default_forecast_seed(&self) -> u64 {
        forecast_seed(None, Some(self.posterior.config.seed))
    }
    #[pyo3(signature=(steps, *, exog=None, exposure=None, seed=None))]
    fn forecast(
        &self,
        py: Python<'_>,
        steps: usize,
        exog: Option<&Bound<'_, PyAny>>,
        exposure: Option<&Bound<'_, PyAny>>,
        seed: Option<u64>,
    ) -> PyResult<PyDynamicGLMForecast> {
        let seed = forecast_seed(seed, Some(self.posterior.config.seed));
        // First, because series with columns of their own may not form an array.
        if let Some(exog) = exog {
            match_panel_columns(self.posterior.exog_columns.as_deref(), exog)?;
        }
        let (design, exposure) = panel_inputs(exog, exposure)?;
        let inner = py
            .allow_threads(|| {
                self.posterior
                    .forecast(steps, design.as_ref(), exposure.as_ref(), seed)
            })
            .map_err(bayesian_forecast_error)?;
        Ok(PyDynamicGLMForecast {
            inner,
            uncertainty_kind:
                "parameter_integrated_posterior_predictive_conditional_on_fixed_scales",
        })
    }
    fn to_arviz<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let kwargs = PyDict::new(py);
        kwargs.set_item("posterior", self.get_samples_2d(py)?)?;
        let observed = PyDict::new(py);
        let y = Array2::from_shape_fn((self.groups(), self.posterior.time_count), |(g, t)| {
            self.observations[g][t]
        });
        observed.set_item("y", y.into_pyarray(py))?;
        kwargs.set_item("observed_data", observed)?;
        arviz_from_groups(&py.import("arviz")?, kwargs)
    }
}

#[pyclass(name = "DynamicGLMForecast", frozen, module = "rustmc")]
#[derive(Clone)]
pub(crate) struct PyDynamicGLMForecast {
    inner: DynamicGlmForecast,
    uncertainty_kind: &'static str,
}
#[pymethods]
impl PyDynamicGLMForecast {
    #[getter]
    fn chains(&self) -> usize {
        self.inner.mean_paths.len()
    }
    #[getter]
    fn draws(&self) -> usize {
        self.inner.mean_paths[0].len()
    }
    #[getter]
    fn groups(&self) -> usize {
        self.inner.mean_paths[0][0].len()
    }
    #[getter]
    fn steps(&self) -> usize {
        self.inner.mean_paths[0][0][0].len()
    }
    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        panel_means(py, &self.inner.mean_paths)
    }
    #[getter]
    fn observation_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        panel_means(py, &self.inner.observation_paths)
    }
    #[pyo3(signature=(level=0.95))]
    fn interval<'py>(&self, py: Python<'py>, level: f64) -> PyResult<PanelInterval<'py>> {
        panel_interval(py, &self.inner.observation_paths, level)
    }
    #[pyo3(signature=(level=0.95))]
    fn mean_interval<'py>(&self, py: Python<'py>, level: f64) -> PyResult<PanelInterval<'py>> {
        panel_interval(py, &self.inner.mean_paths, level)
    }
    #[getter]
    fn interval_kind(&self) -> &'static str {
        "pointwise_equal_tailed"
    }
    #[getter]
    fn mean_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray4<f64>> {
        path_array(py, &self.inner.mean_paths)
    }
    #[getter]
    fn observation_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray4<f64>> {
        path_array(py, &self.inner.observation_paths)
    }
    #[getter]
    fn occurrence_samples<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray4<f64>>> {
        (!self.inner.occurrence_paths.is_empty())
            .then(|| path_array(py, &self.inner.occurrence_paths))
    }
    #[getter]
    fn positive_mean_samples<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray4<f64>>> {
        (!self.inner.positive_mean_paths.is_empty())
            .then(|| path_array(py, &self.inner.positive_mean_paths))
    }
    /// Sum groups within each aligned draw, preserving dependence.
    #[getter]
    fn aggregate_observation_samples<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, numpy::PyArray3<f64>>> {
        let paths = &self.inner.observation_paths;
        let mut data = ndarray::Array3::zeros((paths.len(), paths[0].len(), paths[0][0][0].len()));
        for ((c, d, t), value) in data.indexed_iter_mut() {
            *value = paths[c][d].iter().map(|g| g[t]).sum::<f64>();
            if !value.is_finite() {
                return Err(crate::InferenceError::new_err(
                    "aggregate predictive values overflowed",
                ));
            }
        }
        Ok(data.into_pyarray(py))
    }
    #[getter]
    fn uncertainty_kind(&self) -> &'static str {
        self.uncertainty_kind
    }
}
fn path_array<'py>(py: Python<'py>, paths: &Paths) -> Bound<'py, PyArray4<f64>> {
    Array4::from_shape_fn(
        (
            paths.len(),
            paths[0].len(),
            paths[0][0].len(),
            paths[0][0][0].len(),
        ),
        |(c, d, g, t)| paths[c][d][g][t],
    )
    .into_pyarray(py)
}

type PanelInterval<'py> = (
    Bound<'py, numpy::PyArray2<f64>>,
    Bound<'py, numpy::PyArray2<f64>>,
);
/// One group's `[chain][draw][step]` paths, for the shared path summaries.
fn group_paths(paths: &Paths, group: usize) -> forecast_common::Paths {
    paths
        .iter()
        .map(|c| c.iter().map(|d| d[group].clone()).collect())
        .collect()
}
/// Per-group means, shaped `(group, step)`.
fn panel_means<'py>(py: Python<'py>, paths: &Paths) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
    let mut result = Array2::zeros((paths[0][0].len(), paths[0][0][0].len()));
    for g in 0..paths[0][0].len() {
        let values =
            forecast_common::path_means(&group_paths(paths, g)).map_err(bayesian_forecast_error)?;
        for (t, value) in values.into_iter().enumerate() {
            result[(g, t)] = value;
        }
    }
    Ok(result.into_pyarray(py))
}
/// Per-group equal-tailed intervals, each shaped `(group, step)`.
fn panel_interval<'py>(py: Python<'py>, paths: &Paths, level: f64) -> PyResult<PanelInterval<'py>> {
    let probabilities = interval_probabilities(level)?;
    let mut lower = Array2::zeros((paths[0][0].len(), paths[0][0][0].len()));
    let mut upper = lower.clone();
    for g in 0..paths[0][0].len() {
        let quantiles = forecast_common::path_quantiles(&group_paths(paths, g), &probabilities)
            .map_err(bayesian_forecast_error)?;
        for t in 0..paths[0][0][0].len() {
            lower[(g, t)] = quantiles[0].values[t];
            upper[(g, t)] = quantiles[1].values[t];
        }
    }
    Ok((lower.into_pyarray(py), upper.into_pyarray(py)))
}
