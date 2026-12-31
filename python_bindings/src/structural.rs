use crate::forecast_support::*;
use crate::{forecast_diagnostics, InferenceError, StateSpaceError};
use ndarray::Array4;
use numpy::{IntoPyArray, PyArray3, PyArray4};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rustmc_core::structural::{
    self as core, Component, SamplingConfig, StructuralConfig, StructuralPaths,
    StructuralPosterior, VarianceParameter,
};

/// An explicit fixed variance or independent inverse-gamma prior (shape, scale).
#[pyclass(name = "VarianceParameter", frozen, module = "rustmc")]
#[derive(Clone)]
pub(crate) struct PyVarianceParameter {
    inner: VarianceParameter,
}
#[pymethods]
impl PyVarianceParameter {
    #[staticmethod]
    fn fixed(value: f64) -> PyResult<Self> {
        let inner = VarianceParameter::Fixed(value);
        inner.validate().map_err(state_space_error)?;
        Ok(Self { inner })
    }
    #[staticmethod]
    fn inverse_gamma(shape: f64, scale: f64) -> PyResult<Self> {
        let inner = VarianceParameter::InverseGamma { shape, scale };
        inner.validate().map_err(state_space_error)?;
        Ok(Self { inner })
    }
}
/// A named additive component with a proper initial Gaussian state prior.
#[pyclass(name = "StructuralComponent", frozen, module = "rustmc")]
#[derive(Clone)]
pub(crate) struct PyStructuralComponent {
    inner: Component,
}
fn component(inner: Component) -> PyResult<PyStructuralComponent> {
    StructuralConfig {
        components: vec![inner.clone()],
        observation_variance: VarianceParameter::Fixed(1.0),
        student_df: None,
    }
    .validate()
    .map_err(state_space_error)?;
    Ok(PyStructuralComponent { inner })
}
#[pymethods]
impl PyStructuralComponent {
    #[staticmethod]
    fn level(
        name: String,
        innovation: PyRef<'_, PyVarianceParameter>,
        initial_mean: f64,
        initial_variance: f64,
    ) -> PyResult<Self> {
        component(Component::level(
            name,
            innovation.inner.clone(),
            initial_mean,
            initial_variance,
        ))
    }
    #[staticmethod]
    #[pyo3(signature=(name,level_innovation,slope_innovation,initial_mean,initial_covariance,damping=1.0))]
    fn trend(
        name: String,
        level_innovation: PyRef<'_, PyVarianceParameter>,
        slope_innovation: PyRef<'_, PyVarianceParameter>,
        initial_mean: &Bound<'_, PyAny>,
        initial_covariance: &Bound<'_, PyAny>,
        damping: f64,
    ) -> PyResult<Self> {
        let initial_mean = real_vector(initial_mean, "initial_mean")?;
        let covariance = matrix(
            real_matrix(initial_covariance, "initial_covariance")?,
            initial_mean.len(),
        )?;
        component(
            Component::trend(
                name,
                damping,
                level_innovation.inner.clone(),
                slope_innovation.inner.clone(),
                initial_mean,
                covariance,
            )
            .map_err(state_space_error)?,
        )
    }
    #[staticmethod]
    fn seasonal(
        name: String,
        period: f64,
        harmonics: usize,
        innovation: PyRef<'_, PyVarianceParameter>,
        initial_variance: f64,
    ) -> PyResult<Self> {
        component(
            Component::seasonal(
                name,
                period,
                harmonics,
                innovation.inner.clone(),
                initial_variance,
            )
            .map_err(state_space_error)?,
        )
    }
    /// innovations=None makes all coefficients static; provide one variance per
    /// coefficient to allow dynamic coefficients. Exog columns follow component order.
    #[staticmethod]
    #[pyo3(signature=(name,initial_mean,initial_covariance,innovations=None))]
    fn regression(
        name: String,
        initial_mean: &Bound<'_, PyAny>,
        initial_covariance: &Bound<'_, PyAny>,
        innovations: Option<Vec<PyRef<'_, PyVarianceParameter>>>,
    ) -> PyResult<Self> {
        let initial_mean = real_vector(initial_mean, "initial_mean")?;
        let covariance = matrix(
            real_matrix(initial_covariance, "initial_covariance")?,
            initial_mean.len(),
        )?;
        let q = innovations
            .map(|v| v.iter().map(|q| q.inner.clone()).collect())
            .unwrap_or_else(|| vec![VarianceParameter::Fixed(0.0); initial_mean.len()]);
        component(Component::regression(name, initial_mean, covariance, q))
    }
    #[staticmethod]
    fn ar(
        name: String,
        coefficients: &Bound<'_, PyAny>,
        innovation: PyRef<'_, PyVarianceParameter>,
        initial_mean: &Bound<'_, PyAny>,
        initial_covariance: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let initial_mean = real_vector(initial_mean, "initial_mean")?;
        let covariance = matrix(
            real_matrix(initial_covariance, "initial_covariance")?,
            initial_mean.len(),
        )?;
        component(
            Component::ar(
                name,
                real_vector(coefficients, "coefficients")?,
                innovation.inner.clone(),
                initial_mean,
                covariance,
            )
            .map_err(state_space_error)?,
        )
    }
    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }
}
fn matrix(rows: Vec<Vec<f64>>, d: usize) -> PyResult<Vec<f64>> {
    if rows.len() != d || rows.iter().any(|r| r.len() != d) {
        return Err(StateSpaceError::new_err(
            "initial covariance must be square and match initial mean",
        ));
    }
    Ok(rows.into_iter().flatten().collect())
}
#[pyclass(name = "StructuralModel", frozen, module = "rustmc")]
#[derive(Clone)]
pub(crate) struct PyStructuralModel {
    inner: StructuralConfig,
}
#[pymethods]
impl PyStructuralModel {
    #[new]
    #[pyo3(signature=(components,observation_variance,student_df=None))]
    fn new(
        components: Vec<PyRef<'_, PyStructuralComponent>>,
        observation_variance: PyRef<'_, PyVarianceParameter>,
        student_df: Option<f64>,
    ) -> PyResult<Self> {
        let inner = StructuralConfig {
            components: components.iter().map(|c| c.inner.clone()).collect(),
            observation_variance: observation_variance.inner.clone(),
            student_df,
        };
        inner.validate().map_err(state_space_error)?;
        Ok(Self { inner })
    }
    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(state_space_error)
    }
    #[staticmethod]
    fn from_json(value: &str) -> PyResult<Self> {
        Ok(Self {
            inner: StructuralConfig::from_json(value).map_err(state_space_error)?,
        })
    }
    #[getter]
    fn component_names(&self) -> Vec<String> {
        self.inner
            .components
            .iter()
            .map(|c| c.name.clone())
            .collect()
    }
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }
    #[pyo3(signature=(observations,*,exog=None,chains=4,draws=1000,warmup=500,thin=1,seed=42,store_states=false))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &self,
        py: Python<'_>,
        observations: &Bound<'_, PyAny>,
        exog: Option<&Bound<'_, PyAny>>,
        chains: usize,
        draws: usize,
        warmup: usize,
        thin: usize,
        seed: u64,
        store_states: bool,
    ) -> PyResult<PyStructuralFit> {
        let observations = real_vector(observations, "observations")?;
        let design = optional_matrix(exog, "exog")?;
        let columns = match (exog, &design) {
            (Some(exog), Some(design)) => training_columns(exog, design, "exog")?,
            _ => None,
        };
        let config = SamplingConfig {
            chains,
            draws,
            warmup,
            thinning: thin,
            seed,
            store_states,
        };
        let mut inner = py
            .allow_threads(|| core::fit(&observations, design.as_deref(), &self.inner, &config))
            .map_err(inference_error)?;
        inner.exog_columns = columns.map(|names| names.to_vec());
        Ok(PyStructuralFit { inner })
    }
    #[pyo3(signature=(steps,*,exog=None,draws=1000,seed=43))]
    fn prior_predict(
        &self,
        py: Python<'_>,
        steps: usize,
        exog: Option<&Bound<'_, PyAny>>,
        draws: usize,
        seed: u64,
    ) -> PyResult<PyStructuralForecast> {
        let exog = optional_matrix(exog, "exog")?;
        let inner = py
            .allow_threads(|| {
                self.inner
                    .prior_predict(steps, exog.as_deref(), draws, seed)
            })
            .map_err(inference_error)?;
        Ok(PyStructuralForecast {
            inner,
            uncertainty_kind: "parameter_integrated_prior_predictive",
            names: self.component_names(),
        })
    }
}
#[pyclass(name = "StructuralFit", frozen, module = "rustmc")]
pub(crate) struct PyStructuralFit {
    inner: StructuralPosterior,
}
#[pymethods]
impl PyStructuralFit {
    #[getter]
    fn chains(&self) -> usize {
        chain_shape(&self.inner.chains).0
    }
    #[getter]
    fn draws(&self) -> usize {
        chain_shape(&self.inner.chains).1
    }
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.parameter_names()
    }
    fn get_samples_2d<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let output = PyDict::new(py);
        let samples = self.inner.parameter_samples();
        for (j, name) in self.param_names().iter().enumerate() {
            output.set_item(name, draw_array(py, &samples, |draw| draw[j]))?;
        }
        Ok(output)
    }
    fn get_samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let output = PyDict::new(py);
        let samples = self.inner.parameter_samples();
        for (j, name) in self.param_names().iter().enumerate() {
            let flat: Vec<_> = samples.iter().flatten().map(|d| d[j]).collect();
            output.set_item(name, flat.into_pyarray(py))?;
        }
        Ok(output)
    }
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        forecast_diagnostics::diagnostics_list(py, &self.inner.diagnostics())
    }
    /// Every failed or unavailable check of this fit, one dict per check;
    /// see the fit warnings section of the reference.
    fn warnings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let warnings = py.allow_threads(|| self.inner.warnings());
        forecast_diagnostics::warnings_list(py, &warnings)
    }
    fn summary(&self) -> String {
        let name = self.inner.sampler_name();
        let steps = match (
            self.inner.states_integrated_out,
            self.inner.config.student_df.is_some(),
        ) {
            (true, true) => "Gibbs over variances with states integrated out (slice steps), and Student-t Gamma precisions given states",
            (true, false) => "Gibbs over variances with states integrated out (slice steps)",
            (false, _) => "an earlier version's Gibbs over variances given sampled states",
        };
        let sampler = format!("Sampler: {name}: {steps}");
        self.inner
            .diagnostics()
            .to_table_with_warnings(Some(&sampler), &self.inner.warnings())
    }
    #[getter]
    fn sampler_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let name = self.inner.sampler_name();
        let stats = forecast_diagnostics::sampler_stats(py, name, self.chains(), self.draws(), "innovation/noise variances and terminal states; not every historical state or Student-t precision")?;
        stats.set_item("student_df", self.inner.config.student_df)?;
        Ok(stats)
    }
    #[getter]
    fn model(&self) -> PyStructuralModel {
        PyStructuralModel {
            inner: self.inner.config.clone(),
        }
    }
    #[getter]
    fn component_names(&self) -> Vec<String> {
        self.inner
            .config
            .components
            .iter()
            .map(|c| c.name.clone())
            .collect()
    }
    #[getter]
    fn variance_names(&self) -> Vec<String> {
        let mut names = self.inner.config.variance_names();
        names.push("observation_variance".into());
        names
    }
    /// Variance draws, shape (chain, draw, state_dimension+1).
    #[getter]
    fn variance_draws<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        let d = self.inner.config.dimension();
        draw_vector_array(py, &self.inner.chains, d + 1, |draw, k| {
            if k == d {
                draw.observation_variance
            } else {
                draw.variances[k]
            }
        })
    }
    #[getter]
    fn terminal_states<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        let d = self.inner.config.dimension();
        draw_vector_array(py, &self.inner.chains, d, |draw, k| draw.terminal_state[k])
    }
    /// Historical states include x[-1] at index zero.
    #[getter]
    fn states<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray4<f64>>> {
        let states = self
            .inner
            .chains
            .iter()
            .map(|c| {
                c.iter()
                    .map(|d| {
                        d.states
                            .clone()
                            .ok_or_else(|| InferenceError::new_err("fit with store_states=True"))
                    })
                    .collect::<PyResult<Vec<_>>>()
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(array4(py, &states))
    }
    #[getter]
    fn historical_components<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray4<f64>>> {
        Ok(array4(
            py,
            &self
                .inner
                .historical_components()
                .map_err(inference_error)?,
        ))
    }
    /// The seed `forecast` draws with when no seed is passed: derived from
    /// the seed this fit was sampled with, or 43, the fixed default through
    /// 0.16.0, for a fit loaded from a version 1 artifact, which did not
    /// record its seed.
    #[getter]
    fn default_forecast_seed(&self) -> u64 {
        forecast_seed(None, self.inner.seed)
    }
    #[pyo3(signature=(steps,*,exog=None,seed=None))]
    fn forecast(
        &self,
        py: Python<'_>,
        steps: usize,
        exog: Option<&Bound<'_, PyAny>>,
        seed: Option<u64>,
    ) -> PyResult<PyStructuralForecast> {
        let seed = forecast_seed(seed, self.inner.seed);
        let design = optional_matrix(exog, "exog")?;
        if let Some(exog) = exog {
            match_columns(self.inner.exog_columns.as_deref(), exog, "exog")?;
        }
        let inner = py
            .allow_threads(|| self.inner.forecast(steps, design.as_deref(), seed))
            .map_err(inference_error)?;
        Ok(PyStructuralForecast {
            inner,
            uncertainty_kind: "parameter_integrated_posterior_predictive",
            names: self.component_names(),
        })
    }
    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(inference_error)
    }
    #[staticmethod]
    fn from_json(value: &str) -> PyResult<Self> {
        Ok(Self {
            inner: StructuralPosterior::from_json(value).map_err(inference_error)?,
        })
    }
}
/// Per-draw `[time][coordinate]` values, shaped `(chain, draw, time, coordinate)`.
fn array4<'py>(py: Python<'py>, v: &[Vec<Vec<Vec<f64>>>]) -> Bound<'py, PyArray4<f64>> {
    let (chains, draws) = chain_shape(v);
    let first = v.first().and_then(|chain| chain.first());
    let h = first.map_or(0, Vec::len);
    let d = first.and_then(|times| times.first()).map_or(0, Vec::len);
    Array4::from_shape_fn((chains, draws, h, d), |(i, j, k, l)| v[i][j][k][l]).into_pyarray(py)
}
#[pyclass(name = "StructuralForecast", frozen, module = "rustmc")]
pub(crate) struct PyStructuralForecast {
    inner: StructuralPaths,
    uncertainty_kind: &'static str,
    names: Vec<String>,
}
#[pymethods]
impl PyStructuralForecast {
    #[getter]
    fn chains(&self) -> usize {
        chain_shape(&self.inner.observations).0
    }
    #[getter]
    fn draws(&self) -> usize {
        chain_shape(&self.inner.observations).1
    }
    #[getter]
    fn steps(&self) -> usize {
        self.inner
            .observations
            .first()
            .and_then(|chain| chain.first())
            .map_or(0, Vec::len)
    }
    #[getter]
    fn mean_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        path_array(py, &self.inner.means)
    }
    #[getter]
    fn observation_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        path_array(py, &self.inner.observations)
    }
    #[getter]
    fn uncertainty_kind(&self) -> &'static str {
        self.uncertainty_kind
    }
    #[getter]
    fn component_names(&self) -> Vec<String> {
        self.names.clone()
    }
    #[getter]
    fn state_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray4<f64>> {
        array4(py, &self.inner.states)
    }
    #[getter]
    fn component_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray4<f64>> {
        array4(py, &self.inner.components)
    }
    #[getter]
    fn cumulative_observation_samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        path_array(py, &self.inner.cumulative)
    }
    /// Deprecated name of `state_samples`.
    #[getter]
    fn state_paths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray4<f64>>> {
        warn_renamed(py, "state_paths", "state_samples")?;
        Ok(self.state_samples(py))
    }
    /// Deprecated name of `component_samples`.
    #[getter]
    fn component_paths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray4<f64>>> {
        warn_renamed(py, "component_paths", "component_samples")?;
        Ok(self.component_samples(py))
    }
    /// Deprecated name of `mean_samples`.
    #[getter]
    fn mean_paths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        warn_renamed(py, "mean_paths", "mean_samples")?;
        Ok(self.mean_samples(py))
    }
    /// Deprecated name of `observation_samples`.
    #[getter]
    fn observation_paths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        warn_renamed(py, "observation_paths", "observation_samples")?;
        Ok(self.observation_samples(py))
    }
    /// Deprecated name of `cumulative_observation_samples`.
    #[getter]
    fn cumulative_observation_paths<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        warn_renamed(
            py,
            "cumulative_observation_paths",
            "cumulative_observation_samples",
        )?;
        Ok(self.cumulative_observation_samples(py))
    }
}
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVarianceParameter>()?;
    m.add_class::<PyStructuralComponent>()?;
    m.add_class::<PyStructuralModel>()?;
    m.add_class::<PyStructuralFit>()?;
    m.add_class::<PyStructuralForecast>()?;
    Ok(())
}
