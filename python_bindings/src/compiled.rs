//! `CompiledModel` and `BoundModel`: structure compiled once, data bound per use.
use crate::batch::{BatchResult, PyBatchFit};
use crate::data_input::{data_inputs_from_maps, parse_data_dict, Data1d, Data2d, MatrixColumns};
use crate::fit_result::FitResult;
use crate::model_artifact;
use crate::model_error;
use crate::pathfinder::{init_config, Init, PyPathfinderResult};
use crate::sampling::SamplerOptions;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rustmc_core::data::{BindError, DataBinding as CoreDataBinding, DataInputs, MatrixBinding};
use rustmc_core::graph::Graph;
use rustmc_core::model::GraphModel;
use rustmc_core::pathfinder::PathfinderConfig;
use rustmc_core::sampler::{BatchSeedPolicy, BoundBatchOptions};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

#[pyclass(name = "BoundModel", frozen, module = "rustmc")]
#[derive(Clone)]
pub(crate) struct PyBoundModel {
    pub(crate) structure: Arc<Graph>,
    pub(crate) binding: CoreDataBinding,
}

#[pyclass(name = "CompiledModel", frozen, module = "rustmc")]
#[derive(Clone)]
pub(crate) struct PyCompiledModel {
    pub(crate) model: GraphModel,
    /// Data bound at build time (or a fit's training data), used for any key
    /// a call does not supply.
    pub(crate) default_data_1d: Data1d,
    pub(crate) default_data_2d: Data2d,
    pub(crate) default_columns: MatrixColumns,
}

/// `key` is supplied both for a whole batch and by one of its datasets.
fn shared_conflict(key: &str) -> PyErr {
    PyValueError::new_err(format!(
        "data key '{key}' appears in both shared and per-dataset inputs"
    ))
}

impl PyCompiledModel {
    fn structure(&self) -> &Arc<Graph> {
        &self.model.structure
    }

    /// Bind one dataset, given as a dict or a `BoundModel` of this model.
    ///
    /// Dict entries override `base`; a key in `shared` may not be overridden,
    /// because a batch shares that payload across every dataset. A
    /// `BoundModel` holds every key already, so it takes no `shared` ones.
    fn bind_dataset(
        &self,
        value: &Bound<'_, PyAny>,
        id: String,
        base: &DataInputs,
        shared: &HashSet<String>,
    ) -> PyResult<CoreDataBinding> {
        if let Ok(bound) = value.downcast::<PyBoundModel>() {
            let bound = bound.borrow();
            if !Arc::ptr_eq(&bound.structure, self.structure()) {
                return Err(PyValueError::new_err(
                    "BoundModel belongs to a different CompiledModel",
                ));
            }
            let read = self.structure().schema.required_keys();
            let read: BTreeSet<&str> = read.into_iter().collect();
            let shared: BTreeSet<&str> = shared.iter().map(String::as_str).collect();
            if let Some(key) = shared.difference(&read).next() {
                let error = BindError::unexpected_key(key, &read);
                return Err(PyValueError::new_err(error.to_string()));
            }
            if let Some(key) = shared.first() {
                return Err(shared_conflict(key));
            }
            let mut binding = bound.binding.clone();
            binding.set_id(id);
            return self.validated(binding);
        }
        let dict = value.downcast::<PyDict>().map_err(|_| {
            PyValueError::new_err("data must be a dict or a BoundModel from this compiled model")
        })?;
        let (extra_1d, extra_2d, mut columns) = parse_data_dict(dict)?;
        if let Some(key) = extra_1d
            .keys()
            .chain(extra_2d.keys())
            .find(|key| shared.contains(*key))
        {
            return Err(shared_conflict(key));
        }
        // Cloning the base clones Arc handles only, so a default or shared
        // payload stays one allocation however many datasets use it.
        let mut inputs = base.clone();
        for (key, values) in extra_1d {
            inputs.matrices.remove(&key);
            inputs.vectors.insert(key, Arc::from(values));
        }
        for (key, (values, n_rows, n_cols)) in extra_2d {
            inputs.vectors.remove(&key);
            let matrix = MatrixBinding {
                data: Arc::from(values),
                n_rows,
                n_cols,
                columns: columns.remove(&key),
            };
            inputs.matrices.insert(key, matrix);
        }
        let binding = CoreDataBinding::bind(&self.structure().schema, inputs, id, true, true)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.validated(binding)
    }

    fn validated(&self, binding: CoreDataBinding) -> PyResult<CoreDataBinding> {
        binding
            .validate_for(self.structure())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(binding)
    }

    fn default_inputs(&self) -> DataInputs {
        data_inputs_from_maps(
            &self.default_data_1d,
            &self.default_data_2d,
            &self.default_columns,
        )
    }

    fn bind_any(&self, value: &Bound<'_, PyAny>, id: String) -> PyResult<CoreDataBinding> {
        self.bind_dataset(value, id, &self.default_inputs(), &HashSet::new())
    }
}

#[pymethods]
impl PyBoundModel {
    #[getter]
    fn id(&self) -> &str {
        self.binding.id()
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.binding.n_obs()
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &self,
        _exc_type: &Bound<'_, PyAny>,
        _exc_value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> bool {
        false
    }
}

#[pymethods]
impl PyCompiledModel {
    /// Versioned declarative artifact; excludes all bound training data and defaults.
    fn to_json(&self) -> PyResult<String> {
        model_artifact::encode(self)
    }
    #[staticmethod]
    fn from_json(text: &str) -> PyResult<Self> {
        model_artifact::decode(text)
    }

    /// Evaluate the native graph target and gradient in unconstrained coordinates.
    fn log_density<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'_, PyAny>,
        position: Vec<f64>,
    ) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
        let binding = self.bind_any(data, "0".into())?;
        let (log_density, gradient) = self
            .model
            .log_density(&binding, &position)
            .map_err(model_error)?;
        Ok((log_density, gradient.into_pyarray(py)))
    }
    #[getter]
    fn dimensions(&self) -> HashMap<String, String> {
        let schema = &self.structure().schema;
        schema
            .observations
            .iter()
            .chain(&schema.vectors)
            .chain(&schema.matrices)
            .map(|s| (s.key.clone(), s.dim.clone()))
            .collect()
    }
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.structure().param_names.clone()
    }

    #[getter]
    fn required_keys(&self) -> Vec<String> {
        self.structure()
            .schema
            .required_keys()
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    /// Stable for this process and useful for verifying Arc structure sharing.
    #[getter]
    fn structure_id(&self) -> usize {
        Arc::as_ptr(self.structure()) as usize
    }

    #[pyo3(signature = (data, id="0", strict=true, check_finite=true))]
    fn bind(
        &self,
        data: &Bound<'_, PyDict>,
        id: &str,
        strict: bool,
        check_finite: bool,
    ) -> PyResult<PyBoundModel> {
        let mut inputs = self.default_inputs();
        let (extra_1d, extra_2d, columns) = parse_data_dict(data)?;
        let extra = data_inputs_from_maps(&extra_1d, &extra_2d, &columns);
        for key in extra_1d.keys() {
            inputs.matrices.remove(key);
        }
        for key in extra_2d.keys() {
            inputs.vectors.remove(key);
        }
        inputs.vectors.extend(extra.vectors);
        inputs.matrices.extend(extra.matrices);
        let binding = CoreDataBinding::bind(
            &self.structure().schema,
            inputs,
            id.to_string(),
            strict,
            check_finite,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyBoundModel {
            structure: Arc::clone(self.structure()),
            binding: self.validated(binding)?,
        })
    }

    #[pyo3(signature = (data, chains=4, draws=1000, warmup=500, seed=42, threads=0, step_size=0.0, target_accept=0.8, sampler="nuts", max_tree_depth=10, num_leapfrog_steps=15, show_progress=true, init=None, metric="auto"))]
    #[allow(clippy::too_many_arguments)]
    fn sample(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        chains: usize,
        draws: usize,
        warmup: usize,
        seed: u64,
        threads: usize,
        step_size: f64,
        target_accept: f64,
        sampler: &str,
        max_tree_depth: usize,
        num_leapfrog_steps: usize,
        show_progress: bool,
        init: Option<&Bound<'_, PyAny>>,
        metric: &str,
    ) -> PyResult<FitResult> {
        // First, as when pyo3 converted `init` before the body ran.
        let init = Init::parse(init)?;
        let config = SamplerOptions {
            chains,
            draws,
            warmup,
            seed,
            step_size,
            target_accept,
            sampler,
            max_tree_depth,
            num_leapfrog_steps,
            show_progress,
            metric,
        }
        .single(threads)?;
        let binding = self.bind_any(data, "0".to_string())?;
        let model = &self.model;
        let fit = py
            .allow_threads(|| match init {
                Init::Random => model.sample(binding, config, None),
                Init::Positions(positions) => model.sample(binding, config, Some(positions)),
                Init::Pathfinder => model
                    .sample_with_pathfinder_init(binding, config, &init_config(seed, threads))
                    .map(|(fit, _)| fit),
            })
            .map_err(model_error)?;
        Ok(FitResult::new(fit))
    }

    /// Pathfinder variational inference on one dataset; see the API
    /// reference for the arguments, which mirror Stan's.
    #[pyo3(signature = (data, num_paths=4, draws=1000, num_psis_draws=1000, num_elbo_draws=25, history_size=5, max_lbfgs_iters=1000, seed=42, threads=0, psis_resample=true, init=None, init_alpha=1e-3, tol_obj=1e-12, tol_rel_obj=1e4, tol_grad=1e-8, tol_rel_grad=1e7, tol_param=1e-8))]
    #[allow(clippy::too_many_arguments)]
    fn pathfinder(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        num_paths: usize,
        draws: usize,
        num_psis_draws: usize,
        num_elbo_draws: usize,
        history_size: usize,
        max_lbfgs_iters: usize,
        seed: u64,
        threads: usize,
        psis_resample: bool,
        init: Option<Vec<Vec<f64>>>,
        init_alpha: f64,
        tol_obj: f64,
        tol_rel_obj: f64,
        tol_grad: f64,
        tol_rel_grad: f64,
        tol_param: f64,
    ) -> PyResult<PyPathfinderResult> {
        let config = PathfinderConfig {
            num_paths,
            num_draws: draws,
            num_psis_draws,
            num_elbo_draws,
            history_size,
            max_lbfgs_iters,
            init_alpha,
            tol_obj,
            tol_rel_obj,
            tol_grad,
            tol_rel_grad,
            tol_param,
            psis_resample,
            seed,
            num_threads: threads,
        };
        config.validate().map_err(PyValueError::new_err)?;
        let binding = self.bind_any(data, "0".to_string())?;
        let model = &self.model;
        let found = py
            .allow_threads(|| model.pathfinder(&binding, &config, init))
            .map_err(model_error)?;
        Ok(PyPathfinderResult {
            inner: Arc::new(found),
        })
    }

    /// Experimental and private, for `benchmarks/adaptation_attribution.py`;
    /// not a supported API and free to change or vanish.
    ///
    /// NUTS as `sample` runs it, also returning each chain's final inverse
    /// metric and per-transition telemetry (warmup included). With
    /// `inverse_metrics` and `step_sizes`, one of each per chain, chain `c`
    /// uses that metric and step size for every transition and adapts
    /// neither; a metric of `d` values is a diagonal inverse metric (position
    /// variances) and one of `d * d` a dense, row-major position covariance.
    #[pyo3(signature = (data, chains=4, draws=1000, warmup=1000, seed=42, threads=1, target_accept=0.8, max_tree_depth=10, metric="auto", init=None, inverse_metrics=None, step_sizes=None))]
    #[allow(clippy::too_many_arguments)]
    fn _experimental_nuts<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'_, PyAny>,
        chains: usize,
        draws: usize,
        warmup: usize,
        seed: u64,
        threads: usize,
        target_accept: f64,
        max_tree_depth: usize,
        metric: &str,
        init: Option<Vec<Vec<f64>>>,
        inverse_metrics: Option<Vec<Vec<f64>>>,
        step_sizes: Option<Vec<f64>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        use rustmc_core::nuts::FrozenAdaptation;
        let config = SamplerOptions {
            chains,
            draws,
            warmup,
            seed,
            step_size: 0.0,
            target_accept,
            sampler: "nuts",
            max_tree_depth,
            num_leapfrog_steps: 15,
            show_progress: false,
            metric,
        }
        .single(threads)?;
        let dim = self.structure().param_count;
        let frozen = match (inverse_metrics, step_sizes) {
            (None, None) => None,
            (Some(metrics), Some(steps)) if metrics.len() == steps.len() => Some(
                metrics
                    .iter()
                    .zip(steps)
                    .map(|(values, step)| {
                        if values.len() == dim {
                            FrozenAdaptation::diagonal(values, step)
                        } else {
                            FrozenAdaptation::dense(values, dim, step)
                        }
                    })
                    .collect::<Result<Vec<_>, String>>()
                    .map_err(PyValueError::new_err)?,
            ),
            _ => {
                return Err(PyValueError::new_err(
                    "inverse_metrics and step_sizes go together, one of each per chain",
                ))
            }
        };
        let binding = self.bind_any(data, "0".to_string())?;
        let structure = Arc::clone(self.structure());
        let fit = py
            .allow_threads(|| {
                rustmc_core::sampler::sample_nuts_experimental(
                    structure,
                    binding.clone(),
                    config,
                    init,
                    frozen,
                )
            })
            .map_err(PyValueError::new_err)?;
        let per_chain = pyo3::types::PyList::empty(py);
        for (chain, blocks) in fit.inverse_metrics.iter().enumerate() {
            let entry = PyDict::new(py);
            let metric = pyo3::types::PyList::empty(py);
            for block in blocks {
                let item = PyDict::new(py);
                item.set_item("start", block.start)?;
                item.set_item("len", block.len)?;
                item.set_item("dense", block.dense)?;
                item.set_item("values", block.values.clone().into_pyarray(py))?;
                metric.append(item)?;
            }
            entry.set_item("inverse_metric", metric)?;
            entry.set_item("step_size", fit.result.step_sizes[chain])?;
            let transitions = &fit.result.transitions[chain];
            let column = |f: &dyn Fn(&rustmc_core::hmc::TransitionStats) -> f64| {
                transitions.iter().map(f).collect::<Vec<f64>>()
            };
            entry.set_item(
                "n_leapfrog",
                column(&|t| t.num_leapfrog_steps as f64).into_pyarray(py),
            )?;
            entry.set_item(
                "tree_depth",
                column(&|t| t.tree_depth.map_or(f64::NAN, |d| d as f64)).into_pyarray(py),
            )?;
            entry.set_item("accept_prob", column(&|t| t.accept_prob).into_pyarray(py))?;
            entry.set_item(
                "divergent",
                column(&|t| f64::from(u8::from(t.divergent))).into_pyarray(py),
            )?;
            entry.set_item(
                "is_warmup",
                column(&|t| f64::from(u8::from(t.is_warmup))).into_pyarray(py),
            )?;
            entry.set_item("step_size_used", column(&|t| t.step_size).into_pyarray(py))?;
            per_chain.append(entry)?;
        }
        let model_fit = rustmc_core::model::ModelFit::new(self.model.clone(), binding, fit.result)
            .map_err(model_error)?;
        let out = PyDict::new(py);
        out.set_item("fit", FitResult::new(model_fit).into_pyobject(py)?)?;
        out.set_item("chains", per_chain)?;
        Ok(out)
    }

    /// Lazily fit stable-ID datasets; the Python stream bounds chunk retention.
    #[pyo3(signature = (datasets, **options))]
    fn sample_iter<'py>(
        slf: PyRef<'py, Self>,
        datasets: &Bound<'py, PyAny>,
        options: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        py.import("rustmc.batch")?
            .getattr("sample_iter")?
            .call((slf, datasets), options)
    }

    #[pyo3(signature = (datasets, ids=None, shared=None, chains=1, draws=500, warmup=300, seed=42, sampler="nuts", step_size=0.0, target_accept=0.8, max_tree_depth=8, num_leapfrog_steps=15, show_progress=true, threads=1, chunk_size=64, errors="raise", seed_policy="cell_id_v1", init=None, metric="auto"))]
    #[allow(clippy::too_many_arguments)]
    fn sample_batch(
        &self,
        py: Python<'_>,
        datasets: Vec<Bound<'_, PyAny>>,
        ids: Option<Vec<String>>,
        shared: Option<&Bound<'_, PyDict>>,
        chains: usize,
        draws: usize,
        warmup: usize,
        seed: u64,
        sampler: &str,
        step_size: f64,
        target_accept: f64,
        max_tree_depth: usize,
        num_leapfrog_steps: usize,
        show_progress: bool,
        threads: usize,
        chunk_size: usize,
        errors: &str,
        seed_policy: &str,
        init: Option<&Bound<'_, PyDict>>,
        metric: &str,
    ) -> PyResult<PyBatchFit> {
        let config = SamplerOptions {
            chains,
            draws,
            warmup,
            seed,
            step_size,
            target_accept,
            sampler,
            max_tree_depth,
            num_leapfrog_steps,
            show_progress,
            metric,
        }
        .batch()?;
        let collect_errors = match errors {
            "raise" => false,
            "collect" => true,
            _ => return Err(PyValueError::new_err("errors must be 'raise' or 'collect'")),
        };
        let seed_policy = match seed_policy {
            "cell_id_v1" => BatchSeedPolicy::CellIdV1,
            "position_v0" => BatchSeedPolicy::PositionV0,
            _ => {
                return Err(PyValueError::new_err(
                    "seed_policy must be 'cell_id_v1' or 'position_v0'",
                ))
            }
        };
        let ids = ids.unwrap_or_else(|| (0..datasets.len()).map(|i| i.to_string()).collect());
        if ids.len() != datasets.len() {
            return Err(PyValueError::new_err(
                "ids length must equal datasets length",
            ));
        }
        let mut unique = HashSet::new();
        if ids.iter().any(|id| !unique.insert(id)) {
            return Err(PyValueError::new_err("dataset ids must be unique"));
        }
        let mut initial_positions = HashMap::new();
        let mut initial_errors = HashMap::new();
        if let Some(initial) = init {
            for (key, value) in initial.iter() {
                let id: String = key.extract()?;
                if !ids.contains(&id) {
                    return Err(PyValueError::new_err(format!(
                        "initialization supplied for unknown dataset ID '{id}'"
                    )));
                }
                match value.extract::<Vec<Vec<f64>>>() {
                    Ok(positions) => {
                        initial_positions.insert(id, positions);
                    }
                    Err(error) => {
                        initial_errors.insert(id, format!("invalid init: {error}"));
                    }
                }
            }
        }
        // Convert defaults and shared payloads once, so every dataset shares
        // them rather than holding its own copy.
        let mut base = self.default_inputs();
        let mut shared_keys = HashSet::new();
        if let Some(shared) = shared {
            let (shared_1d, shared_2d, columns) = parse_data_dict(shared)?;
            for key in shared_1d.keys() {
                base.matrices.remove(key);
            }
            for key in shared_2d.keys() {
                base.vectors.remove(key);
            }
            shared_keys.extend(shared_1d.keys().cloned());
            shared_keys.extend(shared_2d.keys().cloned());
            let shared = data_inputs_from_maps(&shared_1d, &shared_2d, &columns);
            base.vectors.extend(shared.vectors);
            base.matrices.extend(shared.matrices);
        }
        let bindings = datasets
            .iter()
            .zip(&ids)
            .map(|(data, id)| {
                let binding = match initial_errors.get(id) {
                    Some(error) => Err(PyValueError::new_err(error.clone())),
                    None => self.bind_dataset(data, id.clone(), &base, &shared_keys),
                };
                (id.clone(), binding.map_err(|error| error.to_string()))
            })
            .collect();
        let options = BoundBatchOptions {
            threads,
            chunk_size,
            collect_errors,
            seed_policy,
        };
        let model = &self.model;
        let results = py
            .allow_threads(|| model.sample_batch(bindings, config, options, initial_positions))
            .map_err(model_error)?
            .into_iter()
            .map(|fit| fit.map(BatchResult::new))
            .collect();
        Ok(PyBatchFit { ids, results })
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &self,
        _exc_type: &Bound<'_, PyAny>,
        _exc_value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> bool {
        false
    }

    fn __repr__(&self) -> String {
        format!(
            "CompiledModel(params={}, required_keys={:?})",
            self.structure().param_count,
            self.required_keys()
        )
    }
}
