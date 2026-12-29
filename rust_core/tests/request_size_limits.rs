//! A request too large to hold must come back as an error. A Rust allocation
//! that fails aborts the process, so without these checks an oversized
//! `draws`, prior-predictive sample count or prediction size took the Python
//! interpreter down with it.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rustmc_core::data::{DataBinding, DataInputs};
use rustmc_core::distributions::Normal;
use rustmc_core::forecast_batch::execute_batch;
use rustmc_core::graph::Graph;
use rustmc_core::model::{compile, GraphModel, ModelSpec};
use rustmc_core::pathfinder::{sample_target_with_pathfinder_init, PathfinderConfig};
use rustmc_core::sampler::{
    sample, sample_batch_cells, BatchCell, BatchSampleConfig, BatchSeedPolicy, BoundBatchOptions,
    SampleResult, SamplerConfig, MAX_THREADS,
};
use rustmc_core::target::LogDensity;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const HUGE: usize = 1_000_000_000_000;

fn intercept_model() -> GraphModel {
    let definition: ModelSpec = serde_json::from_value(serde_json::json!({
        "dimensions": {}, "potentials": [], "deterministics": [],
        "priors": [{"Normal": {"name": "mu", "mu": {"Const": 0.0}, "sigma": {"Const": 1.0}}}],
        "likelihoods": [{
            "family": "Normal", "name": "obs", "mu_expr": {"Param": "mu"},
            "sigma": {"Const": 1.0}, "observed_key": "y"
        }]
    }))
    .unwrap();
    let data = HashMap::from([("y".to_string(), vec![0.4, -0.2, 0.9])]);
    let compiled = compile(&definition, &data, &HashMap::new()).unwrap();
    GraphModel {
        definition,
        structure: Arc::new(compiled.graph.structure_only()),
        likelihood_names: compiled.likelihood_names,
        display_params: compiled.display_params,
    }
}

fn observed() -> DataInputs {
    DataInputs {
        vectors: HashMap::from([("y".to_string(), Arc::from(vec![0.4, -0.2, 0.9]))]),
        ..DataInputs::default()
    }
}

fn quiet(config: SamplerConfig) -> SamplerConfig {
    SamplerConfig {
        show_progress: false,
        ..config
    }
}

fn assert_refused<T: std::fmt::Debug>(result: Result<T, impl std::fmt::Display>) {
    let error = result.unwrap_err().to_string();
    assert!(error.contains("safety limit"), "{error}");
}

/// Fit independent graphs as one batch, dataset `i` seeded `seed + (i << 32)`.
fn batch_of_graphs(
    graphs: Vec<Graph>,
    config: BatchSampleConfig,
) -> Result<Vec<Result<SampleResult, String>>, String> {
    let cells = graphs
        .iter()
        .enumerate()
        .map(|(index, graph)| BatchCell {
            id: index.to_string(),
            graph: Arc::new(graph.structure_only()),
            binding: DataBinding::from_graph(graph).map_err(|error| error.to_string()),
            initial: None,
        })
        .collect();
    let options = BoundBatchOptions {
        seed_policy: BatchSeedPolicy::PositionV0,
        ..Default::default()
    };
    sample_batch_cells(cells, config, options)
}

fn scalar_graph() -> Graph {
    let mut graph = Graph::new();
    Normal::prior(&mut graph, "x", 0.0, 1.0);
    graph
}

#[test]
fn oversized_fits_are_refused_before_sampling() {
    for config in [
        SamplerConfig {
            num_draws: HUGE,
            ..Default::default()
        },
        SamplerConfig {
            num_warmup: HUGE,
            ..Default::default()
        },
        SamplerConfig {
            num_chains: HUGE,
            ..Default::default()
        },
    ] {
        assert_refused(sample(scalar_graph(), quiet(config)));
    }

    // Default draws of a model with 300,000 parameters: 1.2 billion values.
    let mut wide = Graph::new();
    let start = wide.add_vector_params("b", 300_000);
    wide.vector_normal_logp(start, 300_000, 0.0, 1.0);
    assert_refused(sample(wide.clone(), quiet(SamplerConfig::default())));
    let batch = BatchSampleConfig {
        num_chains: 4,
        num_draws: 1000,
        show_progress: false,
        ..Default::default()
    };
    assert_refused(batch_of_graphs(vec![wide], batch.clone()));
    assert_refused(batch_of_graphs(
        vec![scalar_graph()],
        BatchSampleConfig {
            num_draws: HUGE,
            ..batch
        },
    ));

    let model = intercept_model();
    let binding = model.bind(observed(), "fit").unwrap();
    let config = quiet(SamplerConfig {
        num_draws: HUGE,
        ..Default::default()
    });
    assert_refused(model.sample(binding, config, None));
}

/// A standard normal that counts its evaluations.
struct CountsCalls(AtomicUsize);
impl LogDensity for CountsCalls {
    fn dimension(&self) -> usize {
        1
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        self.0.fetch_add(1, Ordering::Relaxed);
        g[0] = -q[0];
        Ok(-0.5 * q[0] * q[0])
    }
}

#[test]
fn too_many_threads_are_refused_before_any_start() {
    let config = |num_threads| {
        quiet(SamplerConfig {
            num_chains: 1,
            num_draws: 5,
            num_warmup: 5,
            num_threads,
            ..Default::default()
        })
    };
    // A fit validates its settings before it starts anything, a progress bar's
    // thread and Pathfinder included.
    assert_refused(config(MAX_THREADS + 1).validate());
    let too_many = PathfinderConfig {
        num_threads: MAX_THREADS + 1,
        ..Default::default()
    };
    assert_refused(too_many.validate());
    let target = CountsCalls(AtomicUsize::new(0));
    let paths = PathfinderConfig::default();
    assert_refused(
        sample_target_with_pathfinder_init(&target, config(MAX_THREADS + 1), &paths).map(|_| ()),
    );
    assert_eq!(target.0.load(Ordering::Relaxed), 0);
    assert!(sample_target_with_pathfinder_init(&target, config(2), &paths).is_ok());
    assert!(target.0.load(Ordering::Relaxed) > 0);
    assert_refused(sample(scalar_graph(), config(MAX_THREADS + 1)));
    assert!(sample(scalar_graph(), config(2)).is_ok());
    let cells = [("a".to_string(), 1)];
    let run = |threads| execute_batch(&cells, 1, threads, 1, |cell, _| Ok::<_, String>(*cell));
    assert_refused(run(MAX_THREADS + 1));
    assert_eq!(run(2).unwrap(), [Ok(1)]);
}

#[test]
fn oversized_prior_predictive_requests_are_refused() {
    let model = intercept_model();
    let binding = model.bind(observed(), "prior").unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    assert_refused(model.prior_predictive(&binding, HUGE, &mut rng));
    // A request of ordinary size still runs.
    assert!(model.prior_predictive(&binding, 10, &mut rng).is_ok());
}

/// Each likelihood gets a response of the requested size before anything is
/// simulated. With few draws those can be large, so the check that comes first
/// has to count them all.
#[test]
fn the_likelihoods_of_a_prediction_count_together() {
    let likelihood = |name: &str, key: &str| {
        serde_json::json!({
            "family": "Normal", "name": name, "mu_expr": {"Param": "mu"},
            "sigma": {"Const": 1.0}, "observed_key": key
        })
    };
    let definition: ModelSpec = serde_json::from_value(serde_json::json!({
        "dimensions": {"a": "obs", "b": "obs"}, "potentials": [], "deterministics": [],
        "priors": [{"Normal": {"name": "mu", "mu": {"Const": 0.0}, "sigma": {"Const": 1.0}}}],
        "likelihoods": [likelihood("a", "y"), likelihood("b", "z")]
    }))
    .unwrap();
    let column = |key: &str| (key.to_string(), vec![0.4, -0.2, 0.9]);
    let data = HashMap::from([column("y"), column("z")]);
    let compiled = compile(&definition, &data, &HashMap::new()).unwrap();
    let model = GraphModel {
        definition,
        structure: Arc::new(compiled.graph.structure_only()),
        likelihood_names: compiled.likelihood_names,
        display_params: compiled.display_params,
    };
    let inputs = DataInputs {
        vectors: data
            .iter()
            .map(|(k, v)| (k.clone(), Arc::from(v.clone())))
            .collect(),
        ..DataInputs::default()
    };
    let config = quiet(SamplerConfig {
        num_chains: 2,
        num_draws: 1000,
        num_warmup: 10,
        ..Default::default()
    });
    let fit = model
        .sample(model.bind(inputs, "fit").unwrap(), config, None)
        .unwrap();
    // 1,500 draws of 400,000 values for one likelihood are under the limit of
    // 10^9 values, and for two they are over it.
    let graph = |n_samples, size| {
        let sizes = HashMap::from([("obs".to_string(), size)]);
        fit.prediction_graph_for_samples(n_samples, None, Some(sizes))
            .map(|_| ())
    };
    assert_refused(graph(Some(1500), 400_000));
    graph(Some(1500), 300_000).unwrap();
    // Without a number of draws the graph can be for deterministics, which
    // simulate no response.
    graph(None, 400_000).unwrap();
}

#[test]
fn oversized_predictions_are_refused() {
    let model = intercept_model();
    let binding = model.bind(observed(), "fit").unwrap();
    let config = quiet(SamplerConfig {
        num_chains: 2,
        num_draws: 20,
        num_warmup: 50,
        ..Default::default()
    });
    let fit = model.sample(binding, config, None).unwrap();
    for size in [HUGE, usize::MAX] {
        let sizes = HashMap::from([("obs".to_string(), size)]);
        assert_refused(fit.predict(DataInputs::default(), sizes, 1, false));
    }
    let sizes = HashMap::from([("obs".to_string(), 5usize)]);
    let prediction = fit.predict(DataInputs::default(), sizes, 1, false).unwrap();
    assert_eq!(prediction["obs"][1][19].len(), 5);
}

/// `beta @ "x"` turns a scalar normal prior into one parameter per column, so
/// the model's size is only known once the matrix is.
#[test]
fn priors_widened_by_a_matrix_count_toward_the_parameter_limit() {
    let compile_beside = |n: usize| {
        let definition: ModelSpec = serde_json::from_value(serde_json::json!({
            "dimensions": {}, "potentials": [], "likelihoods": [],
            "priors": [
                {"VectorNormal": {"name": "a", "mu": 0.0, "sigma": 1.0, "n": n}},
                {"Normal": {"name": "b", "mu": {"Const": 0.0}, "sigma": {"Const": 1.0}}}
            ],
            "deterministics": [["m", {"MatVec": {"param_name": "b", "data_key": "x"}}]]
        }))
        .unwrap();
        let three_columns = HashMap::from([("x".to_string(), (vec![1.0; 3], 1, 3))]);
        compile(&definition, &HashMap::new(), &three_columns)
    };
    assert_eq!(compile_beside(4).unwrap().graph.param_count, 7);
    // At the limit of 25 million with `b` as one parameter, and over it as three.
    assert_refused(compile_beside(24_999_999).map(|_| ()));
}
