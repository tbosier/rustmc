use rustmc_core::data::{DataInputs, MatrixBinding};
use rustmc_core::model::{compile, template_data_for_spec, GraphModel, ModelSpec};
use rustmc_core::sampler::SamplerConfig;
use std::collections::HashMap;
use std::sync::Arc;
const ARTIFACT: &str = include_str!("fixtures/graph_model_v1.json");
fn inputs(rows: usize, observed: bool) -> DataInputs {
    let mut data = DataInputs::default();
    data.matrices.insert(
        "X".into(),
        MatrixBinding {
            data: Arc::from(
                (0..rows)
                    .flat_map(|i| [1., i as f64 / 3.])
                    .collect::<Vec<_>>(),
            ),
            n_rows: rows,
            n_cols: 2,
            columns: None,
        },
    );
    if observed {
        data.vectors.insert(
            "y".into(),
            Arc::from((0..rows).map(|i| i as f64 / 2.).collect::<Vec<_>>()),
        );
    }
    data
}
#[test]
fn old_python_artifact_roundtrips_and_gradients_match_finite_differences() {
    let model = GraphModel::from_json(ARTIFACT).unwrap();
    let decoded = GraphModel::from_json(&model.to_json().unwrap()).unwrap();
    assert!(decoded.definition.bound_data_1d.is_empty());
    assert!(decoded.definition.bound_data_2d.is_empty());
    for rows in [2, 7] {
        let binding = model.bind(inputs(rows, true), "fit").unwrap();
        let q = vec![0.2, -0.3, 0.4, -0.2];
        let (lp, grad) = model.log_density(&binding, &q).unwrap();
        assert_eq!(
            (lp, grad.clone()),
            decoded.log_density(&binding, &q).unwrap()
        );
        for i in 0..q.len() {
            let mut plus = q.clone();
            plus[i] += 1e-6;
            let mut minus = q.clone();
            minus[i] -= 1e-6;
            let difference = (model.log_density(&binding, &plus).unwrap().0
                - model.log_density(&binding, &minus).unwrap().0)
                / 2e-6;
            assert!((grad[i] - difference).abs() < 1e-5);
        }
    }
}
#[test]
fn native_fit_predicts_new_rows_and_validates_bindings() {
    let model = GraphModel::from_json(ARTIFACT).unwrap();
    let data = model.bind(inputs(7, true), "fit").unwrap();
    let fit = model
        .sample(
            data,
            SamplerConfig {
                num_chains: 2,
                num_draws: 40,
                num_warmup: 100,
                show_progress: false,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let draws = fit
        .predict(inputs(3, false), HashMap::new(), 43, false)
        .unwrap();
    assert_eq!(draws["obs"].len(), 2);
    assert_eq!(draws["obs"][0].len(), 40);
    assert_eq!(draws["obs"][0][0].len(), 3);
    assert_eq!(
        draws,
        fit.predict(inputs(3, false), HashMap::new(), 43, false)
            .unwrap()
    );
    assert!(model.bind(inputs(3, false), "bad").is_err());
    assert!(fit
        .predict(DataInputs::default(), HashMap::new(), 43, false)
        .is_err());
}
#[test]
fn corrupt_artifact_and_wrong_parameter_axes_are_rejected() {
    let model = GraphModel::from_json(ARTIFACT).unwrap();
    let binding = model.bind(inputs(3, true), "x").unwrap();
    assert!(model.log_density(&binding, &[0.]).is_err());
    let mut artifact: serde_json::Value = serde_json::from_str(ARTIFACT).unwrap();
    artifact["version"] = 2.into();
    assert!(GraphModel::from_json(&artifact.to_string()).is_err());
    artifact["version"] = 1.into();
    artifact["schema"]["matrices"][0]["kind"]["Matrix"]["n_cols"] = 3.into();
    assert!(GraphModel::from_json(&artifact.to_string()).is_err());
}

#[test]
fn bounded_tail_fit_keeps_raw_positions_for_native_prediction() {
    use rustmc_core::model::{compile, ModelSpec};
    let definition: ModelSpec = serde_json::from_value(serde_json::json!({
        "dimensions": {}, "potentials": [], "deterministics": [],
        "priors": [{"Beta": {"name": "p", "alpha": 0.01, "beta": 0.01}}],
        "likelihoods": [{"family": "Normal", "name": "obs", "mu_expr": {"Param": "p"},
                         "sigma": {"Const": 1.0}, "observed_key": "y"}]
    }))
    .unwrap();
    let data = HashMap::from([("y".to_string(), vec![1.0])]);
    let compiled = compile(&definition, &data, &HashMap::new()).unwrap();
    let model = GraphModel {
        definition,
        structure: Arc::new(compiled.graph.structure_only()),
        likelihood_names: compiled.likelihood_names,
        display_params: compiled.display_params,
    };
    let binding = model
        .bind(
            DataInputs {
                vectors: HashMap::from([("y".to_string(), Arc::from(vec![1.0]))]),
                ..DataInputs::default()
            },
            "tail",
        )
        .unwrap();
    let fit = model
        .sample(
            binding.clone(),
            SamplerConfig {
                num_chains: 1,
                num_draws: 3,
                num_warmup: 1,
                step_size: 1e-9,
                max_tree_depth: 2,
                show_progress: false,
                ..Default::default()
            },
            Some(vec![vec![40.0]]),
        )
        .unwrap();
    assert!(fit.samples.samples[0].iter().all(|draw| draw[0] == 1.0));
    let raw = fit.samples.unconstrained_samples.as_ref().unwrap();
    for draw in &raw[0] {
        assert!(draw[0] > 39.0);
        assert!(model.log_density(&binding, draw).unwrap().0.is_finite());
    }
    let predictions = fit
        .predict(
            DataInputs::default(),
            HashMap::from([("obs".into(), 2)]),
            42,
            true,
        )
        .unwrap();
    assert_eq!(predictions["obs"], vec![vec![vec![1.0; 2]; 3]]);
}

/// A joint model can use one likelihood's response as another's predictor. The
/// data made up to compile it without any must suit both, in either order.
#[test]
fn a_response_that_is_also_a_predictor_compiles_in_either_order() {
    let normal = |name: &str, mu: serde_json::Value, key: &str| {
        serde_json::json!({
            "family": "Normal", "name": name, "mu_expr": mu,
            "sigma": {"Const": 1.0}, "observed_key": key
        })
    };
    let response = |family: &str| {
        let mut likelihood = normal("amount", serde_json::json!({"Param": "a"}), "y");
        likelihood["family"] = family.into();
        likelihood
    };
    let read_y = normal("cost", serde_json::json!({"Data": "y"}), "z");
    let index_y = normal(
        "level",
        serde_json::json!({"Gather": {"param_name": "v", "data_key": "y"}}),
        "z",
    );
    for (first, second) in [
        (response("LogNormal"), read_y),
        // One level, so 0 is the only index there is.
        (response("PoissonLog"), index_y),
    ] {
        for likelihoods in [[&first, &second], [&second, &first]] {
            let definition: ModelSpec = serde_json::from_value(serde_json::json!({
                "dimensions": {}, "potentials": [], "deterministics": [],
                "priors": [
                    {"Normal": {"name": "a", "mu": {"Const": 0.0}, "sigma": {"Const": 1.0}}},
                    {"VectorNormal": {"name": "v", "n": 1, "mu": 0.0, "sigma": 1.0}}
                ],
                "likelihoods": likelihoods
            }))
            .unwrap();
            let (vectors, matrices) = template_data_for_spec(&definition).unwrap();
            compile(&definition, &vectors, &matrices).unwrap();
        }
    }
}
