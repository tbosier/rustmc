//! The column names of a matrix are kept with the fit, compared with those of
//! a prediction matrix, and saved in version 5 of the `rustmc.graph-fit`
//! artifact. A fit without names is saved as before, so older releases can
//! load it, and an older artifact has no names.
use rustmc_core::data::{BindError, DataBinding, DataInputs, MatrixBinding};
use rustmc_core::model::{GraphModel, ModelFit};
use rustmc_core::sampler::{SamplerConfig, SamplerType};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;

const MODEL: &str = include_str!("fixtures/graph_model_v1.json");
/// Trained on a pandas frame with the columns `price` and `temp` by the 0.16.0
/// wheel on PyPI, which did not keep them.
const FROM_0_16_0: &str = include_str!("fixtures/graph_fit_v4_frame.json");

type Names<'a> = Option<&'a [&'a str]>;

fn names(columns: &[&str]) -> Arc<[String]> {
    columns.iter().map(|name| name.to_string()).collect()
}

/// `rows` rows of `X`, which has two columns, named or not.
fn design(rows: usize, columns: Names) -> DataInputs {
    let mut inputs = DataInputs::default();
    inputs.matrices.insert(
        "X".into(),
        MatrixBinding {
            data: (0..rows).flat_map(|i| [1., i as f64 / 3.]).collect(),
            n_rows: rows,
            n_cols: 2,
            columns: columns.map(names),
        },
    );
    inputs
}

fn training(columns: Names) -> DataInputs {
    let mut inputs = design(6, columns);
    let y = (0..6).map(|i| i as f64 / 2.).collect();
    inputs.vectors.insert("y".into(), y);
    inputs
}

fn fit(sampler: SamplerType, columns: Names) -> ModelFit {
    let model = GraphModel::from_json(MODEL).unwrap();
    let config = SamplerConfig {
        sampler,
        num_chains: 2,
        num_draws: 5,
        num_warmup: 20,
        show_progress: false,
        seed: 9,
        ..Default::default()
    };
    let binding = model.bind(training(columns), "fit").unwrap();
    model.sample(binding, config, None).unwrap()
}

fn predict(fit: &ModelFit, columns: Names) -> Result<(), String> {
    fit.predict(design(3, columns), HashMap::new(), 1, true)
        .map(|_| ())
        .map_err(|error| error.to_string())
}

fn load(artifact: &Value) -> Result<ModelFit, String> {
    ModelFit::from_json(&artifact.to_string()).map_err(|error| error.to_string())
}

const TRAINED: Names = Some(&["price", "temp"]);
const REVERSED: Names = Some(&["temp", "price"]);

#[test]
fn a_prediction_matrix_must_have_the_training_columns_in_order() {
    let named = fit(SamplerType::Nuts, TRAINED);
    let restored = ModelFit::from_json(&named.to_json().unwrap()).unwrap();
    for fit in [&named, &restored] {
        predict(fit, TRAINED).unwrap();
        predict(fit, None).unwrap();
        let error = predict(fit, REVERSED).unwrap_err();
        assert!(
            error.contains(
                r#"matrix 'X': future features ["temp", "price"] must match training order ["price", "temp"]"#
            ),
            "{error}"
        );
        let error = predict(fit, Some(&["temp", "temp"])).unwrap_err();
        assert!(error.contains("must match training order"), "{error}");
    }
    let unnamed = fit(SamplerType::Nuts, None);
    for given in [TRAINED, REVERSED, Some(&["temp", "temp"]), Some(&["temp"])] {
        predict(&unnamed, given).unwrap();
    }
}

#[test]
fn a_binding_refuses_names_that_cannot_be_compared() {
    let model = GraphModel::from_json(MODEL).unwrap();
    let graph = model
        .structure
        .with_binding(&model.bind(training(None), "a").unwrap());
    for (columns, message) in [
        (
            &["price"][..],
            "matrix 'X' has 2 columns but 1 column names",
        ),
        (
            &["price", "price"],
            r#"must be unique to be checked; got ["price", "price"]"#,
        ),
    ] {
        let error = model.bind(training(Some(columns)), "a").unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
        // A graph has no names, so its binding is given them separately.
        let mut binding = DataBinding::from_graph(&graph).unwrap();
        let named = HashMap::from([("X".to_string(), names(columns))]);
        let error: BindError = binding.set_matrix_columns(&named).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
        // A binding that kept them could be fitted and saved, but not loaded.
        assert!(binding.matrix_columns().is_empty());
    }
    let mut binding = DataBinding::from_graph(&graph).unwrap();
    assert!(binding.matrix_columns().is_empty());
    let named = HashMap::from([
        ("X".to_string(), names(&["price", "temp"])),
        ("unread".to_string(), names(&["a", "a"])),
    ]);
    binding.set_matrix_columns(&named).unwrap();
    let kept = binding.matrix_columns();
    assert_eq!(kept.len(), 1);
    assert_eq!(kept["X"], named["X"]);
    // The names given last are the only ones.
    binding.set_matrix_columns(&HashMap::new()).unwrap();
    assert!(binding.matrix_columns().is_empty());
}

#[test]
fn only_a_fit_with_names_is_saved_as_version_five() {
    for sampler in [SamplerType::Nuts, SamplerType::Hmc] {
        let text = fit(sampler, TRAINED).to_json().unwrap();
        let mut artifact: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(artifact["version"], 5);
        assert_eq!(
            artifact["training"]["columns"],
            json!({"X": ["price", "temp"]})
        );
        let restored = ModelFit::from_json(&text).unwrap();
        assert_eq!(restored.to_json().unwrap(), text);

        // Apart from the names, the same file as version 4.
        let plain = fit(sampler, None).to_json().unwrap();
        artifact["version"] = 4.into();
        let training = artifact["training"].as_object_mut().unwrap();
        training.remove("columns").unwrap();
        assert_eq!(serde_json::from_str::<Value>(&plain).unwrap(), artifact);
        assert!(!plain.contains("columns"));
    }
}

#[test]
fn a_fit_saved_by_an_earlier_release_has_no_names() {
    let fit = ModelFit::from_json(FROM_0_16_0).unwrap();
    assert!(fit.binding().matrix_columns().is_empty());
    predict(&fit, TRAINED).unwrap();
    predict(&fit, REVERSED).unwrap();
    assert_eq!(fit.to_json().unwrap(), FROM_0_16_0);
}

#[test]
fn malformed_names_are_refused() {
    let saved = fit(SamplerType::Nuts, TRAINED).to_json().unwrap();
    let saved: Value = serde_json::from_str(&saved).unwrap();
    let with = |version: u32, columns: Value| {
        let mut artifact = saved.clone();
        artifact["version"] = version.into();
        artifact["training"]["columns"] = columns;
        if version == 1 {
            let posterior = artifact["posterior"].as_object_mut().unwrap();
            posterior.remove("unconstrained_samples");
        }
        load(&artifact)
    };
    let right = json!({"X": ["price", "temp"]});
    with(5, right.clone()).unwrap();
    let mut cases: Vec<(u32, Value, &str)> = (1..=4)
        .map(|version| {
            (
                version,
                right.clone(),
                "column names need artifact version 5",
            )
        })
        .collect();
    cases.extend([
        (6, right, "unsupported format/version"),
        (
            5,
            json!({}),
            "stores the column names of at least one matrix",
        ),
        (5, json!({"X": ["price"]}), "2 columns but 1 column names"),
        (5, json!({"X": ["price", "price"]}), "must be unique"),
        (
            5,
            json!({"y": ["price", "temp"]}),
            "'y', which is not a training matrix",
        ),
        (
            5,
            json!({"X": ["price", "temp"], "Z": ["a"]}),
            "'Z', which is not a training matrix",
        ),
    ]);
    for (version, columns, message) in cases {
        let case = format!("version {version} with {columns}");
        let error = with(version, columns).expect_err(&case);
        assert!(error.contains(message), "{case}: {error}");
    }
    let mut removed = saved.clone();
    removed["training"]
        .as_object_mut()
        .unwrap()
        .remove("columns");
    let error = load(&removed).unwrap_err();
    assert!(error.contains("of at least one matrix"), "{error}");
}

/// Versions 2 and 3 have no place for names, and leaving them out would drop
/// the check without a word.
#[test]
fn names_are_not_dropped_to_save_draws_without_telemetry() {
    let named = fit(SamplerType::Nuts, TRAINED);
    for remove in [
        (|t| t.energy = f64::NAN) as fn(&mut rustmc_core::hmc::TransitionStats),
        |t| t.termination = None,
    ] {
        let mut raw = (**named.raw_samples()).clone();
        raw.transitions.iter_mut().flatten().for_each(remove);
        let build = |binding: DataBinding| {
            ModelFit::new(named.model().clone(), binding, raw.clone()).unwrap()
        };
        let error = build(named.binding().clone()).to_json().unwrap_err();
        assert!(error.to_string().contains("matrix column names"), "{error}");
        let mut unnamed = named.binding().clone();
        unnamed.set_matrix_columns(&HashMap::new()).unwrap();
        build(unnamed).to_json().unwrap();
    }
}
