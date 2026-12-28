//! Expressions that nest deeply, as `mu = mu + b * "x"` in a loop builds them:
//! a model at the depth limit saves and loads, untrusted text cannot exhaust the stack,
//! and the depth limit is an error on the 2 MiB stack a spawned thread gets.
use rustmc_core::graph::ElementwiseOp;
use rustmc_core::model::{
    compile, template_data_for_spec, validate_model_references, GraphModel, HyperParam,
    LikelihoodFamily, LikelihoodSpec, ModelFit, ModelSpec, MuExpr, PriorSpec, SigmaSpec,
    MAX_EXPRESSION_DEPTH,
};
use rustmc_core::sampler::SamplerConfig;
use std::collections::HashMap;
use std::sync::Arc;

const FIT: &str = include_str!("fixtures/graph_fit_v2_regression.json");

fn leaf() -> MuExpr {
    MuExpr::ParamTimesData {
        param_name: "b".into(),
        data_key: "x".into(),
    }
}

/// `leaf()` under `depth` operations of one shape.
fn nested(shape: &str, depth: usize) -> MuExpr {
    (0..depth).fold(leaf(), |expr, _| match shape {
        "left sum" => MuExpr::Add(Box::new(expr), Box::new(leaf())),
        "right sum" => MuExpr::Add(Box::new(leaf()), Box::new(expr)),
        "negation" => MuExpr::Unary(ElementwiseOp::Neg, Box::new(expr)),
        "total" => MuExpr::Sum(Box::new(expr)),
        "product" => MuExpr::Binary(
            ElementwiseOp::Mul,
            Box::new(expr),
            Box::new(MuExpr::Const(1.0)),
        ),
        _ => unreachable!(),
    })
}

const SHAPES: [&str; 5] = ["left sum", "right sum", "negation", "total", "product"];

/// A regression with `mean` as its predictor, or as a potential.
fn definition(mean: MuExpr, potential: bool) -> ModelSpec {
    let (mu_expr, potentials) = if potential {
        let scalar = MuExpr::Unary(ElementwiseOp::Tanh, Box::new(MuExpr::Sum(Box::new(mean))));
        (leaf(), vec![("p".to_string(), scalar)])
    } else {
        (mean, Vec::new())
    };
    ModelSpec {
        dimensions: HashMap::new(),
        potentials,
        deterministics: Vec::new(),
        priors: vec![PriorSpec::Normal {
            name: "b".into(),
            mu: HyperParam::Const(0.0),
            sigma: HyperParam::Const(1.0),
        }],
        likelihoods: vec![LikelihoodSpec {
            family: LikelihoodFamily::Normal,
            name: "obs".into(),
            mu_expr,
            sigma: Some(SigmaSpec::Const(1.0)),
            observed_key: "y".into(),
        }],
        bound_data_1d: HashMap::new(),
        bound_data_2d: HashMap::new(),
    }
}

fn model(definition: &ModelSpec) -> GraphModel {
    let (vectors, matrices) = template_data_for_spec(definition).unwrap();
    compile(definition, &vectors, &matrices)
        .unwrap()
        .into_model(definition)
}

/// Run `work` on the stack `std::thread` and Rayon give a thread by default,
/// which is also about what a Python thread has on Windows.
fn on_small_stack(work: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(work)
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn everything_a_model_does_fits_a_small_stack_at_the_depth_limit() {
    for shape in SHAPES {
        on_small_stack(move || {
            let expr = nested(shape, MAX_EXPRESSION_DEPTH);
            assert_eq!(expr.depth(), MAX_EXPRESSION_DEPTH);
            expr.validate_depth().unwrap();
            let _ = expr.is_scalar();
            let copy = expr.clone();
            assert_eq!(copy.depth(), MAX_EXPRESSION_DEPTH);
            assert_eq!(copy.nodes().count(), expr.nodes().count());
            drop(copy);
            let definition = definition(expr, false);
            validate_model_references(&definition.priors, &definition.likelihoods).unwrap();
            let model = model(&definition);
            let text = model.to_json().unwrap();
            let restored = GraphModel::from_json(&text).unwrap();
            assert_eq!(restored.to_json().unwrap(), text);
        });
    }
}

#[test]
fn a_fit_with_the_deepest_expression_round_trips_exactly() {
    on_small_stack(|| {
        // Two of the operations are the ones that make the potential scalar.
        let definition = definition(nested("negation", MAX_EXPRESSION_DEPTH - 2), true);
        assert_eq!(definition.potentials[0].1.depth(), MAX_EXPRESSION_DEPTH);
        let model = model(&definition);
        let mut inputs = rustmc_core::data::DataInputs::default();
        for key in ["x", "y"] {
            inputs
                .vectors
                .insert(key.into(), Arc::from(vec![0.5, -0.25]));
        }
        let binding = model.bind(inputs, "fit").unwrap();
        let config = SamplerConfig {
            num_chains: 1,
            num_draws: 3,
            num_warmup: 3,
            num_threads: 1,
            max_tree_depth: 2,
            show_progress: false,
            ..SamplerConfig::default()
        };
        let fit = model.sample(binding, config, None).unwrap();
        let text = fit.to_json().unwrap();
        let restored = ModelFit::from_json(&text).unwrap();
        assert_eq!(restored.to_json().unwrap(), text);
        assert_eq!(restored.samples.samples, fit.samples.samples);
    });
}

#[test]
fn one_operation_past_the_limit_is_refused_everywhere() {
    // Built and dropped on a large stack: it is the caller's to hold.
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            let expected = format!(
                "expression is nested {} operations deep; the limit is {MAX_EXPRESSION_DEPTH}",
                MAX_EXPRESSION_DEPTH + 1
            );
            let deep = nested("negation", MAX_EXPRESSION_DEPTH + 1);
            let refused = |error: String| assert!(error.contains(&expected), "{error}");
            refused(deep.validate_depth().unwrap_err().to_string());
            for potential in [false, true] {
                let mean = if potential {
                    nested("negation", MAX_EXPRESSION_DEPTH - 1)
                } else {
                    deep.clone()
                };
                let definition = definition(mean, potential);
                let data =
                    HashMap::from([("x".to_string(), vec![1.0]), ("y".to_string(), vec![1.0])]);
                refused(
                    compile(&definition, &data, &HashMap::new())
                        .unwrap_err()
                        .to_string(),
                );
                // A model whose definition was changed after it was compiled.
                let mut changed = model(&self::definition(leaf(), false));
                changed.definition = definition;
                refused(changed.to_json().unwrap_err().to_string());
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

/// The regression fixture's model and fit artifacts with `expression` text as
/// the predictor.
fn artifacts_with(expression: &str) -> (String, String) {
    let mut fit: serde_json::Value = serde_json::from_str(FIT).unwrap();
    fit["model"]["definition"]["likelihoods"][0]["mu_expr"] = "@".into();
    let text = |value: &serde_json::Value| value.to_string().replace("\"@\"", expression);
    (text(&fit["model"]), text(&fit))
}

#[test]
fn hostile_nesting_in_an_artifact_is_an_error() {
    on_small_stack(|| {
        let refused = |text: &str, expected: &str| {
            for error in [
                GraphModel::from_json(text).unwrap_err().to_string(),
                ModelFit::from_json(text).unwrap_err().to_string(),
            ] {
                assert!(error.contains(expected), "{error}");
            }
        };
        for count in [200_000, 5_000_000] {
            refused(&"[".repeat(count), "nested");
            refused(&"{\"model\":".repeat(count), "nested");
        }
        // Brackets inside strings are not nesting, and do not hide any.
        refused(
            &format!("{{\"{}\\\"\": 1}}", "[".repeat(100_000)),
            "unknown field",
        );
        refused(&format!("\"\\\"\"{}", "[".repeat(100_000)), "nested");
        // One level of JSON per operation, so inside the text limit until the
        // expression itself is counted.
        let over = MAX_EXPRESSION_DEPTH + 1;
        for (open, close) in [("{\"Sum\":", "}"), ("{\"Unary\":[\"Neg\",", "]}")] {
            let leaf = "{\"Const\":1.0}";
            let expression = format!("{}{leaf}{}", open.repeat(over), close.repeat(over));
            let (model, fit) = artifacts_with(&expression);
            let error = GraphModel::from_json(&model).unwrap_err().to_string();
            assert!(error.contains("nested"), "{error}");
            let error = ModelFit::from_json(&fit).unwrap_err().to_string();
            assert!(error.contains("nested"), "{error}");
        }
    });
}

/// Refusing deep text costs about what reading it does. serde_json's reader for
/// text in memory finds the line and column of an error by scanning the text
/// from its start, once for every list the error passes on its way out.
#[test]
fn malformed_nesting_is_refused_without_rescanning_the_text() {
    let mut fit: serde_json::Value = serde_json::from_str(FIT).unwrap();
    fit["posterior"]["transitions"][0][0]["energy_error"] = "@".into();
    let text = fit.to_string();
    let (before, after) = text.split_once("\"@\"").unwrap();
    // A long line in front of the field, all of it legal JSON.
    let before = format!("{before}{}", " ".repeat(10_000_000));
    let levels = 2 * MAX_EXPRESSION_DEPTH;
    let (open, close) = ("[".repeat(levels), "]".repeat(levels));
    let seconds = |text: String, expected: &str| {
        let refuse = || {
            let start = std::time::Instant::now();
            let error = ModelFit::from_json(&text).unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
            start.elapsed().as_secs_f64()
        };
        (0..3).map(|_| refuse()).fold(f64::INFINITY, f64::min)
    };
    let well_formed = seconds(format!("{before}{open}1{close}{after}"), "EnergyError");
    for (malformed, expected) in [
        (format!("{before}{open}"), "EOF"),
        (format!("{before}{open}@{close}{after}"), "expected value"),
    ] {
        let time = seconds(malformed, expected);
        assert!(
            time < 10.0 * well_formed,
            "{expected}: {time} s to refuse, {well_formed} s when well formed"
        );
    }
}

/// The energy error is read through a buffer, which nests as the text does.
#[test]
fn nesting_inside_a_buffered_field_does_not_exhaust_the_stack() {
    on_small_stack(|| {
        let mut fit: serde_json::Value = serde_json::from_str(FIT).unwrap();
        fit["posterior"]["transitions"][0][0]["energy_error"] = "@".into();
        let text = fit.to_string();
        for depth in [100, 1_000, 2 * MAX_EXPRESSION_DEPTH] {
            for (open, close) in [("[", "]"), ("{\"a\":", "}")] {
                let value = format!("{}1{}", open.repeat(depth), close.repeat(depth));
                let error = ModelFit::from_json(&text.replace("\"@\"", &value))
                    .unwrap_err()
                    .to_string();
                assert!(error.contains("EnergyError"), "{error}");
            }
        }
    });
}

#[test]
fn a_model_that_would_not_load_is_not_saved() {
    let mut nonfinite = model(&definition(leaf(), false));
    nonfinite.definition.priors[0] = PriorSpec::Normal {
        name: "b".into(),
        mu: HyperParam::Const(f64::NAN),
        sigma: HyperParam::Const(1.0),
    };
    let error = nonfinite.to_json().unwrap_err().to_string();
    assert!(error.contains("cannot be saved"), "{error}");

    // A matrix wider than the loader accepts.
    let width = 1_000_001;
    let mut definition = definition(
        MuExpr::MatVec {
            param_name: "b".into(),
            data_key: "X".into(),
        },
        false,
    );
    definition.priors[0] = PriorSpec::VectorNormal {
        name: "b".into(),
        n: width,
        mu: 0.0,
        sigma: 1.0,
    };
    let error = model(&definition).to_json().unwrap_err().to_string();
    assert!(
        error.contains("cannot be saved") && error.contains("between 1 and 1000000"),
        "{error}"
    );
}
