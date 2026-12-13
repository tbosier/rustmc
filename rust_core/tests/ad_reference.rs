//! `rustmc_core::ad` against the graph evaluator (`autodiff::Evaluator`), an
//! independent, hand-written reverse mode, on the same models.
//!
//! Two regressions, each built once as a `Graph` the way the existing tests
//! and benchmarks build them, and once as a generic Rust log density:
//!
//! - logistic: `alpha ~ Normal(0, 2.5)`, `beta ~ Normal(0, 1)` (8
//!   coefficients), `y ~ Bernoulli(sigmoid(alpha + X beta))`, 300 rows;
//! - Gaussian with an inferred scale: the same priors plus
//!   `log_sigma ~ Normal(0, 1)` and `y ~ Normal(alpha + X beta, exp(log_sigma))`.
//!
//! The ad side of each is written two ways, one node per operation and with
//! the likelihood fused into a single `from_parts` node, and the value and
//! gradient of each are compared with the evaluator's at several positions,
//! including ones far from the posterior.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use rustmc_core::ad::{self, Real, Tape};
use rustmc_core::autodiff::Evaluator;
use rustmc_core::graph::Graph;

const HALF_LN_TAU: f64 = 0.918_938_533_204_672_8;
const ROWS: usize = 300;
const COLUMNS: usize = 8;

fn normal_lpdf<R: Real>(x: R, scale: f64) -> R {
    let z = x / scale;
    z * z * -0.5 - (scale.ln() + HALF_LN_TAU)
}

struct Data {
    x: Vec<f64>,
    y_binary: Vec<f64>,
    y_real: Vec<f64>,
}

fn data() -> Data {
    let mut rng = ChaCha8Rng::seed_from_u64(20_261_207);
    let x: Vec<f64> = (0..ROWS * COLUMNS)
        .map(|_| StandardNormal.sample(&mut rng))
        .collect();
    let beta: Vec<f64> = (0..COLUMNS).map(|j| 0.8 * (j as f64 * 1.3).sin()).collect();
    let eta: Vec<f64> = x
        .chunks(COLUMNS)
        .map(|row| 0.4 + row.iter().zip(&beta).map(|(a, b)| a * b).sum::<f64>())
        .collect();
    let y_binary = eta
        .iter()
        .map(|&e| (rng.gen::<f64>() < 1.0 / (1.0 + (-e).exp())) as u8 as f64)
        .collect();
    let y_real = eta
        .iter()
        .map(|&e| e + 0.7 * Distribution::<f64>::sample(&StandardNormal, &mut rng))
        .collect();
    Data {
        x,
        y_binary,
        y_real,
    }
}

/// Parameters: `[alpha, beta[0..8]]`, plus `log_sigma` last for the
/// Gaussian.
fn graph(data: &Data, gaussian: bool) -> Graph {
    let mut g = Graph::new();
    let alpha = g.add_param("alpha");
    let zero = g.add_constant(0.0);
    let alpha_scale = g.add_constant(2.5);
    g.normal_logp(alpha, zero, alpha_scale);
    let start = g.add_vector_params("beta", COLUMNS);
    g.vector_normal_logp(start, COLUMNS, 0.0, 1.0);
    let design = g.store_matrix(data.x.clone(), ROWS, COLUMNS);
    let eta = g.mat_vec_mul(design, start, COLUMNS, Some(alpha));
    if gaussian {
        let log_sigma = g.add_param("log_sigma");
        let unit = g.add_constant(1.0);
        g.normal_logp(log_sigma, zero, unit);
        let sigma = g.exp(log_sigma);
        let observed = g.add_obs_data(data.y_real.clone());
        g.obs_logp_normal(eta, sigma, observed);
    } else {
        let observed = g.add_obs_data(data.y_binary.clone());
        g.obs_logp_bernoulli_logit(eta, observed);
    }
    g
}

fn priors<R: Real>(t: &[R]) -> R {
    let mut lp = normal_lpdf(t[0], 2.5);
    for &b in &t[1..=COLUMNS] {
        lp += normal_lpdf(b, 1.0);
    }
    lp
}

fn logistic<R: Real>(t: &[R], d: &Data) -> R {
    let (alpha, beta) = (t[0], &t[1..=COLUMNS]);
    let mut lp = priors(t);
    for (row, &y) in d.x.chunks(COLUMNS).zip(&d.y_binary) {
        let eta = ad::dot(beta, row) + alpha;
        lp += if y == 1.0 {
            eta.log_sigmoid()
        } else {
            -eta.softplus()
        };
    }
    lp
}

fn logistic_fused<R: Real>(t: &[R], d: &Data) -> R {
    let values: Vec<f64> = t.iter().map(|v| v.value()).collect();
    let mut value = 0.0;
    let mut partials = vec![0.0; 1 + COLUMNS];
    for (row, &y) in d.x.chunks(COLUMNS).zip(&d.y_binary) {
        let eta = values[0]
            + row
                .iter()
                .zip(&values[1..])
                .map(|(x, b)| x * b)
                .sum::<f64>();
        // ln p = -softplus(-eta) or -softplus(eta); d/d eta = y - sigmoid(eta).
        let (lp, slope) = if y == 1.0 {
            (eta.log_sigmoid(), (-eta).sigmoid())
        } else {
            (-eta.softplus(), -eta.sigmoid())
        };
        value += lp;
        partials[0] += slope;
        for (g, x) in partials[1..].iter_mut().zip(row) {
            *g += slope * x;
        }
    }
    priors(t) + R::from_parts(value, &t[..=COLUMNS], &partials)
}

fn gaussian<R: Real>(t: &[R], d: &Data) -> R {
    let (alpha, beta, log_sigma) = (t[0], &t[1..=COLUMNS], t[COLUMNS + 1]);
    let sigma = log_sigma.exp();
    let mut lp = priors(t) + normal_lpdf(log_sigma, 1.0);
    for (row, &y) in d.x.chunks(COLUMNS).zip(&d.y_real) {
        let z = (ad::dot(beta, row) + alpha - y) / sigma;
        lp += z * z * -0.5 - log_sigma - HALF_LN_TAU;
    }
    lp
}

fn gaussian_fused<R: Real>(t: &[R], d: &Data) -> R {
    let values: Vec<f64> = t.iter().map(|v| v.value()).collect();
    let log_sigma = values[COLUMNS + 1];
    let sigma = log_sigma.exp();
    let n = d.y_real.len() as f64;
    let (mut sum_sq, mut partials) = (0.0, vec![0.0; COLUMNS + 2]);
    for (row, &y) in d.x.chunks(COLUMNS).zip(&d.y_real) {
        let mu = values[0]
            + row
                .iter()
                .zip(&values[1..=COLUMNS])
                .map(|(x, b)| x * b)
                .sum::<f64>();
        let r = (y - mu) / sigma;
        sum_sq += r * r;
        partials[0] += r / sigma;
        for (g, x) in partials[1..=COLUMNS].iter_mut().zip(row) {
            *g += r / sigma * x;
        }
    }
    partials[COLUMNS + 1] = sum_sq - n;
    let value = -0.5 * sum_sq - n * (log_sigma + HALF_LN_TAU);
    priors(t) + normal_lpdf(t[COLUMNS + 1], 1.0) + R::from_parts(value, t, &partials)
}

fn positions(dimension: usize) -> Vec<Vec<f64>> {
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let mut normal = || -> f64 { StandardNormal.sample(&mut rng) };
    let mut points = vec![vec![0.0; dimension]];
    for scale in [0.3, 1.0, 3.0] {
        for _ in 0..3 {
            points.push((0..dimension).map(|_| scale * normal()).collect());
        }
    }
    points
}

/// Largest error over every position: `|ad - evaluator| / max(1, |evaluator|)`
/// for the value and each gradient element.
fn compare<F>(name: &str, graph: &Graph, dimension: usize, f: F) -> (f64, f64)
where
    F: Fn(&mut Tape, &[f64], &mut [f64]) -> f64,
{
    let mut evaluator = Evaluator::new(graph);
    let mut tape = Tape::new();
    let (mut worst_value, mut worst_grad) = (0.0f64, 0.0f64);
    for point in positions(dimension) {
        evaluator.compute(graph, &point);
        let mut grad = vec![0.0; dimension];
        let value = f(&mut tape, &point, &mut grad);
        // Relative to the larger of 1 and the evaluator's magnitude: a
        // gradient component near 0 is the difference of large terms, and
        // only absolute agreement is meaningful there.
        let error = |a: f64, b: f64| (a - b).abs() / b.abs().max(1.0);
        worst_value = worst_value.max(error(value, evaluator.total_logp));
        for (a, b) in grad.iter().zip(&evaluator.grad) {
            worst_grad = worst_grad.max(error(*a, *b));
        }
        assert!(
            error(value, evaluator.total_logp) < 2e-14,
            "{name} at {point:?}: value {value} against {}",
            evaluator.total_logp
        );
        for (i, (a, b)) in grad.iter().zip(&evaluator.grad).enumerate() {
            assert!(
                error(*a, *b) < 2e-14,
                "{name} at {point:?}: gradient[{i}] {a} against {b}"
            );
        }
    }
    println!("{name}: worst value error {worst_value:e}, worst gradient error {worst_grad:e}");
    (worst_value, worst_grad)
}

#[test]
fn logistic_regression_matches_the_graph_evaluator() {
    let d = data();
    let g = graph(&d, false);
    let dimension = COLUMNS + 1;
    compare(
        "logistic, one node per operation",
        &g,
        dimension,
        |t, x, g| t.gradient(x, g, |v| logistic(v, &d)),
    );
    compare("logistic, fused likelihood", &g, dimension, |t, x, g| {
        t.gradient(x, g, |v| logistic_fused(v, &d))
    });
    for point in positions(dimension) {
        assert_eq!(
            logistic(&point, &d),
            ad::value_and_gradient(|v| logistic(v, &d), &point).0
        );
    }
}

#[test]
fn gaussian_regression_with_inferred_scale_matches_the_graph_evaluator() {
    let d = data();
    let g = graph(&d, true);
    let dimension = COLUMNS + 2;
    compare(
        "Gaussian, one node per operation",
        &g,
        dimension,
        |t, x, g| t.gradient(x, g, |v| gaussian(v, &d)),
    );
    compare("Gaussian, fused likelihood", &g, dimension, |t, x, g| {
        t.gradient(x, g, |v| gaussian_fused(v, &d))
    });
    for point in positions(dimension) {
        assert_eq!(
            gaussian(&point, &d),
            ad::value_and_gradient(|v| gaussian(v, &d), &point).0
        );
    }
}

/// The two ad spellings also pass the finite-difference check on their own.
#[test]
fn both_spellings_pass_the_finite_difference_check() {
    let d = data();
    for point in positions(COLUMNS + 2).into_iter().take(4) {
        ad::check_gradient(|v| logistic(v, &d), &point[..=COLUMNS], 1e-8).unwrap();
        ad::check_gradient(|v| logistic_fused(v, &d), &point[..=COLUMNS], 1e-8).unwrap();
        ad::check_gradient(|v| gaussian(v, &d), &point, 1e-8).unwrap();
        ad::check_gradient(|v| gaussian_fused(v, &d), &point, 1e-8).unwrap();
    }
}
