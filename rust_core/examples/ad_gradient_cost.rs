//! Time one gradient of a logistic regression written with `rustmc_core::ad`
//! against the same model's graph evaluator.
//!
//! The model and data are `gradient_cost.rs`'s Bernoulli-logit case:
//! `beta ~ Normal(0, 1)` and `y ~ Bernoulli(sigmoid(X beta))` with a
//! deterministic design. The ad side is written two ways: one tape node per
//! operation (a `dot` and a `softplus` per row), and with the likelihood
//! fused into one `from_parts` node. Each prints microseconds per gradient,
//! the median of 9 timed batches, and the ad rows also the tape's size. The
//! value of every variant is checked against the evaluator's first.
//!
//! ```text
//! cargo run --release -p rustmc_core --example ad_gradient_cost [rows [columns]]
//! ```

use rustmc_core::ad::{self, Real, Tape};
use rustmc_core::autodiff::Evaluator;
use rustmc_core::graph::Graph;
use std::hint::black_box;
use std::time::Instant;

const HALF_LN_TAU: f64 = 0.918_938_533_204_672_8;

struct Data {
    x: Vec<f64>,
    y: Vec<f64>,
    columns: usize,
}

fn data(rows: usize, columns: usize) -> Data {
    let x = (0..rows * columns)
        .map(|i| ((i * 7919) % 1000) as f64 / 1000.0 - 0.5)
        .collect();
    let response = |i: usize| ((i * 104_729) % 1000) as f64 / 1000.0;
    let y = (0..rows)
        .map(|i| (response(i) > 0.5) as u8 as f64)
        .collect();
    Data { x, y, columns }
}

fn graph(d: &Data) -> Graph {
    let mut g = Graph::new();
    let start = g.add_vector_params("beta", d.columns);
    g.vector_normal_logp(start, d.columns, 0.0, 1.0);
    let matrix = g.store_matrix(d.x.clone(), d.y.len(), d.columns);
    let eta = g.mat_vec_mul(matrix, start, d.columns, None);
    let obs = g.add_obs_data(d.y.clone());
    g.obs_logp_bernoulli_logit(eta, obs);
    g
}

fn prior<R: Real>(beta: &[R]) -> R {
    let mut lp = R::from_f64(0.0);
    for &b in beta {
        lp += b * b * -0.5 - HALF_LN_TAU;
    }
    lp
}

/// One node per operation, as a user writes it first.
fn scalar<R: Real>(beta: &[R], d: &Data) -> R {
    let mut lp = prior(beta);
    for (row, &y) in d.x.chunks(d.columns).zip(&d.y) {
        let eta = ad::dot(beta, row);
        lp += if y == 1.0 {
            eta.log_sigmoid()
        } else {
            -eta.softplus()
        };
    }
    lp
}

/// The likelihood as one node with analytic partials. The partials buffer
/// is allocated per call here, as a straightforward user would.
fn fused<R: Real>(beta: &[R], d: &Data) -> R {
    let values: Vec<f64> = beta.iter().map(|b| b.value()).collect();
    let mut value = 0.0;
    let mut partials = vec![0.0; d.columns];
    for (row, &y) in d.x.chunks(d.columns).zip(&d.y) {
        let eta: f64 = row.iter().zip(&values).map(|(x, b)| x * b).sum();
        let (lp, slope) = if y == 1.0 {
            (eta.log_sigmoid(), (-eta).sigmoid())
        } else {
            (-eta.softplus(), -eta.sigmoid())
        };
        value += lp;
        for (g, x) in partials.iter_mut().zip(row) {
            *g += slope * x;
        }
    }
    prior(beta) + R::from_parts(value, beta, &partials)
}

fn median_microseconds(calls: usize, mut one_call: impl FnMut(usize)) -> f64 {
    let mut batches = Vec::new();
    for _ in 0..9 {
        let start = Instant::now();
        for call in 0..calls {
            one_call(call);
        }
        batches.push(start.elapsed().as_secs_f64() * 1e6 / calls as f64);
    }
    batches.sort_by(f64::total_cmp);
    batches[batches.len() / 2]
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let rows = arguments
        .next()
        .map(|value| value.parse().expect("rows is a positive integer"))
        .unwrap_or(1000);
    let columns = arguments
        .next()
        .map(|value| value.parse().expect("columns is a positive integer"))
        .unwrap_or(16);
    let d = data(rows, columns);
    let g = graph(&d);
    let mut position: Vec<f64> = (0..columns).map(|k| 0.05 * k as f64 - 0.1).collect();

    // Agreement first: a timing of the wrong model is not a comparison.
    let mut evaluator = Evaluator::new(&g);
    evaluator.compute(&g, &position);
    let mut tape = Tape::new();
    let mut grad = vec![0.0; columns];
    for (name, value) in [
        (
            "scalar",
            tape.gradient(&position, &mut grad, |b| scalar(b, &d)),
        ),
        (
            "fused",
            tape.gradient(&position, &mut grad, |b| fused(b, &d)),
        ),
    ] {
        let error = (value - evaluator.total_logp).abs() / evaluator.total_logp.abs();
        assert!(
            error < 1e-12,
            "{name}: {value} against {}",
            evaluator.total_logp
        );
    }

    let calls = 2_000;
    println!("{rows} rows, {columns} columns; microseconds per gradient (median of 9 batches)");
    let graph_us = median_microseconds(calls, |call| {
        position[0] = 0.01 * (call % 7) as f64;
        evaluator.compute(&g, black_box(&position));
        black_box(&evaluator.grad);
    });
    println!("{:<40}{graph_us:>10.2}", "graph evaluator");
    for (name, fused_likelihood) in [
        ("ad, one node per operation", false),
        ("ad, fused likelihood", true),
    ] {
        let mut grad = vec![0.0; columns];
        let us = median_microseconds(calls, |call| {
            position[0] = 0.01 * (call % 7) as f64;
            let value = if fused_likelihood {
                tape.gradient(black_box(&position), &mut grad, |b| fused(b, &d))
            } else {
                tape.gradient(black_box(&position), &mut grad, |b| scalar(b, &d))
            };
            black_box((value, &grad));
        });
        println!(
            "{name:<40}{us:>10.2}   ({} tape nodes after the last call)",
            tape.len()
        );
    }
    let us = median_microseconds(calls, |call| {
        position[0] = 0.01 * (call % 7) as f64;
        black_box(scalar(black_box(&position), &d));
    });
    println!(
        "{:<40}{us:>10.2}",
        "value only, f64, one node per operation"
    );
}
