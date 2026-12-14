//! Pathfinder validation report: how close its approximations come to exact
//! Gaussian moments and to long NUTS reference runs, what k-hat says about
//! each, and whether starting NUTS from Pathfinder draws changes a short
//! warmup.
//!
//! ```text
//! cargo run --release -p rustmc_core --example pathfinder_validation [section...]
//! ```
//!
//! Sections: `gaussian`, `reference`, `init`; all three by default.

#[path = "../tests/pathfinder_support/mod.rs"]
mod support;

use rustmc_core::diagnostics::compute_diagnostics;
use rustmc_core::pathfinder::{pathfinder, PathfinderConfig, PathfinderResult};
use rustmc_core::sampler::{SampleResult, SamplerConfig};
use rustmc_core::target::{sample_target, LogDensity};
use support::*;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let run = |name: &str| args.is_empty() || args.iter().any(|a| a == name);
    if run("gaussian") {
        gaussian();
    }
    if run("reference") {
        reference();
    }
    if run("init") {
        init();
    }
}

/// The larger error, counting NaN as infinitely large (`f64::max` would
/// drop it and report a NaN moment as exact).
fn worse(a: f64, b: f64) -> f64 {
    if b.is_nan() {
        f64::INFINITY
    } else {
        a.max(b)
    }
}

/// Largest error of `mean` in units of the exact standard deviation, largest
/// relative error of a variance, and largest absolute error of a
/// correlation.
fn moment_errors(
    mean: &[f64],
    cov: &[f64],
    exact_mean: &[f64],
    exact_cov: &[f64],
) -> (f64, f64, f64) {
    let n = mean.len();
    let sd = |c: &[f64], i: usize| c[i * n + i].sqrt();
    let mut mean_error: f64 = 0.0;
    let mut var_error: f64 = 0.0;
    let mut corr_error: f64 = 0.0;
    for i in 0..n {
        mean_error = worse(
            mean_error,
            (mean[i] - exact_mean[i]).abs() / sd(exact_cov, i),
        );
        var_error = worse(
            var_error,
            (cov[i * n + i] / exact_cov[i * n + i] - 1.0).abs(),
        );
        for j in 0..i {
            let r = cov[i * n + j] / (sd(cov, i) * sd(cov, j));
            let r_exact = exact_cov[i * n + j] / (sd(exact_cov, i) * sd(exact_cov, j));
            corr_error = worse(corr_error, (r - r_exact).abs());
        }
    }
    (mean_error, var_error, corr_error)
}

fn best_path(result: &PathfinderResult) -> &rustmc_core::pathfinder::PathDiagnostics {
    result
        .paths
        .iter()
        .filter(|p| p.succeeded())
        .max_by(|a, b| a.best_elbo.total_cmp(&b.best_elbo))
        .unwrap()
}

fn gaussian() {
    println!(
        "== Gaussian targets: exact moments vs the selected approximation and the PSIS draws =="
    );
    println!("errors: largest |mean - exact| / exact sd, largest |var / exact var - 1|, largest |corr - exact corr|");
    println!(
        "{:<26} {:>4} {:>6} {:>26} {:>26} {:>6} {:>6}",
        "target",
        "J",
        "iters",
        "approximation (mean/var/corr)",
        "4000 draws (mean/var/corr)",
        "k-hat",
        "evals"
    );
    let mut cases: Vec<GaussianCase> = Vec::new();
    for n in [10usize, 50, 100] {
        for (lo, hi) in [(1.0f64, 1.0f64), (0.5, 2.0), (0.1, 10.0)] {
            let t = DiagonalGaussian {
                mean: (0..n).map(|i| i as f64 * 0.1).collect(),
                sd: (0..n)
                    .map(|i| lo * (hi / lo).powf(i as f64 / (n - 1) as f64))
                    .collect(),
            };
            let (m, c) = (t.mean.clone(), t.covariance());
            cases.push((format!("diagonal n={n} sd {lo}-{hi}"), Box::new(t), m, c));
        }
        for rho in [0.5, 0.9] {
            let t = CorrelatedGaussian::ar1(n, rho);
            let (m, c) = (t.mean.clone(), t.cov.clone());
            cases.push((format!("AR(1) n={n} rho={rho}"), Box::new(t), m, c));
        }
        let t = CorrelatedGaussian::random(n, 11);
        let (m, c) = (t.mean.clone(), t.cov.clone());
        cases.push((format!("random dense n={n}"), Box::new(t), m, c));
    }
    for (name, target, exact_mean, exact_cov) in &cases {
        let n = exact_mean.len();
        for history in [5usize, n] {
            let config = PathfinderConfig {
                history_size: history,
                num_draws: 4000,
                num_psis_draws: 4000,
                ..Default::default()
            };
            let result = pathfinder(target.as_ref(), &config, None).unwrap();
            let path = best_path(&result);
            let approx = path.approximation.as_ref().unwrap();
            let (me, ve, ce) =
                moment_errors(&approx.mean, &approx.covariance(), exact_mean, exact_cov);
            let (dm, dv, dc) =
                moment_errors(&result.mean(), &result.covariance(), exact_mean, exact_cov);
            let evals: usize = result.paths.iter().map(|p| p.evaluations.total()).sum();
            println!(
                "{:<26} {:>4} {:>6} {:>10.1e} {:>7.3} {:>7.3} {:>10.3} {:>7.3} {:>7.3} {:>6.2} {:>6}",
                name,
                history,
                path.iterations,
                me,
                ve,
                ce,
                dm,
                dv,
                dc,
                result.pareto_k.unwrap_or(f64::NAN),
                evals
            );
        }
    }
}

/// Reference moments from a long NUTS run.
fn nuts_reference<T: LogDensity>(
    target: &T,
    transform: impl Fn(&[f64]) -> Vec<f64>,
) -> (Vec<f64>, Vec<f64>, usize) {
    let fit = sample_target(
        target,
        SamplerConfig {
            num_chains: 8,
            num_draws: 5000,
            num_warmup: 2000,
            target_accept: 0.95,
            show_progress: false,
            seed: 2026,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let values: Vec<Vec<f64>> = fit.samples.iter().flatten().map(|q| transform(q)).collect();
    let (mean, sd) = moments(&values);
    (mean, sd, fit.total_divergences())
}

fn moments(values: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let n = values[0].len();
    let count = values.len() as f64;
    let mean: Vec<f64> = (0..n)
        .map(|i| values.iter().map(|v| v[i]).sum::<f64>() / count)
        .collect();
    let sd: Vec<f64> = (0..n)
        .map(|i| {
            (values.iter().map(|v| (v[i] - mean[i]).powi(2)).sum::<f64>() / (count - 1.0)).sqrt()
        })
        .collect();
    (mean, sd)
}

fn report<T: LogDensity>(
    name: &str,
    target: &T,
    transform: impl Fn(&[f64]) -> Vec<f64> + Copy,
    labels: &[String],
    reference: &(Vec<f64>, Vec<f64>, usize),
) {
    println!("-- {name} (reference divergences: {}) --", reference.2);
    for seed in [1, 2, 3] {
        let config = PathfinderConfig {
            seed,
            ..Default::default()
        };
        let result = pathfinder(target, &config, None).unwrap();
        let values: Vec<Vec<f64>> = result.draws.iter().map(|q| transform(q)).collect();
        let (mean, sd) = moments(&values);
        let path_k: Vec<String> = result
            .paths
            .iter()
            .map(|p| p.pareto_k.map_or("-".into(), |k| format!("{k:.2}")))
            .collect();
        let elbo: Vec<String> = result
            .paths
            .iter()
            .map(|p| format!("{:.2}", p.best_elbo))
            .collect();
        println!(
            "seed {seed}: pooled k-hat {:.3} (threshold {:.3}), per-path k-hat [{}], ELBO [{}], distinct {}",
            result.pareto_k.unwrap_or(f64::NAN),
            result.pareto_k_threshold(),
            path_k.join(", "),
            elbo.join(", "),
            result.distinct_draws
        );
        let mut worst_mean: f64 = 0.0;
        let mut worst_sd: f64 = 0.0;
        for i in 0..labels.len() {
            let mean_gap = (mean[i] - reference.0[i]) / reference.1[i];
            let sd_ratio = sd[i] / reference.1[i];
            worst_mean = worst_mean.max(mean_gap.abs());
            worst_sd = worst_sd.max((sd_ratio - 1.0).abs());
            if seed == 1 {
                println!(
                    "    {:<10} ref {:>8.3} ({:>6.3})  pathfinder {:>8.3} ({:>6.3})  mean gap {:>6.2} sd, sd ratio {:>5.2}",
                    labels[i], reference.0[i], reference.1[i], mean[i], sd[i], mean_gap, sd_ratio
                );
            }
        }
        println!("    worst |mean gap| {worst_mean:.2} sd, worst |sd ratio - 1| {worst_sd:.2}");
    }
}

fn reference() {
    println!("\n== Non-Gaussian targets: multi-path Pathfinder vs long NUTS ==");
    let logistic = LogisticRegression::simulated(200, 5, 17);
    let labels = logistic.parameter_names();
    let reference_fit = nuts_reference(&logistic, |q| q.to_vec());
    report(
        "logistic regression, n=200, p=5",
        &logistic,
        |q| q.to_vec(),
        &labels,
        &reference_fit,
    );

    // Both eight-schools parameterizations are compared on (mu, log tau,
    // theta), with the reference from the non-centered one, which NUTS
    // samples without divergences.
    let noncentered = EightSchools { centered: false };
    let centered = EightSchools { centered: true };
    let shared = |model: &'static EightSchools| {
        move |q: &[f64]| {
            let mut out = vec![q[0], q[1]];
            out.extend(model.theta(q));
            out
        }
    };
    static NONCENTERED: EightSchools = EightSchools { centered: false };
    static CENTERED: EightSchools = EightSchools { centered: true };
    let labels: Vec<String> = ["mu".to_string(), "log_tau".to_string()]
        .into_iter()
        .chain((0..8).map(|j| format!("theta[{j}]")))
        .collect();
    let reference_fit = nuts_reference(&noncentered, shared(&NONCENTERED));
    report(
        "eight schools, non-centered",
        &noncentered,
        shared(&NONCENTERED),
        &labels,
        &reference_fit,
    );
    report(
        "eight schools, centered (funnel)",
        &centered,
        shared(&CENTERED),
        &labels,
        &reference_fit,
    );

    let funnel = Funnel { k: 9 };
    let funnel_labels: Vec<String> = (0..10)
        .map(|i| {
            if i == 0 {
                "v".into()
            } else {
                format!("x[{i}]")
            }
        })
        .collect();
    // Exact: v ~ N(0, 3); x_i has mean 0 and sd sqrt(E exp(v)) = exp(9/4).
    let exact = (
        vec![0.0; 10],
        std::iter::once(3.0)
            .chain(std::iter::repeat_n((9.0f64 / 4.0).exp(), 9))
            .collect(),
        0,
    );
    report(
        "Neal's funnel, 10 dims (exact moments)",
        &funnel,
        |q| q.to_vec(),
        &funnel_labels,
        &exact,
    );
}

/// Warmup outcomes from random and Pathfinder starts.
fn init() {
    println!("\n== NUTS warmup=200 from random starts vs Pathfinder starts ==");
    println!(
        "{:<34} {:<10} {:>5} {:>10} {:>10} {:>10} {:>10} {:>9}",
        "model", "init", "seed", "warm div", "draw div", "min ESS", "max R-hat", "pf evals"
    );
    let logistic = LogisticRegression::simulated(200, 5, 17);
    let centered = EightSchools { centered: true };
    let noncentered = EightSchools { centered: false };
    let ar1 = CorrelatedGaussian::ar1(50, 0.9);
    let offset = DiagonalGaussian {
        mean: (0..20).map(|i| 50.0 + i as f64).collect(),
        sd: (0..20).map(|i| 0.01 * (1.0 + i as f64)).collect(),
    };
    let models: Vec<(&str, &dyn LogDensity)> = vec![
        ("logistic regression", &logistic),
        ("eight schools centered", &centered),
        ("eight schools non-centered", &noncentered),
        ("AR(1) Gaussian n=50", &ar1),
        ("narrow Gaussian far from origin", &offset),
    ];
    for (name, target) in models {
        let mut totals = [(0usize, 0usize, 0.0f64); 2];
        for seed in 1..=5u64 {
            let config = SamplerConfig {
                num_chains: 4,
                num_warmup: 200,
                num_draws: 1000,
                seed,
                show_progress: false,
                ..Default::default()
            };
            for (index, label) in ["random", "pathfinder"].iter().enumerate() {
                let (fit, evals): (SampleResult, usize) = if index == 0 {
                    (sample_target(target, config.clone(), None).unwrap(), 0)
                } else {
                    let pf_config = PathfinderConfig {
                        seed,
                        ..Default::default()
                    };
                    let (fit, found) = rustmc_core::pathfinder::sample_target_with_pathfinder_init(
                        target,
                        config.clone(),
                        &pf_config,
                    )
                    .unwrap();
                    (fit, found.paths.iter().map(|p| p.evaluations.total()).sum())
                };
                let warm_div: usize = fit
                    .transitions
                    .iter()
                    .flatten()
                    .filter(|t| t.is_warmup && t.divergent)
                    .count();
                let draw_div = fit
                    .transitions
                    .iter()
                    .flatten()
                    .filter(|t| !t.is_warmup && t.divergent)
                    .count();
                let report = compute_diagnostics(
                    &fit.samples,
                    &fit.param_names,
                    &fit.accept_rates,
                    draw_div,
                );
                let min_ess = report
                    .params
                    .iter()
                    .map(|p| p.ess_bulk)
                    .fold(f64::INFINITY, f64::min);
                let max_rhat = report.params.iter().map(|p| p.r_hat).fold(0.0, f64::max);
                totals[index].0 += warm_div;
                totals[index].1 += draw_div;
                totals[index].2 += min_ess;
                println!(
                    "{:<34} {:<10} {:>5} {:>10} {:>10} {:>10.0} {:>10.3} {:>9}",
                    name, label, seed, warm_div, draw_div, min_ess, max_rhat, evals
                );
            }
        }
        for (index, label) in ["random", "pathfinder"].iter().enumerate() {
            println!(
                "{:<34} {:<10} {:>5} {:>10} {:>10} {:>10.0}",
                name,
                label,
                "sum",
                totals[index].0,
                totals[index].1,
                totals[index].2 / 5.0
            );
        }
    }
}
