//! Pathfinder end to end: exact Gaussian moments, non-Gaussian targets
//! against NUTS, k-hat on the funnel, failure reporting, determinism, graph
//! models, and NUTS started from Pathfinder draws.
//!
//! `examples/pathfinder_validation.rs` prints the fuller tables these
//! assertions are drawn from.

mod pathfinder_support;

use pathfinder_support::*;
use rustmc_core::data::{DataBinding, DataInputs};
use rustmc_core::graph::Graph;
use rustmc_core::model::{compile, GraphModel, ModelSpec};
use rustmc_core::pathfinder::{
    pathfinder, pathfinder_graph, sample_target_with_pathfinder_init, LbfgsTermination,
    PathfinderConfig, PathfinderResult,
};
use rustmc_core::sampler::SamplerConfig;
use rustmc_core::target::{sample_target, LogDensity};
use std::collections::HashMap;
use std::sync::Arc;

/// The larger error, counting NaN as infinitely large (`f64::max` would
/// drop it and report a NaN moment as exact).
fn worse(a: f64, b: f64) -> f64 {
    if b.is_nan() {
        f64::INFINITY
    } else {
        a.max(b)
    }
}

/// Largest `|mean - exact| / exact sd`, `|var / exact var - 1|` and
/// `|corr - exact corr|` over the coordinates.
fn moment_errors(
    mean: &[f64],
    cov: &[f64],
    exact_mean: &[f64],
    exact_cov: &[f64],
) -> (f64, f64, f64) {
    let n = mean.len();
    let sd = |c: &[f64], i: usize| c[i * n + i].sqrt();
    let (mut m, mut v, mut r) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        m = worse(m, (mean[i] - exact_mean[i]).abs() / sd(exact_cov, i));
        v = worse(v, (cov[i * n + i] / exact_cov[i * n + i] - 1.0).abs());
        for j in 0..i {
            let corr = cov[i * n + j] / (sd(cov, i) * sd(cov, j));
            let exact = exact_cov[i * n + j] / (sd(exact_cov, i) * sd(exact_cov, j));
            r = worse(r, (corr - exact).abs());
        }
    }
    (m, v, r)
}

/// The successful path with the highest ELBO, whose approximation is the
/// one single-path Pathfinder would return.
fn best_approximation(
    result: &PathfinderResult,
) -> &rustmc_core::pathfinder::GaussianApproximation {
    result
        .paths
        .iter()
        .filter(|p| p.succeeded())
        .max_by(|a, b| a.best_elbo.total_cmp(&b.best_elbo))
        .and_then(|p| p.approximation.as_ref())
        .unwrap()
}

fn gaussians(n: usize) -> Vec<GaussianCase> {
    let diagonal = DiagonalGaussian::spread(n);
    let ar1 = CorrelatedGaussian::ar1(n, 0.9);
    let dense = CorrelatedGaussian::random(n, 11);
    vec![
        (
            format!("diagonal n={n}"),
            diagonal.mean.clone(),
            diagonal.covariance(),
            Box::new(diagonal) as Box<dyn LogDensity>,
        ),
        (
            format!("AR(1) n={n}"),
            ar1.mean.clone(),
            ar1.cov.clone(),
            Box::new(ar1),
        ),
        (
            format!("dense n={n}"),
            dense.mean.clone(),
            dense.cov.clone(),
            Box::new(dense),
        ),
    ]
    .into_iter()
    .map(|(name, mean, cov, target)| (name, target, mean, cov))
    .collect()
}

#[test]
fn support_targets_have_correct_gradients() {
    check_gradient(
        &LogisticRegression::simulated(50, 3, 1),
        &[0.3, -0.2, 0.5, 1.0],
    );
    let q: Vec<f64> = (0..10).map(|i| 0.3 * i as f64 - 1.0).collect();
    check_gradient(&EightSchools { centered: true }, &q);
    check_gradient(&EightSchools { centered: false }, &q);
    check_gradient(&Funnel { k: 4 }, &[0.5, 1.0, -0.4, 0.2, 2.0]);
    check_gradient(
        &CorrelatedGaussian::ar1(6, 0.8),
        &[0.1, 0.4, -0.3, 1.0, 2.0, -1.0],
    );
    check_gradient(
        &CorrelatedGaussian::random(5, 3),
        &[0.1, 0.4, -0.3, 1.0, 2.0],
    );
}

#[test]
fn a_scaled_identity_gaussian_is_recovered_exactly() {
    // With covariance c I the first update makes the diagonal estimate
    // exactly c, so every later approximation is the target itself and the
    // ELBO estimates have no variance.
    let n = 100;
    let target = DiagonalGaussian {
        mean: (0..n).map(|i| (i as f64 * 0.3).sin()).collect(),
        sd: vec![1.5; n],
    };
    let result = pathfinder(&target, &PathfinderConfig::default(), None).unwrap();
    let approximation = best_approximation(&result);
    let (m, v, r) = moment_errors(
        &approximation.mean,
        &approximation.covariance(),
        &target.mean,
        &target.covariance(),
    );
    assert!(m < 1e-10 && v < 1e-10 && r < 1e-10, "{m} {v} {r}");
    // log Z = n log(1.5 sqrt(2 pi)) for this unnormalized density.
    let log_z = n as f64 * (1.5 * (2.0 * std::f64::consts::PI).sqrt()).ln();
    for path in &result.paths {
        assert!(
            (path.best_elbo - log_z).abs() < 1e-8,
            "{} vs {log_z}",
            path.best_elbo
        );
    }
}

#[test]
fn gaussian_means_are_recovered_up_to_a_hundred_dimensions() {
    // With a history as long as the dimension the selected approximation's
    // mean is within 0.01 exact standard deviations (largest seen in the
    // validation example: 3.2e-3, at 10 dimensions). The default history
    // of 5 meets that at 10 dimensions (largest 6e-3) but not beyond.
    for n in [10, 50, 100] {
        for (name, target, mean, cov) in gaussians(n) {
            for history in [n, 5] {
                if history == 5 && n > 10 {
                    continue;
                }
                let config = PathfinderConfig {
                    history_size: history,
                    num_draws: 200,
                    num_psis_draws: 200,
                    ..Default::default()
                };
                let result = pathfinder(target.as_ref(), &config, None).unwrap();
                let approximation = best_approximation(&result);
                let (m, _, _) = moment_errors(
                    &approximation.mean,
                    &approximation.covariance(),
                    &mean,
                    &cov,
                );
                assert!(m < 1e-2, "{name}, J={history}: mean error {m} sd");
            }
        }
    }
}

#[test]
fn ten_dimensional_gaussians_are_recovered_by_the_resampled_draws() {
    // Pooled over four paths and PSIS resampled, 4000 draws match the
    // exact means, variances and correlations to within Monte Carlo error
    // (about 0.07 for a variance from roughly 2500 distinct draws; the
    // largest errors seen were 0.13 sd, 0.09 and 0.12).
    for (name, target, mean, cov) in gaussians(10) {
        let config = PathfinderConfig {
            history_size: 10,
            num_draws: 4000,
            num_psis_draws: 4000,
            ..Default::default()
        };
        let result = pathfinder(target.as_ref(), &config, None).unwrap();
        let (m, v, r) = moment_errors(&result.mean(), &result.covariance(), &mean, &cov);
        assert!(m < 0.2 && v < 0.2 && r < 0.2, "{name}: {m} {v} {r}");
        // The approximation itself is coarser: L-BFGS curvature pairs give
        // the inverse Hessian only along the directions it explored.
        let approximation = best_approximation(&result);
        let (_, v, r) = moment_errors(
            &approximation.mean,
            &approximation.covariance(),
            &mean,
            &cov,
        );
        assert!(v < 0.5 && r < 0.3, "{name}: approximation {v} {r}");
    }
}

#[test]
fn k_hat_flags_the_covariances_pathfinder_cannot_recover() {
    // At 50 and 100 correlated dimensions the L-BFGS inverse Hessian misses
    // much of the covariance (variance errors of 40% to 95%), and the
    // resampled draws inherit it. Whenever those draws are off by more than
    // 30% in a variance, k-hat must say so.
    let mut flagged = 0;
    for n in [50, 100] {
        for (name, target, mean, cov) in gaussians(n) {
            let config = PathfinderConfig {
                num_draws: 1000,
                num_psis_draws: 1000,
                ..Default::default()
            };
            let result = pathfinder(target.as_ref(), &config, None).unwrap();
            let (_, v, _) = moment_errors(&result.mean(), &result.covariance(), &mean, &cov);
            let k = result.pareto_k.unwrap();
            if v > 0.3 {
                flagged += 1;
                assert!(
                    k > result.pareto_k_threshold(),
                    "{name}: variance error {v}, k-hat {k}"
                );
            }
        }
    }
    assert!(
        flagged >= 4,
        "only {flagged} cases were badly off; the check is too weak"
    );
}

/// Moments of `values` (one vector per draw).
fn moments(values: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let n = values[0].len();
    let count = values.len() as f64;
    let mean: Vec<f64> = (0..n)
        .map(|i| values.iter().map(|v| v[i]).sum::<f64>() / count)
        .collect();
    let sd = (0..n)
        .map(|i| {
            (values.iter().map(|v| (v[i] - mean[i]).powi(2)).sum::<f64>() / (count - 1.0)).sqrt()
        })
        .collect();
    (mean, sd)
}

#[test]
fn logistic_regression_matches_nuts() {
    let target = LogisticRegression::simulated(200, 5, 17);
    let reference = sample_target(
        &target,
        SamplerConfig {
            num_chains: 4,
            num_draws: 2500,
            num_warmup: 1000,
            show_progress: false,
            seed: 2026,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let report = reference.diagnostics();
    assert!(report
        .params
        .iter()
        .all(|p| p.r_hat < 1.01 && p.ess_bulk > 2000.0));
    let (ref_mean, ref_sd) = moments(&reference.samples.concat());
    for seed in [1, 2, 3] {
        let result = pathfinder(
            &target,
            &PathfinderConfig {
                seed,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(result.successful_paths(), 4);
        let k = result.pareto_k.unwrap();
        assert!(k < result.pareto_k_threshold(), "seed {seed}: k-hat {k}");
        let (mean, sd) = moments(&result.draws);
        for i in 0..6 {
            // Seen: at most 0.10 sd and 7%.
            let gap = (mean[i] - ref_mean[i]) / ref_sd[i];
            let ratio = sd[i] / ref_sd[i];
            assert!(
                gap.abs() < 0.25,
                "seed {seed}, coordinate {i}: mean gap {gap}"
            );
            assert!(
                (ratio - 1.0).abs() < 0.2,
                "seed {seed}, coordinate {i}: sd ratio {ratio}"
            );
        }
    }
}

#[test]
fn k_hat_flags_the_funnels() {
    // Centered eight schools and Neal's funnel: Pathfinder's normals sit in
    // the neck (centered eight schools reports mu near 0 with sd 0.6 where
    // the posterior has 4.4 and 3.3), and k-hat says so on every seed.
    for seed in [1, 2, 3] {
        let config = PathfinderConfig {
            seed,
            ..Default::default()
        };
        let centered = pathfinder(&EightSchools { centered: true }, &config, None).unwrap();
        let funnel = pathfinder(&Funnel { k: 9 }, &config, None).unwrap();
        for (name, result) in [("eight schools", &centered), ("funnel", &funnel)] {
            let k = result.pareto_k.unwrap();
            assert!(
                k > result.pareto_k_threshold(),
                "{name}, seed {seed}: k-hat {k}"
            );
        }
        // The centered fit sits in the neck: tau too small (log tau mean
        // below the posterior's 0.8) and mu far too certain (posterior sd
        // 3.3).
        let (mean, sd) = moments(&centered.draws);
        assert!(mean[1] < 0.8 - 0.5, "seed {seed}: log tau mean {}", mean[1]);
        assert!(sd[0] < 3.3 / 2.0, "seed {seed}: mu sd {}", sd[0]);
    }
}

#[test]
fn results_do_not_depend_on_the_thread_count() {
    let target = EightSchools { centered: false };
    let run = |threads| {
        pathfinder(
            &target,
            &PathfinderConfig {
                num_threads: threads,
                num_draws: 100,
                num_psis_draws: 50,
                ..Default::default()
            },
            None,
        )
        .unwrap()
    };
    let one = run(1);
    let four = run(4);
    assert_eq!(one.draws, four.draws);
    assert_eq!(one.log_density, four.log_density);
    assert_eq!(one.pareto_k, four.pareto_k);
    for (a, b) in one.paths.iter().zip(&four.paths) {
        assert_eq!(a.elbo, b.elbo);
        assert_eq!(a.initial_position, b.initial_position);
    }
    // Another seed gives other draws; the paths start from distinct points.
    let other = pathfinder(
        &target,
        &PathfinderConfig {
            seed: 43,
            num_draws: 100,
            num_psis_draws: 50,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_ne!(one.draws, other.draws);
    let starts: Vec<_> = one
        .paths
        .iter()
        .map(|p| p.initial_position.clone())
        .collect();
    for (i, a) in starts.iter().enumerate() {
        for b in &starts[..i] {
            assert_ne!(a, b);
        }
    }
}

#[test]
fn single_path_without_resampling_returns_every_draw() {
    let target = DiagonalGaussian::spread(5);
    let result = pathfinder(
        &target,
        &PathfinderConfig {
            num_paths: 1,
            num_draws: 300,
            psis_resample: false,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert!(!result.resampled);
    assert_eq!(result.draws.len(), 300);
    assert!(result.draw_path.iter().all(|&p| p == 0));
    let path = &result.paths[0];
    assert!(
        path.termination.unwrap().converged(),
        "{:?}",
        path.termination
    );
    assert_eq!(path.elbo.len(), path.iterations);
    assert_eq!(
        path.evaluations.elbo,
        25 * (path.iterations - path.approximation_failures)
    );
    assert_eq!(path.evaluations.draws, 300);
    // Each draw's log q is the approximation's density there.
    let approximation = path.approximation.as_ref().unwrap();
    let n = 5;
    let cov = approximation.covariance();
    let precision = invert_spd(&cov, n);
    let log_det = approximation.log_det_covariance();
    for (draw, &log_q) in result.draws.iter().zip(&result.log_approx_density).take(10) {
        let d: Vec<f64> = draw
            .iter()
            .zip(&approximation.mean)
            .map(|(a, b)| a - b)
            .collect();
        let quad: f64 = (0..n)
            .map(|i| d[i] * (0..n).map(|j| precision[i * n + j] * d[j]).sum::<f64>())
            .sum();
        let expected = -0.5 * (log_det + quad + n as f64 * (2.0 * std::f64::consts::PI).ln());
        assert!((log_q - expected).abs() < 1e-8, "{log_q} vs {expected}");
    }
}

/// Flat (zero gradient) for `x < 0`, a standard normal at 2 for `x >= 0`.
struct FlatThenNormal;
impl LogDensity for FlatThenNormal {
    fn dimension(&self) -> usize {
        1
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        if q[0] < 0.0 {
            g[0] = 0.0;
            return Ok(-2.0);
        }
        g[0] = -(q[0] - 2.0);
        Ok(-0.5 * (q[0] - 2.0).powi(2))
    }
}

#[test]
fn failed_paths_are_reported_not_dropped() {
    // Path 0 starts on the plateau, where the gradient is zero: L-BFGS
    // stops at once (a stationary point, as far as it can tell), takes no
    // step, and so has no approximation. The others succeed.
    let config = PathfinderConfig {
        num_draws: 200,
        num_psis_draws: 100,
        ..Default::default()
    };
    let initial = vec![vec![-1.0], vec![1.0], vec![3.0], vec![0.5]];
    let result = pathfinder(&FlatThenNormal, &config, Some(initial)).unwrap();
    assert_eq!(result.successful_paths(), 3);
    let failed = &result.paths[0];
    assert!(!failed.succeeded());
    assert_eq!(failed.termination, Some(LbfgsTermination::AbsoluteGradient));
    assert_eq!(failed.iterations, 0);
    assert!(failed.approximation.is_none() && failed.elbo.is_empty());
    assert!(
        failed.error.as_deref().unwrap().contains("no iteration"),
        "{:?}",
        failed.error
    );
    assert!(result.draw_path.iter().all(|&p| p != 0));
    // Every path failing is an error naming each path.
    let error = pathfinder(&FlatThenNormal, &config, Some(vec![vec![-1.0]; 4])).unwrap_err();
    assert!(error.contains("every Pathfinder path failed"), "{error}");
    for path in 0..4 {
        assert!(error.contains(&format!("path {path}:")), "{error}");
    }
}

#[test]
fn unusable_starts_and_target_errors_are_errors() {
    struct NowhereFinite;
    impl LogDensity for NowhereFinite {
        fn dimension(&self) -> usize {
            2
        }
        fn log_density_gradient(&self, _: &[f64], g: &mut [f64]) -> Result<f64, String> {
            g.fill(0.0);
            Ok(f64::NAN)
        }
    }
    let error = pathfinder(&NowhereFinite, &PathfinderConfig::default(), None).unwrap_err();
    assert!(error.contains("no start"), "{error}");

    struct Failing;
    impl LogDensity for Failing {
        fn dimension(&self) -> usize {
            1
        }
        fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
            if q[0].abs() < 0.5 {
                return Err("backend unavailable".into());
            }
            g[0] = -q[0];
            Ok(-0.5 * q[0] * q[0])
        }
    }
    // L-BFGS heads for 0 and the target fails there: the run ends with the
    // target's error, as a fit does.
    let error = pathfinder(
        &Failing,
        &PathfinderConfig::default(),
        Some(vec![vec![1.5]; 4]),
    )
    .unwrap_err();
    assert!(error.contains("backend unavailable"), "{error}");

    let target = DiagonalGaussian::spread(3);
    let error = pathfinder(
        &target,
        &PathfinderConfig::default(),
        Some(vec![vec![0.0; 3]]),
    )
    .unwrap_err();
    assert!(
        error.contains("one unconstrained parameter vector per path"),
        "{error}"
    );
    let error = pathfinder(
        &target,
        &PathfinderConfig {
            num_elbo_draws: 0,
            ..Default::default()
        },
        None,
    )
    .unwrap_err();
    assert!(error.contains("num_elbo_draws"), "{error}");
}

#[test]
fn initial_positions_prefer_distinct_finite_draws() {
    let target = DiagonalGaussian::spread(4);
    let result = pathfinder(&target, &PathfinderConfig::default(), None).unwrap();
    let starts = result.initial_positions(6, |_| Ok(true)).unwrap();
    assert_eq!(starts.len(), 6);
    for (i, a) in starts.iter().enumerate() {
        assert!(result.draws.contains(a));
        for b in &starts[..i] {
            assert_ne!(a, b);
        }
    }
}

#[test]
fn initial_positions_skip_draws_the_check_refuses() {
    let target = DiagonalGaussian::spread(2);
    let result = pathfinder(&target, &PathfinderConfig::default(), None).unwrap();
    let starts = result.initial_positions(4, |x| Ok(x[0] > -2.0)).unwrap();
    assert!(starts.iter().all(|x| x[0] > -2.0));
    let error = result.initial_positions(4, |_| Ok(false)).unwrap_err();
    assert!(error.contains("finite log density and gradient"), "{error}");
    let error = result
        .initial_positions(4, |_| Err("backend down".to_string()))
        .unwrap_err();
    assert_eq!(error, "backend down");
}

/// A standard normal whose gradient is NaN below -0.3, though its density is
/// finite there: a draw there can be scored but cannot start a chain.
struct NanGradientBelowPoint3;

impl LogDensity for NanGradientBelowPoint3 {
    fn dimension(&self) -> usize {
        1
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        g[0] = if q[0] < -0.3 { f64::NAN } else { -q[0] };
        Ok(-0.5 * q[0] * q[0])
    }
}

#[test]
fn pathfinder_starts_skip_draws_with_a_non_finite_gradient() {
    // Most draws have a usable gradient, but the first ones taken used to
    // include draws below -0.3 and the sampler refused them, failing the
    // call for seeds 1, 2, 3 and 5.
    for seed in 1..=5 {
        let (fit, found) = sample_target_with_pathfinder_init(
            &NanGradientBelowPoint3,
            SamplerConfig {
                num_chains: 4,
                num_draws: 100,
                num_warmup: 100,
                show_progress: false,
                seed,
                ..Default::default()
            },
            &PathfinderConfig {
                seed,
                ..Default::default()
            },
        )
        .unwrap_or_else(|error| panic!("seed {seed}: {error}"));
        assert_eq!(fit.samples.len(), 4);
        assert!(found.draws.iter().any(|d| d[0] < -0.3), "seed {seed}");
    }
}

#[test]
fn an_oversized_sampling_request_is_refused_before_pathfinder_runs() {
    struct Counting(std::sync::atomic::AtomicUsize);
    impl LogDensity for Counting {
        fn dimension(&self) -> usize {
            300
        }
        fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            for (g, q) in g.iter_mut().zip(q) {
                *g = -q;
            }
            Ok(-0.5 * q.iter().map(|v| v * v).sum::<f64>())
        }
    }
    let target = Counting(Default::default());
    // 4 chains of a million 300-dimensional draws: within the transition
    // limit, but 1.2e9 retained values.
    let error = sample_target_with_pathfinder_init(
        &target,
        SamplerConfig {
            num_chains: 4,
            num_draws: 1_000_000,
            num_warmup: 100,
            show_progress: false,
            ..Default::default()
        },
        &PathfinderConfig::default(),
    )
    .unwrap_err();
    assert!(error.contains("safety limit"), "{error}");
    assert_eq!(target.0.load(std::sync::atomic::Ordering::Relaxed), 0);
}

#[test]
fn nuts_from_pathfinder_starts_recovers_a_correlated_gaussian() {
    let target = CorrelatedGaussian::ar1(10, 0.9);
    let config = SamplerConfig {
        num_chains: 4,
        num_draws: 2000,
        num_warmup: 300,
        show_progress: false,
        seed: 9,
        ..Default::default()
    };
    let (fit, found) =
        sample_target_with_pathfinder_init(&target, config.clone(), &PathfinderConfig::default())
            .unwrap();
    assert_eq!(found.successful_paths(), 4);
    let report = fit.diagnostics();
    assert_eq!(fit.total_divergences(), 0);
    for (i, p) in report.params.iter().enumerate() {
        assert!(p.r_hat < 1.01, "{}: r-hat {}", p.name, p.r_hat);
        assert!(p.ess_bulk > 400.0, "{}: ESS {}", p.name, p.ess_bulk);
        let z = (p.mean - target.mean[i]) / p.mcse_mean;
        assert!(
            z.abs() < 4.0,
            "{}: mean {} vs {} ({z} MCSE)",
            p.name,
            p.mean,
            target.mean[i]
        );
    }
    // Without Pathfinder the starts are still the seeded random ones:
    // repeatable, and not the Pathfinder starts. (This does not compare with
    // the previous release; the random start code only gained a seed-domain
    // parameter, which the sampler passes as before.)
    let plain = sample_target(&target, config.clone(), None).unwrap();
    let again = sample_target(&target, config, None).unwrap();
    assert_eq!(plain.samples, again.samples);
    assert_ne!(plain.samples, fit.samples);
}

fn graph_model() -> (GraphModel, DataBinding) {
    // mu ~ Normal(0, 10), sigma ~ HalfNormal(5), y ~ Normal(mu, sigma).
    let definition: ModelSpec = serde_json::from_value(serde_json::json!({
        "dimensions": {}, "potentials": [], "deterministics": [],
        "priors": [
            {"Normal": {"name": "mu", "mu": {"Const": 0.0}, "sigma": {"Const": 10.0}}},
            {"HalfNormal": {"name": "sigma", "sigma": {"Const": 5.0}}}
        ],
        "likelihoods": [{"family": "Normal", "name": "obs", "mu_expr": {"Param": "mu"},
                         "sigma": {"Param": "sigma"}, "observed_key": "y"}]
    }))
    .unwrap();
    let y: Vec<f64> = (0..40)
        .map(|i| 3.0 + ((i * 7) % 11) as f64 / 5.0 - 1.0)
        .collect();
    let data = HashMap::from([("y".to_string(), y.clone())]);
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
                vectors: HashMap::from([("y".to_string(), Arc::from(y))]),
                ..DataInputs::default()
            },
            "0",
        )
        .unwrap();
    (model, binding)
}

#[test]
fn graph_models_report_constrained_draws_and_start_nuts() {
    let (model, binding) = graph_model();
    let found = model
        .pathfinder(&binding, &PathfinderConfig::default(), None)
        .unwrap();
    assert_eq!(found.samples.param_names, vec!["mu", "sigma"]);
    let draws = &found.samples.samples[0];
    assert_eq!(draws.len(), 1000);
    // sigma is reported on its constrained (positive) scale; the raw
    // draws keep the unconstrained log scale.
    let raw = found.samples.unconstrained_samples.as_ref().unwrap();
    for (draw, position) in draws.iter().zip(&raw[0]) {
        assert!(draw[1] > 0.0);
        assert!((draw[1] - position[1].exp()).abs() < 1e-12 * draw[1]);
        assert_eq!(draw[0], position[0]);
    }
    // Against NUTS on the same model.
    let config = SamplerConfig {
        num_chains: 4,
        num_draws: 2000,
        num_warmup: 500,
        show_progress: false,
        ..Default::default()
    };
    let reference = model.sample(binding.clone(), config.clone(), None).unwrap();
    let (ref_mean, ref_sd) = (reference.samples.mean(), reference.samples.std());
    let (mean, _) = moments(draws);
    for i in 0..2 {
        assert!(
            ((mean[i] - ref_mean[i]) / ref_sd[i]).abs() < 0.25,
            "{i}: {mean:?} vs {ref_mean:?}"
        );
    }
    assert!(found.result.pareto_k.unwrap() < 0.7);
    // The graph-level function agrees with the model-level one.
    let direct = pathfinder_graph(
        &model.structure,
        &binding,
        &PathfinderConfig::default(),
        None,
    )
    .unwrap();
    assert_eq!(direct.draws, found.result.draws);
    // And NUTS from Pathfinder starts.
    let (fit, _) = model
        .sample_with_pathfinder_init(binding, config, &PathfinderConfig::default())
        .unwrap();
    let report = fit.samples.diagnostics();
    for (i, p) in report.params.iter().enumerate() {
        assert!(p.r_hat < 1.01);
        assert!(((p.mean - ref_mean[i]) / ref_sd[i]).abs() < 0.1);
    }
}

#[test]
fn graph_models_with_discrete_latents_are_refused() {
    let mut graph = Graph::new();
    rustmc_core::distributions::Bernoulli::prior(&mut graph, "z", 0.5);
    let binding = DataBinding::from_graph(&graph).unwrap();
    let error = pathfinder_graph(&graph, &binding, &PathfinderConfig::default(), None).unwrap_err();
    assert!(error.contains("discrete latent"), "{error}");
}

/// A standard normal whose gradient is NaN below -0.8; its log density is
/// finite everywhere.
struct NanGradientBelow;
impl LogDensity for NanGradientBelow {
    fn dimension(&self) -> usize {
        1
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        g[0] = if q[0] < -0.8 { f64::NAN } else { -q[0] };
        Ok(-0.5 * q[0] * q[0])
    }
}

#[test]
fn draws_are_scored_by_log_density_alone() {
    // L-BFGS needs the gradient, but a draw's weight needs only log p, so
    // the 21.2% of the mass below -0.8 must not be dropped.
    let result = pathfinder(
        &NanGradientBelow,
        &PathfinderConfig {
            num_psis_draws: 4000,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert!(result.paths.iter().all(|p| p.draws_outside_support == 0));
    let below = result.draws.iter().filter(|d| d[0] < -0.8).count() as f64 / 4000.0;
    assert!((below - 0.2119).abs() < 0.04, "{below}");
}

#[test]
fn a_single_path_is_not_resampled_as_in_cmdstan() {
    let result = pathfinder(
        &DiagonalGaussian::spread(3),
        &PathfinderConfig {
            num_paths: 1,
            num_draws: 300,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert!(!result.resampled);
    assert_eq!(result.draws.len(), 300);
    assert!(result.pareto_k.is_some());
}

#[test]
fn oversized_requests_are_errors_not_panics() {
    let target = DiagonalGaussian::spread(3);
    for config in [
        PathfinderConfig {
            num_psis_draws: usize::MAX / 2,
            ..Default::default()
        },
        PathfinderConfig {
            num_elbo_draws: usize::MAX / 2,
            ..Default::default()
        },
    ] {
        let error = pathfinder(&target, &config, None).unwrap_err();
        assert!(error.contains("safety limit"), "{error}");
    }
}

#[test]
fn an_unusable_supplied_start_fails_only_its_path() {
    struct Positive;
    impl LogDensity for Positive {
        fn dimension(&self) -> usize {
            1
        }
        fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
            if q[0] <= 0.0 {
                g[0] = 0.0;
                return Ok(f64::NEG_INFINITY);
            }
            // Gamma(50, 1) on x > 0, unnormalized: mode 49, far enough
            // from 0 that normal approximations do not reach it.
            g[0] = 49.0 / q[0] - 1.0;
            Ok(49.0 * q[0].ln() - q[0])
        }
    }
    let config = PathfinderConfig {
        num_paths: 2,
        ..Default::default()
    };
    let result = pathfinder(&Positive, &config, Some(vec![vec![-2.0], vec![40.0]])).unwrap();
    assert_eq!(result.successful_paths(), 1);
    let failed = &result.paths[0];
    assert!(
        failed.error.as_deref().unwrap().contains("supplied init"),
        "{:?}",
        failed.error
    );
    assert!(result.draw_path.iter().all(|&p| p == 1));
}

#[test]
fn a_target_too_narrow_for_the_curvature_check_is_flagged() {
    // sd 8e-7: every update's curvature, 1.6e12, exceeds the check's 1e12,
    // so no pair enters and the approximation keeps unit variance. The
    // draws are useless; the diagnostics must say so.
    let target = DiagonalGaussian {
        mean: vec![0.0],
        sd: vec![8e-7],
    };
    let result = pathfinder(&target, &PathfinderConfig::default(), None).unwrap();
    let flagged = match result.pareto_k {
        Some(k) => k > result.pareto_k_threshold(),
        None => result.pareto_k_tail != rustmc_core::psis::TailFit::NoTail,
    };
    assert!(
        flagged,
        "k-hat {:?}, tail {:?}",
        result.pareto_k, result.pareto_k_tail
    );
}

/// A standard Cauchy plus a constant.
struct OffsetCauchy(f64);

impl LogDensity for OffsetCauchy {
    fn dimension(&self) -> usize {
        1
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        g[0] = -2.0 * q[0] / (1.0 + q[0] * q[0]);
        Ok(self.0 - (1.0 + q[0] * q[0]).ln())
    }
}

#[test]
fn a_large_constant_in_the_log_density_does_not_hide_a_tail() {
    // Rounding in log p - log q grows with |log p|, so ratios that differ by
    // less than a few epsilons of |log p| are taken as tied. A constant of
    // 1e10 makes that about 1.4e-4, far below the Cauchy's real spread.
    let few = pathfinder(
        &OffsetCauchy(1e10),
        &PathfinderConfig {
            num_paths: 1,
            num_draws: 20,
            seed: 1,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(few.pareto_k_tail, rustmc_core::psis::TailFit::TooShort);
    // With 2e13 the tolerance used to be 4.5 log units, wider than the 3.3
    // the 190 largest ratios span, and the heavy tail (ArviZ: k = 1.62 on
    // these ratios) was reported as no tail at all.
    let config = PathfinderConfig {
        seed: 2,
        init_alpha: 1.0,
        psis_resample: false,
        ..Default::default()
    };
    let offset = pathfinder(&OffsetCauchy(2e13), &config, None).unwrap();
    assert_eq!(offset.pareto_k_tail, rustmc_core::psis::TailFit::Fitted);
    let k = offset.pareto_k.unwrap();
    assert!(k > offset.pareto_k_threshold(), "k-hat {k}");
    // The same run without the constant agrees on the verdict.
    let plain = pathfinder(&OffsetCauchy(0.0), &config, None).unwrap();
    assert!(plain.pareto_k.unwrap() > plain.pareto_k_threshold());
}

/// A standard Cauchy with almost no mass above 4: the log density there
/// drops by up to 1e18.
struct CauchyWithACliff;

impl LogDensity for CauchyWithACliff {
    fn dimension(&self) -> usize {
        1
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        let x = q[0];
        let s = 1.0 / (1.0 + (-100.0 * (x - 4.0)).exp());
        g[0] = -2.0 * x / (1.0 + x * x) - 1e18 * 100.0 * s * (1.0 - s);
        Ok(-(1.0 + x * x).ln() - 1e18 * s)
    }
}

#[test]
fn draws_far_below_the_tail_do_not_hide_it() {
    // Draws above 4 have log p near -1e18. Their ratios are nowhere near the
    // tail, but they used to set the rounding allowance (64 epsilons of the
    // largest |log p| anywhere), which then swallowed the heavy left tail.
    let result = pathfinder(
        &CauchyWithACliff,
        &PathfinderConfig {
            seed: 2,
            psis_resample: false,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(result.pareto_k_tail, rustmc_core::psis::TailFit::Fitted);
    let k = result.pareto_k.unwrap();
    assert!(k > result.pareto_k_threshold(), "k-hat {k}");
}

/// A standard normal restricted to `x > -1` (a log density of `-inf` below).
struct TruncatedNormal;

impl LogDensity for TruncatedNormal {
    fn dimension(&self) -> usize {
        1
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        g[0] = -q[0];
        Ok(if q[0] > -1.0 {
            -0.5 * q[0] * q[0]
        } else {
            f64::NEG_INFINITY
        })
    }
}

#[test]
fn draws_outside_the_support_are_left_out_without_resampling() {
    // One path, whose normal spills over the boundary at -1: those draws have
    // weight zero and are not posterior draws, so they must not be returned
    // or averaged. They used to be, putting the mean at -0.06.
    let result = pathfinder(
        &TruncatedNormal,
        &PathfinderConfig {
            num_paths: 1,
            num_elbo_draws: 1,
            seed: 1,
            ..Default::default()
        },
        Some(vec![vec![1.0]]),
    )
    .unwrap();
    assert!(!result.resampled);
    let outside = result.paths[0].draws_outside_support;
    assert!(outside > 0);
    assert_eq!(result.draws.len() + outside, 1000);
    assert_eq!(result.pooled_draws, 1000);
    assert!(result.draws.iter().all(|d| d[0] > -1.0));
    assert!(result.log_density.iter().all(|v| v.is_finite()));
    assert_eq!(result.log_approx_density.len(), result.draws.len());
    assert_eq!(result.draw_path.len(), result.draws.len());
    // The truncated normal's mean is phi(1) / (1 - Phi(-1)) = 0.2876; its sd
    // is 0.79, so 800 draws put the mean within about 0.03 of it.
    let mean = result.mean()[0];
    assert!((mean - 0.2876).abs() < 0.12, "mean {mean}");
}

/// A unit normal centered at 1e16, where doubles are 2 apart.
struct FarNormal;

impl LogDensity for FarNormal {
    fn dimension(&self) -> usize {
        1
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        g[0] = -(q[0] - 1e16);
        Ok(-0.5 * (q[0] - 1e16).powi(2))
    }
}

#[test]
fn a_stored_point_has_one_log_q_and_is_counted_once() {
    // Near 1e16 many normal draws round to the same double. Each stored
    // point must get one log q (the importance ratio of that point), and
    // distinct_draws must count points, not draws: it used to report 1000
    // distinct draws for 5 points, and 661 log q values for one point.
    let result = pathfinder(
        &FarNormal,
        &PathfinderConfig {
            num_paths: 1,
            init_alpha: 1.0,
            seed: 1,
            ..Default::default()
        },
        Some(vec![vec![1e16 - 100.0]]),
    )
    .unwrap();
    let mut by_point: HashMap<u64, std::collections::HashSet<u64>> = HashMap::new();
    for (draw, log_q) in result.draws.iter().zip(&result.log_approx_density) {
        by_point
            .entry(draw[0].to_bits())
            .or_default()
            .insert(log_q.to_bits());
    }
    assert!(by_point.len() < result.draws.len());
    assert_eq!(result.distinct_draws, by_point.len());
    assert!(by_point.values().all(|values| values.len() == 1));
}

#[test]
fn a_non_finite_supplied_start_fails_only_its_path() {
    let target = DiagonalGaussian::spread(2);
    let result = pathfinder(
        &target,
        &PathfinderConfig {
            num_paths: 2,
            ..Default::default()
        },
        Some(vec![vec![f64::NAN, 0.0], vec![0.5, 0.5]]),
    )
    .unwrap();
    assert_eq!(result.successful_paths(), 1);
    let failed = &result.paths[0];
    assert!(
        failed.error.as_deref().unwrap().contains("supplied init"),
        "{:?}",
        failed.error
    );
    assert!(result.draw_path.iter().all(|&p| p == 1));
}

#[test]
fn a_target_error_names_the_lowest_failing_path() {
    // Every path fails with a target error at once; which one is reported
    // must not depend on which thread got there first.
    struct Broken;
    impl LogDensity for Broken {
        fn dimension(&self) -> usize {
            2
        }
        fn log_density_gradient(&self, q: &[f64], _: &mut [f64]) -> Result<f64, String> {
            Err(format!("backend unavailable at {}", q[0]))
        }
    }
    for _ in 0..20 {
        let error = pathfinder(
            &Broken,
            &PathfinderConfig {
                num_paths: 8,
                num_threads: 4,
                ..Default::default()
            },
            None,
        )
        .unwrap_err();
        assert!(error.starts_with("path 0: backend unavailable"), "{error}");
    }
}

#[test]
fn an_init_alpha_no_line_search_can_take_is_refused() {
    // Below the line search's 1e-12 step limit, no trial is ever made
    // and every path used to fail with line_search_failed.
    let error = pathfinder(
        &DiagonalGaussian::spread(2),
        &PathfinderConfig {
            init_alpha: 1e-13,
            ..Default::default()
        },
        None,
    )
    .unwrap_err();
    assert!(
        error.contains("init_alpha must be finite and >= 1e-12"),
        "{error}"
    );
}

#[test]
fn an_impossible_dimension_is_an_error_before_any_names_are_built() {
    // The default parameter names are one string per dimension; they used
    // to be built before the size check, and this panicked.
    struct Huge;
    impl LogDensity for Huge {
        fn dimension(&self) -> usize {
            usize::MAX
        }
        fn log_density_gradient(&self, _: &[f64], _: &mut [f64]) -> Result<f64, String> {
            unreachable!("never evaluated")
        }
    }
    let error = pathfinder(&Huge, &PathfinderConfig::default(), None).unwrap_err();
    assert!(error.contains("safety limit"), "{error}");
}

#[test]
fn summaries_of_identical_draws_far_from_the_origin_are_exact() {
    // 1000 copies of 1e19 used to sum with rounding, so the mean missed the
    // point and the variance of identical draws came out near 7.7e10.
    let result = PathfinderResult {
        param_names: vec!["x".into()],
        draws: vec![vec![1e19]; 1000],
        log_density: vec![0.0; 1000],
        log_approx_density: vec![0.0; 1000],
        draw_path: vec![0; 1000],
        pareto_k: None,
        pareto_k_tail: rustmc_core::psis::TailFit::NoTail,
        pooled_draws: 1000,
        resampled: false,
        distinct_draws: 1,
        paths: Vec::new(),
    };
    assert_eq!(result.mean(), vec![1e19]);
    assert_eq!(result.covariance(), vec![0.0]);
}
