//! Models written with `rustmc_core::modeling`, fitted end to end by NUTS at
//! the shipped defaults through `modeling::fit`, and held to the exactness
//! gate on their constrained draws (see `modeling_support` for the gate).
//! Every transform appears in at least one model whose posterior moments are
//! known exactly or by high-precision quadrature. Each test's seed is the
//! first one tried for it.
//!
//! ```text
//! cargo test --release -p rustmc_core --test modeling_exactness -- --nocapture
//! ```
#[path = "modeling_support/mod.rs"]
mod modeling_support;

use modeling_support::*;
use rustmc_core::modeling::{self, NativeTarget};
use rustmc_core::target::sample_target;

fn gate(outcome: Outcome) {
    println!("{}", outcome.report());
    outcome.assert_passed();
}

#[test]
fn real_and_positive_recover_the_normal_inverse_gamma_posterior() {
    gate(conjugate_normal(default_config(3101)));
}

#[test]
fn simplex_recovers_the_dirichlet_multinomial_posterior() {
    gate(dirichlet_multinomial(default_config(3102)));
}

#[test]
fn cholesky_corr_recovers_the_lkj_marginal_of_each_correlation() {
    gate(lkj(default_config(3103), 4, 2.0));
    gate(lkj(default_config(3104), 3, 0.8));
}

/// Run at target acceptance 0.9 rather than the default 0.8, a change made
/// after the first run. At 0.8 seed 3105 had 2 divergent transitions (and
/// moment errors within 1.6 MCSE). The log gaps `y_i = ln(x_i - x_(i-1))` of
/// Gaussian order statistics have a doubly exponential right tail whose
/// curvature grows like `e^(2 y)`, and a hand-written density of the same
/// target with an exact gradient diverged as often (40 divergences over seeds
/// 3105 to 3124, against 25 for this model), so the divergences belong to
/// the target, not the transform. At 0.9 the same twenty seeds had 1.
#[test]
fn ordered_recovers_the_order_statistics_of_normals() {
    let config = rustmc_core::sampler::SamplerConfig {
        target_accept: 0.9,
        ..default_config(3105)
    };
    gate(ordered_normals(config, 5));
}

#[test]
fn positive_ordered_recovers_the_order_statistics_of_exponentials() {
    gate(ordered_exponentials(default_config(3106), 4));
}

#[test]
fn bounded_lower_upper_and_vector_bounds_recover_exact_moments() {
    gate(bounds(default_config(3107)));
}

#[test]
fn unit_vector_recovers_von_mises_fisher_moments() {
    gate(von_mises_fisher(default_config(3108)));
}

#[test]
fn cov_matrix_and_cholesky_cov_recover_wishart_moments() {
    gate(wishart_cov(default_config(3109)));
    gate(wishart_cholesky(default_config(3110)));
}

/// The quadrature behind the ordered test, against the closed forms for
/// three normals: `E X_(3) = 3 / (2 sqrt(pi))`, `E X_(3)^2 = 1 + sqrt(3) /
/// (2 pi)`, `E X_(2)^2 = 1 - sqrt(3) / pi`.
#[test]
fn order_statistic_quadrature_matches_closed_forms() {
    let pi = std::f64::consts::PI;
    let cases = [
        (3, 3, 1, 3.0 / (2.0 * pi.sqrt())),
        (3, 1, 1, -3.0 / (2.0 * pi.sqrt())),
        (3, 2, 1, 0.0),
        (3, 3, 2, 1.0 + 3f64.sqrt() / (2.0 * pi)),
        (3, 2, 2, 1.0 - 3f64.sqrt() / pi),
        (1, 1, 2, 1.0),
    ];
    for (n, k, power, exact) in cases {
        let value = normal_order_statistic_moment(n, k, power);
        assert!(
            (value - exact).abs() < 1e-12,
            "n {n}, k {k}, power {power}: {value} against {exact}"
        );
    }
}

/// Chains run in parallel on a thread pool give the same draws, bit for
/// bit, as the same chains run one after another: each chain has its own
/// random stream, and although successive gradients of one chain may run
/// on different tapes from the pool, a tape is cleared before every
/// evaluation, so which one is used does not change the result.
#[test]
fn parallel_chains_give_the_draws_of_serial_ones() {
    let serial = modeling::fit(DirichletMultinomial::example(), default_config(3111)).unwrap();
    let parallel = modeling::fit(
        DirichletMultinomial::example(),
        rustmc_core::sampler::SamplerConfig {
            num_threads: 4,
            ..default_config(3111)
        },
    )
    .unwrap();
    assert_eq!(serial.result.samples, parallel.result.samples);
    assert_eq!(
        serial.get("theta").unwrap().draws,
        parallel.get("theta").unwrap().draws
    );
    let other = modeling::fit(DirichletMultinomial::example(), default_config(3112)).unwrap();
    assert_ne!(serial.result.samples, other.result.samples);
}

/// `fit` is `sample_target` on a `NativeTarget` followed by
/// `NativeFit::new`, and the constrained draws are the transform of the raw
/// ones.
#[test]
fn fit_matches_sampling_the_target_directly() {
    let model = ConjugateNormal::example();
    let fit = modeling::fit(&model, default_config(3113)).unwrap();
    let target = NativeTarget::new(&model).unwrap();
    let raw = sample_target(&target, default_config(3113), None).unwrap();
    assert_eq!(raw.samples, fit.result.samples);
    assert_eq!(fit.result.param_names, ["mu", "sigma"]);
    let sigma = fit.get("sigma").unwrap();
    for (chain, draws) in raw.samples.iter().enumerate() {
        for (d, q) in draws.iter().enumerate() {
            assert_eq!(sigma.draws[chain][d][0], q[1].exp());
            assert_eq!(fit.get("mu").unwrap().draws[chain][d][0], q[0]);
        }
    }
    let report = fit.diagnostics();
    assert_eq!(
        report
            .params
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>(),
        ["mu", "sigma"]
    );
    assert!(fit.warnings().is_empty(), "{:?}", fit.warnings());
}

/// Elements a transform fixes are left out of the constrained summary, and
/// matrix elements are named `name[i,j]`.
#[test]
fn diagnostics_name_matrix_elements_and_skip_fixed_ones() {
    let fit = modeling::fit(
        Lkj { k: 3, eta: 2.0 },
        rustmc_core::sampler::SamplerConfig {
            num_draws: 100,
            num_warmup: 100,
            ..default_config(3114)
        },
    )
    .unwrap();
    let names: Vec<String> = fit
        .diagnostics()
        .params
        .into_iter()
        .map(|p| p.name)
        .collect();
    assert_eq!(names, ["L[1,0]", "L[1,1]", "L[2,0]", "L[2,1]", "L[2,2]"]);
    assert_eq!(fit.result.param_names, ["L[0]", "L[1]", "L[2]"]);
    assert_eq!(fit.get("L").unwrap().element_names().len(), 9);

    // A covariance matrix reports its lower triangle only: the entries above
    // the diagonal repeat those below.
    let fit = modeling::fit(
        WishartCov,
        rustmc_core::sampler::SamplerConfig {
            num_draws: 100,
            num_warmup: 100,
            ..default_config(3115)
        },
    )
    .unwrap();
    let names: Vec<String> = fit
        .diagnostics()
        .params
        .into_iter()
        .map(|p| p.name)
        .collect();
    assert_eq!(
        names,
        ["S[0,0]", "S[1,0]", "S[1,1]", "S[2,0]", "S[2,1]", "S[2,2]"]
    );
}

/// Chains started at chosen constrained values: `unconstrain` gives the
/// positions, `sample_target` runs from them, and `NativeFit::new` maps the
/// result back. A result from a model with other coordinate names is
/// refused.
#[test]
fn explicit_starting_points_go_through_unconstrain() {
    use rustmc_core::modeling::{Constrained, ConstrainedParam, NativeFit};
    let target = NativeTarget::new(ConjugateNormal::example()).unwrap();
    let start = Constrained {
        params: vec![
            ConstrainedParam {
                name: "mu".into(),
                shape: vec![],
                values: vec![2.0],
            },
            ConstrainedParam {
                name: "sigma".into(),
                shape: vec![],
                values: vec![0.8],
            },
        ],
    };
    let position = target.unconstrain(&start).unwrap();
    assert_eq!(position, [2.0, 0.8f64.ln()]);
    let config = rustmc_core::sampler::SamplerConfig {
        num_draws: 50,
        num_warmup: 50,
        ..default_config(3116)
    };
    let result = sample_target(&target, config, Some(vec![position; 4])).unwrap();
    let fit = NativeFit::new(&target, result.clone()).unwrap();
    assert!(fit
        .get("sigma")
        .unwrap()
        .draws
        .iter()
        .flatten()
        .all(|d| d[0] > 0.0));
    let other = NativeTarget::new(DirichletMultinomial::example()).unwrap();
    let error = NativeFit::new(&other, result).unwrap_err();
    assert!(error.contains("parameter names"), "{error}");
}

/// `fit` runs whichever sampler the config names; with HMC the constrained
/// draws and the warnings come out the same way.
#[test]
fn fit_runs_hmc_too() {
    let fit = modeling::fit(
        DirichletMultinomial::example(),
        rustmc_core::sampler::SamplerConfig {
            sampler: rustmc_core::sampler::SamplerType::Hmc,
            num_draws: 200,
            num_warmup: 200,
            ..default_config(3117)
        },
    )
    .unwrap();
    assert_eq!(fit.result.max_tree_depth, None);
    for draw in fit.get("theta").unwrap().draws.iter().flatten() {
        assert!((draw.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
    assert_eq!(fit.diagnostics().params.len(), 4);
    let _ = fit.warnings();
}

type Case = (
    &'static str,
    fn(rustmc_core::sampler::SamplerConfig) -> Outcome,
);

/// Every case above over twenty more seeds, printing each fit's report, the
/// number of fits that failed, and each moment's standardized errors
/// averaged over the seeds. Were the errors independent standard normals,
/// each average would have standard deviation `1 / sqrt(20) = 0.22`, so a
/// transform with a small bias the single-seed gate passes shows up here as
/// an average far from 0. The ordered-normals case keeps its target
/// acceptance of 0.9.
///
/// ```text
/// cargo test --release -p rustmc_core --test modeling_exactness -- --ignored --nocapture
/// ```
#[test]
#[ignore = "measurement: two hundred fits; run by hand"]
fn the_modeling_gate_over_twenty_seeds_per_case() {
    let cases: [Case; 10] = [
        ("conjugate normal", conjugate_normal),
        ("dirichlet", dirichlet_multinomial),
        ("lkj 4, 2", |c| lkj(c, 4, 2.0)),
        ("lkj 3, 0.8", |c| lkj(c, 3, 0.8)),
        ("ordered normals", |c| {
            let config = rustmc_core::sampler::SamplerConfig {
                target_accept: 0.9,
                ..c
            };
            ordered_normals(config, 5)
        }),
        ("ordered exponentials", |c| ordered_exponentials(c, 4)),
        ("bounds", bounds),
        ("von Mises-Fisher", von_mises_fisher),
        ("wishart cov_matrix", wishart_cov),
        ("wishart cholesky_cov", wishart_cholesky),
    ];
    let mut total_failed = 0;
    for (name, case) in cases {
        let mut failed = 0;
        let mut sums: Vec<(String, f64, f64)> = Vec::new();
        for seed in 20_000..20_020 {
            let outcome = case(default_config(seed));
            println!("{}", outcome.report());
            failed += usize::from(!outcome.passed());
            if sums.is_empty() {
                sums = outcome
                    .rows
                    .iter()
                    .map(|r| (r.label.clone(), 0.0, 0.0))
                    .collect();
            }
            for (sum, row) in sums.iter_mut().zip(&outcome.rows) {
                sum.1 += row.mean_z / 20.0;
                sum.2 += row.variance_z / 20.0;
            }
        }
        println!("{name}: {failed} of 20 fits failed");
        for (label, mean_z, variance_z) in &sums {
            println!(
                "    {label:<24} average mean error {mean_z:+.2} MCSE, average variance error \
                 {variance_z:+.2} MCSE"
            );
        }
        total_failed += failed;
    }
    println!("{total_failed} of 200 fits failed");
    assert!(total_failed <= 10, "{total_failed} of 200 fits failed");
}
