//! Every Gaussian state-space sampler must mix its variances.
//!
//! Drawing a variance given a sampled state path mixes slowly, because each
//! nearly determines the other. The samplers that did so, up to 0.16.0, fail
//! every test here: fitted to these series, the worst R-hat of a case was 1.013
//! to 1.526 and its smallest bulk ESS 7 to 258 out of 4000 draws. The samplers
//! now integrate the states out, and one that stops doing so fails again.
//!
//! The thresholds are Vehtari et al. (2021)'s: an R-hat below 1.01 is their
//! target, and 1.02 leaves room for its sampling noise over this many checks;
//! 400 is their minimum bulk and tail ESS, 100 per chain.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal, StudentT};
use rustmc_core::bayesian_forecast::{fit_bayesian_local_level, BayesianLocalLevelConfig};
use rustmc_core::bayesian_regression::{
    fit_regression, GaussianCoefficientPrior, RegressionConfig,
};
use rustmc_core::bayesian_seasonal::{
    fit_bayesian_seasonal_local_level, BayesianSeasonalLocalLevelConfig, ObservationNoise,
};
use rustmc_core::bayesian_trend::BayesianLocalLinearTrendConfig;
use rustmc_core::diagnostics::DiagnosticsReport;
use rustmc_core::forecast_common::InverseGammaPrior;
use rustmc_core::hurdle::{fit_hurdle_lognormal, HurdleLogNormalConfig};
use rustmc_core::structural::{
    fit, Component, SamplingConfig, StructuralConfig, VarianceParameter,
};

const CHAINS: usize = 4;
const WARMUP: usize = 500;
const DRAWS: usize = 1000;
const STEPS: usize = 200;
const FIRST: InverseGammaPrior = InverseGammaPrior {
    shape: 2.0,
    scale: 0.01,
};
const SECOND: InverseGammaPrior = InverseGammaPrior {
    shape: 2.0,
    scale: 0.001,
};
const NOISE: InverseGammaPrior = InverseGammaPrior {
    shape: 2.0,
    scale: 0.1,
};

/// First state variance, second state variance and observation variance.
const REGIMES: [(&str, [f64; 3]); 2] = [
    ("balanced", [0.05, 0.005, 0.3]),
    ("low signal-to-noise", [0.005, 0.0005, 1.0]),
];

fn noise(sd: f64, rng: &mut ChaCha8Rng) -> f64 {
    let z: f64 = StandardNormal.sample(rng);
    z * sd
}

fn level(variances: [f64; 3], rng: &mut ChaCha8Rng) -> Vec<f64> {
    let [state, _, error] = variances.map(f64::sqrt);
    let mut level = 0.0;
    (0..STEPS)
        .map(|_| {
            level += noise(state, rng);
            level + noise(error, rng)
        })
        .collect()
}

fn trend(variances: [f64; 3], damping: f64, rng: &mut ChaCha8Rng) -> Vec<f64> {
    let [level_sd, slope_sd, error] = variances.map(f64::sqrt);
    let (mut level, mut slope) = (0.0, 0.02);
    (0..STEPS)
        .map(|_| {
            level += damping * slope + noise(level_sd, rng);
            slope = damping * slope + noise(slope_sd, rng);
            level + noise(error, rng)
        })
        .collect()
}

fn seasonal(variances: [f64; 3], rng: &mut ChaCha8Rng) -> Vec<f64> {
    let [level_sd, seasonal_sd, error] = variances.map(f64::sqrt);
    let (mut level, mut effects) = (0.0, [0.5, -0.2, -0.4]);
    (0..STEPS)
        .map(|_| {
            level += noise(level_sd, rng);
            let new = -effects.iter().sum::<f64>() + noise(seasonal_sd, rng);
            effects = [new, effects[0], effects[1]];
            level + new + noise(error, rng)
        })
        .collect()
}

/// A level plus one harmonic of period 12.
fn harmonic(variances: [f64; 3], rng: &mut ChaCha8Rng) -> Vec<f64> {
    let [level_sd, harmonic_sd, error] = variances.map(f64::sqrt);
    let (sine, cosine) = (std::f64::consts::TAU / 12.0).sin_cos();
    let (mut level, mut a, mut b) = (0.0, 0.5, -0.2);
    (0..STEPS)
        .map(|_| {
            level += noise(level_sd, rng);
            (a, b) = (cosine * a + sine * b, cosine * b - sine * a);
            a += noise(harmonic_sd, rng);
            b += noise(harmonic_sd, rng);
            level + a + noise(error, rng)
        })
        .collect()
}

fn design() -> Vec<Vec<f64>> {
    (0..STEPS).map(|t| vec![(t as f64 * 0.37).sin()]).collect()
}

/// A level plus a coefficient on `design` that follows a random walk.
fn drifting_coefficient(variances: [f64; 3], rng: &mut ChaCha8Rng) -> Vec<f64> {
    let [level_sd, coefficient_sd, error] = variances.map(f64::sqrt);
    let (mut level, mut coefficient) = (0.0, 0.5);
    design()
        .iter()
        .map(|row| {
            level += noise(level_sd, rng);
            coefficient += noise(coefficient_sd, rng);
            level + coefficient * row[0] + noise(error, rng)
        })
        .collect()
}

fn check(name: &str, regime: &str, report: &DiagnosticsReport, variances: usize) -> Vec<String> {
    let mut failures = Vec::new();
    let checked: Vec<_> = report.params.iter().take(variances).collect();
    assert!(
        checked.len() == variances
            && checked
                .iter()
                .all(|p| p.name.contains("variance") || p.name.contains("innovation")),
        "the report must list {variances} variances first"
    );
    for p in checked {
        // Shown with --nocapture.
        println!(
            "{name}, {regime}: {} R-hat {:.3}, bulk ESS {:.0}, tail ESS {:.0}",
            p.name, p.r_hat, p.ess_bulk, p.ess_tail
        );
        let mixes = p.r_hat < 1.02 && p.ess_bulk >= 400.0 && p.ess_tail >= 400.0;
        if !mixes {
            failures.push(format!(
                "{name}, {regime}: {} has R-hat {:.3}, bulk ESS {:.0}, tail ESS {:.0}",
                p.name, p.r_hat, p.ess_bulk, p.ess_tail
            ));
        }
    }
    failures
}

/// Run `case` in every regime and fail with every variance that mixes badly.
fn every_regime(
    name: &str,
    seed: u64,
    case: impl Fn([f64; 3], &mut ChaCha8Rng) -> (DiagnosticsReport, usize),
) {
    let failures: Vec<String> = REGIMES
        .iter()
        .flat_map(|&(regime, variances)| {
            let (report, count) = case(variances, &mut ChaCha8Rng::seed_from_u64(seed));
            check(name, regime, &report, count)
        })
        .collect();
    assert!(failures.is_empty(), "{failures:#?}");
}

fn local_level_config(first: f64) -> BayesianLocalLevelConfig {
    BayesianLocalLevelConfig {
        initial_mean: first,
        initial_variance: 10.0,
        process_variance_prior: FIRST,
        observation_variance_prior: NOISE,
        num_chains: CHAINS,
        num_warmup: WARMUP,
        num_draws: DRAWS,
        thinning: 1,
        seed: 11,
    }
}

fn seasonal_config(first: f64) -> BayesianSeasonalLocalLevelConfig {
    BayesianSeasonalLocalLevelConfig {
        period: 4,
        initial_level: first,
        initial_seasonal_effects: vec![0.0; 4],
        initial_level_variance: 10.0,
        initial_seasonal_variance: 1.0,
        level_variance_prior: FIRST,
        seasonal_variance_prior: SECOND,
        observation_variance_prior: NOISE,
        observation_noise: ObservationNoise::Iid,
        num_chains: CHAINS,
        num_warmup: WARMUP,
        num_draws: DRAWS,
        thinning: 1,
        seed: 12,
    }
}

fn coefficient_prior() -> GaussianCoefficientPrior {
    GaussianCoefficientPrior::new(vec![0.0], vec![1.0]).unwrap()
}

fn inferred(prior: InverseGammaPrior) -> VarianceParameter {
    VarianceParameter::InverseGamma {
        shape: prior.shape,
        scale: prior.scale,
    }
}

/// Fit a structural model; its report lists the variances first.
fn structural(
    y: &[f64],
    components: Vec<Component>,
    student_df: Option<f64>,
    design: Option<&[Vec<f64>]>,
) -> (DiagnosticsReport, usize) {
    let config = StructuralConfig {
        components,
        observation_variance: inferred(NOISE),
        student_df,
    };
    let variances = config.dimension() + 1;
    let sampling = SamplingConfig {
        chains: CHAINS,
        draws: DRAWS,
        warmup: WARMUP,
        thinning: 1,
        seed: 13,
        store_states: false,
    };
    let posterior = fit(y, design, &config, &sampling).unwrap();
    (posterior.diagnostics(), variances)
}

fn level_component(first: f64) -> Component {
    Component::level("level".into(), inferred(FIRST), first, 10.0)
}

fn trend_component(first: f64, damping: f64) -> Component {
    Component::trend(
        "trend".into(),
        damping,
        inferred(FIRST),
        inferred(SECOND),
        vec![first, 0.0],
        vec![10.0, 0.0, 0.0, 1.0],
    )
    .unwrap()
}

#[test]
fn local_level() {
    every_regime("local level", 1, |v, rng| {
        let y = level(v, rng);
        let posterior = fit_bayesian_local_level(&y, &local_level_config(y[0])).unwrap();
        (posterior.diagnostics(), 2)
    });
}

#[test]
fn local_level_with_a_covariate() {
    every_regime("local level with exog", 2, |v, rng| {
        let y = level(v, rng);
        let config =
            RegressionConfig::from_local_level(&local_level_config(y[0]), coefficient_prior())
                .unwrap();
        (
            fit_regression(&y, &design(), &config)
                .unwrap()
                .diagnostics(),
            2,
        )
    });
}

#[test]
fn local_linear_trend_with_a_covariate() {
    every_regime("trend with exog", 3, |v, rng| {
        let y = trend(v, 1.0, rng);
        let config = BayesianLocalLinearTrendConfig {
            initial_mean: [y[0], 0.0],
            initial_covariance: [10.0, 0.0, 0.0, 1.0],
            level_variance_prior: FIRST,
            slope_variance_prior: SECOND,
            observation_variance_prior: NOISE,
            num_chains: CHAINS,
            num_warmup: WARMUP,
            num_draws: DRAWS,
            thinning: 1,
            seed: 14,
        };
        let config = RegressionConfig::from_trend(&config, coefficient_prior()).unwrap();
        (
            fit_regression(&y, &design(), &config)
                .unwrap()
                .diagnostics(),
            3,
        )
    });
}

#[test]
fn seasonal_local_level() {
    every_regime("seasonal", 4, |v, rng| {
        let y = seasonal(v, rng);
        let posterior = fit_bayesian_seasonal_local_level(&y, &seasonal_config(y[0])).unwrap();
        (posterior.diagnostics(), 3)
    });
}

#[test]
fn seasonal_local_level_with_a_covariate() {
    every_regime("seasonal with exog", 5, |v, rng| {
        let y = seasonal(v, rng);
        let config =
            RegressionConfig::from_seasonal(&seasonal_config(y[0]), coefficient_prior()).unwrap();
        (
            fit_regression(&y, &design(), &config)
                .unwrap()
                .diagnostics(),
            3,
        )
    });
}

#[test]
fn hurdle_severity() {
    every_regime("hurdle", 6, |v, rng| {
        let y: Vec<f64> = level(v, rng)
            .into_iter()
            .map(|x| if rng.gen::<f64>() < 0.3 { 0.0 } else { x.exp() })
            .collect();
        let config = HurdleLogNormalConfig {
            occurrence_alpha: 1.0,
            occurrence_beta: 1.0,
            initial_log_level: 0.0,
            initial_variance: 10.0,
            process_variance_prior: FIRST,
            observation_variance_prior: NOISE,
            process_variance_upper: 1.0,
            observation_variance_upper: 4.0,
            num_chains: CHAINS,
            num_draws: DRAWS,
            num_warmup: WARMUP,
            thinning: 1,
            seed: 15,
        };
        // The payment probability comes first, then the two variances.
        (fit_hurdle_lognormal(&y, &config).unwrap().diagnostics(), 3)
    });
}

#[test]
fn structural_level() {
    every_regime("structural level", 7, |v, rng| {
        let y = level(v, rng);
        structural(&y, vec![level_component(y[0])], None, None)
    });
}

#[test]
fn structural_trends() {
    for damping in [1.0, 0.9, 0.5] {
        every_regime(
            &format!("structural trend, damping {damping}"),
            8,
            |v, rng| {
                let y = trend(v, damping, rng);
                structural(&y, vec![trend_component(y[0], damping)], None, None)
            },
        );
    }
}

#[test]
fn structural_trend_with_student_errors() {
    every_regime("Student-t trend", 9, |v, rng| {
        let scale = v[2].sqrt();
        let errors = StudentT::new(5.0).unwrap();
        let y: Vec<f64> = trend([v[0], v[1], 0.0], 1.0, rng)
            .into_iter()
            .map(|x| {
                let error: f64 = errors.sample(rng);
                x + scale * error
            })
            .collect();
        structural(&y, vec![trend_component(y[0], 1.0)], Some(5.0), None)
    });
}

#[test]
fn structural_harmonic() {
    every_regime("harmonic", 10, |v, rng| {
        let y = harmonic(v, rng);
        let season = Component::seasonal("season".into(), 12.0, 1, inferred(SECOND), 1.0).unwrap();
        structural(&y, vec![level_component(y[0]), season], None, None)
    });
}

#[test]
fn structural_drifting_coefficient() {
    every_regime("drifting coefficient", 11, |v, rng| {
        let y = drifting_coefficient(v, rng);
        let x = Component::regression("x".into(), vec![0.0], vec![1.0], vec![inferred(SECOND)]);
        structural(&y, vec![level_component(y[0]), x], None, Some(&design()))
    });
}
