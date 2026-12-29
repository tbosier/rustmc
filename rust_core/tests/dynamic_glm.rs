use rustmc_core::diagnostics::WarningStatus;
use rustmc_core::dynamic_glm::*;

/// Saved by rustmc 0.16.0 from PyPI: a Poisson fit with exposure and a
/// Gaussian fit. Version 1 does not say whether a fit had exposure.
const V1_EXPOSURE: &str = include_str!("fixtures/dynamic_glm_v1_exposure.json");
const V1_GAUSSIAN: &str = include_str!("fixtures/dynamic_glm_v1_gaussian.json");

fn cfg(family: Family) -> DynamicGlmConfig {
    DynamicGlmConfig {
        family,
        chains: 2,
        draws: 2500,
        warmup: 500,
        process_sd: 0.,
        group_sd: 0.,
        ..Default::default()
    }
}
fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}
fn variance(x: &[f64]) -> f64 {
    let m = mean(x);
    x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / x.len() as f64
}

#[test]
fn poisson_intercept_matches_independent_grid_posterior_with_exposure() {
    let config = cfg(Family::Poisson);
    let y = vec![vec![0., 1., 4., f64::NAN, 2.]];
    let exposure = vec![vec![0., 0.5, 2., 100., 1.]];
    let fit = fit_dynamic_glm(&y, None, Some(&exposure), &config).unwrap();
    let values: Vec<_> = fit
        .chains
        .iter()
        .flatten()
        .map(|d| d.coefficients[0][0][0])
        .collect();
    let mut norm = 0.;
    let mut first = 0.;
    let mut second = 0.;
    for i in 0..20001 {
        let b = -8. + i as f64 * 0.0008;
        let weight = (-0.5 * b * b + 7. * b - 3.5 * b.exp()).exp();
        norm += weight;
        first += weight * b;
        second += weight * b * b;
    }
    let reference = first / norm;
    assert!((mean(&values) - reference).abs() < 0.04);
    assert!((variance(&values) - (second / norm - reference * reference)).abs() < 0.025);
    assert_eq!(fit.observed_count, 4);
    assert!(fit.likelihood_evaluations.iter().all(|n| *n > config.draws));
    let forecast = fit
        .forecast(2, None, Some(&vec![vec![0., 1.]]), 88)
        .unwrap();
    assert!(forecast
        .observation_paths
        .iter()
        .flatten()
        .all(|d| d[0][0] == 0.));
}

#[test]
fn gaussian_sparse_group_shrinks_and_joint_draws_match_analytic_covariance() {
    let mut config = cfg(Family::Gaussian);
    config.group_sd = 0.4;
    config.draws = 7000;
    let y = vec![vec![2., 2., 2., 2.], vec![f64::NAN; 4]];
    let fit = fit_dynamic_glm(&y, None, None, &config).unwrap();
    let dense: Vec<_> = fit
        .chains
        .iter()
        .flatten()
        .map(|d| d.coefficients[0][0][0])
        .collect();
    let sparse: Vec<_> = fit
        .chains
        .iter()
        .flatten()
        .map(|d| d.coefficients[0][1][0])
        .collect();
    // Prior Var(beta_g)=1.16, Cov(beta_0,beta_1)=1; observed mean variance .25.
    let expected_dense = 2. * 1.16 / 1.41;
    let expected_sparse = 2. / 1.41;
    assert!((mean(&dense) - expected_dense).abs() < 0.06);
    assert!((mean(&sparse) - expected_sparse).abs() < 0.06);
    let covariance = dense
        .iter()
        .zip(&sparse)
        .map(|(a, b)| (a - mean(&dense)) * (b - mean(&sparse)))
        .sum::<f64>()
        / dense.len() as f64;
    assert!(
        (covariance - (1. - 1.16 / 1.41)).abs() < 0.05,
        "{covariance}"
    );
    let f = fit.forecast(1, None, None, 8).unwrap();
    let a: Vec<_> = f.mean_paths.iter().flatten().map(|d| d[0][0]).collect();
    let b: Vec<_> = f.mean_paths.iter().flatten().map(|d| d[1][0]).collect();
    let total: Vec<_> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
    assert!(variance(&total) > variance(&a) + variance(&b) + 0.2);
}

fn known_posterior(family: Family, draws: usize) -> DynamicGlmPosterior {
    let mut config = cfg(family);
    config.chains = 1;
    config.draws = draws;
    config.observation_sd = 0.6;
    config.dispersion = 2.;
    let components = if family == Family::HurdleLogNormal {
        2
    } else {
        1
    };
    let population_coefficients = (0..components)
        .map(|c| {
            vec![if c == 0 {
                2f64.ln()
            } else {
                (0.3f64 / 0.7).ln()
            }]
        })
        .collect::<Vec<_>>();
    let draw = DynamicGlmDraw {
        coefficients: population_coefficients
            .iter()
            .map(|b| vec![b.clone(), b.clone()])
            .collect(),
        population_coefficients,
        states: vec![vec![vec![0.], vec![0.]]; components],
    };
    DynamicGlmPosterior {
        config,
        chains: vec![vec![draw; draws]],
        groups: 2,
        time_count: 1,
        features: 0,
        likelihood_evaluations: vec![0],
        observed_count: 0,
        fitted_with_exposure: Some(false),
        exog_columns: None,
        steps: None,
    }
}

#[test]
fn nb_predictive_mean_overdispersion_and_tail_match_reference() {
    let p = known_posterior(Family::NegativeBinomial, 60000);
    let f = p.forecast(1, None, None, 401).unwrap();
    let samples: Vec<_> = f.observation_paths[0].iter().map(|d| d[0][0]).collect();
    assert!((mean(&samples) - 2.).abs() < 0.04);
    assert!((variance(&samples) - 4.).abs() < 0.15);
    // NB(r=2,p=.5): P(Y>=6)=sum_{k>=6}(k+1)/2^(k+2)=.0625.
    let tail = samples.iter().filter(|x| **x >= 6.).count() as f64 / samples.len() as f64;
    assert!((tail - 0.0625).abs() < 0.004);
}

/// At a small dispersion the Gamma intensity of many draws underflows to
/// zero. Those are zero counts, not a reason to fail the forecast.
#[test]
fn nb_forecasts_at_small_dispersion_match_exact_zeros_mean_and_tail() {
    // The last column is P(Y >= 100) for size r and mean 2.
    for (dispersion, tail) in [(0.01, 0.005671973953296626), (0.003, 0.004404659332145758)] {
        let mut p = known_posterior(Family::NegativeBinomial, 60000);
        p.config.dispersion = dispersion;
        let f = p.forecast(4, None, None, 401).unwrap();
        let samples: Vec<_> = f.observation_paths[0]
            .iter()
            .flatten()
            .flatten()
            .copied()
            .collect();
        let n = samples.len() as f64;
        // P(Y = 0) = (r/(r+2))^r and Var(Y) = 2 + 4/r.
        let zero = (dispersion / (dispersion + 2.)).powf(dispersion);
        let zeros = samples.iter().filter(|x| **x == 0.).count() as f64 / n;
        let over = samples.iter().filter(|x| **x >= 100.).count() as f64 / n;
        for (observed, exact) in [(zeros, zero), (over, tail)] {
            let error = (exact * (1. - exact) / n).sqrt();
            assert!(
                (observed - exact).abs() < 5. * error,
                "{observed} vs {exact}"
            );
        }
        let error = ((2. + 4. / dispersion) / n).sqrt();
        let average = mean(&samples);
        assert!((average - 2.).abs() < 5. * error, "{average}");
    }
}

#[test]
fn hurdle_forecast_zero_frequency_mean_and_tail_match_known_model() {
    let p = known_posterior(Family::HurdleLogNormal, 60000);
    let f = p.forecast(1, None, None, 70).unwrap();
    let samples: Vec<_> = f.observation_paths[0].iter().map(|d| d[0][0]).collect();
    let zeros = samples.iter().filter(|x| **x == 0.).count() as f64 / samples.len() as f64;
    assert!((zeros - 0.7).abs() < 0.006);
    assert!((mean(&samples) - 0.3 * 2. * 0.18f64.exp()).abs() < 0.025);
    let tail =
        samples.iter().filter(|x| **x > 2. * 1.2f64.exp()).count() as f64 / samples.len() as f64;
    assert!((tail - 0.3 * 0.0227501319).abs() < 0.0015);
    assert!((f.positive_mean_paths[0][0][0][0] - 2. * 0.18f64.exp()).abs() < 1e-12);
}

#[test]
fn shared_dynamic_shocks_produce_correct_horizon_covariance() {
    let mut p = known_posterior(Family::Gaussian, 40000);
    p.config.shared_process_sd = 0.4;
    p.config.process_sd = 0.2;
    let f = p.forecast(3, None, None, 480).unwrap();
    let a: Vec<_> = f.mean_paths[0].iter().map(|d| d[0][2]).collect();
    let b: Vec<_> = f.mean_paths[0].iter().map(|d| d[1][2]).collect();
    let ma = mean(&a);
    let mb = mean(&b);
    let cov = a
        .iter()
        .zip(&b)
        .map(|(a, b)| (a - ma) * (b - mb))
        .sum::<f64>()
        / a.len() as f64;
    assert!((cov - 3. * 0.16).abs() < 0.02);
    assert!((variance(&a) - 3. * 0.20).abs() < 0.025);
}

#[test]
fn missing_zero_semantics_and_artifact_validation() {
    let mut config = cfg(Family::HurdleLogNormal);
    config.draws = 300;
    config.warmup = 100;
    config.process_sd = 0.1;
    let y = vec![vec![0., f64::NAN, 0., 0.]];
    let p = fit_dynamic_glm(&y, None, None, &config).unwrap();
    assert_eq!(p.observed_count, 3);
    let f = p.forecast(2, None, None, 7).unwrap();
    assert!(f
        .occurrence_paths
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .all(|x| (0. ..=1.).contains(x)));
    let json = p.to_json(&y).unwrap();
    let (restored, observations) = DynamicGlmPosterior::from_json(&json).unwrap();
    assert!(observations[0][1].is_nan());
    assert_eq!(f, restored.forecast(2, None, None, 7).unwrap());
    assert!(
        DynamicGlmPosterior::from_json(&json.replace("\"version\":2", "\"version\":99")).is_err()
    );
    let mut damaged: serde_json::Value = serde_json::from_str(&json).unwrap();
    damaged["posterior"]["groups"] = serde_json::json!(2);
    assert!(DynamicGlmPosterior::from_json(&damaged.to_string()).is_err());
    config.family = Family::Poisson;
    assert!(fit_dynamic_glm(&vec![vec![1.]], None, Some(&vec![vec![0.]]), &config).is_err());
    assert!(fit_dynamic_glm(&vec![vec![0.5]], None, None, &config).is_err());
}

#[test]
fn count_regression_and_dynamic_level_recover_simulated_signal() {
    use rand::SeedableRng;
    use rand_distr::{Distribution, Poisson};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(12);
    let x = vec![(0..36)
        .map(|t| vec![if t % 2 == 0 { -1. } else { 1. }])
        .collect::<Vec<_>>()];
    let y = vec![(0..36)
        .map(|t| {
            Poisson::new((1.2 + 0.65 * x[0][t][0] + 0.025 * t as f64).exp())
                .unwrap()
                .sample(&mut rng)
        })
        .collect()];
    let mut config = cfg(Family::Poisson);
    config.process_sd = 0.08;
    config.draws = 1500;
    config.warmup = 700;
    let p = fit_dynamic_glm(&y, Some(&x), None, &config).unwrap();
    let beta: Vec<_> = p
        .chains
        .iter()
        .flatten()
        .map(|d| d.coefficients[0][0][1])
        .collect();
    assert!((mean(&beta) - 0.65).abs() < 0.2, "{}", mean(&beta));
    let change: Vec<_> = p
        .chains
        .iter()
        .flatten()
        .map(|d| d.states[0][0][35] - d.states[0][0][0])
        .collect();
    assert!(mean(&change) > 0.2, "{}", mean(&change));
    assert!(p.forecast(1, None, None, 2).is_err());
}

#[test]
fn hurdle_covariates_recover_distinct_occurrence_and_positive_effects() {
    use rand::{Rng, SeedableRng};
    use rand_distr::{Distribution, StandardNormal};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(314);
    let x = vec![(0..80)
        .map(|t| vec![if t % 2 == 0 { -1. } else { 1. }])
        .collect::<Vec<_>>()];
    let y = vec![(0..80)
        .map(|t| {
            let predictor = x[0][t][0];
            let probability =
                1. / (1. + (-(-0.2 + 1.2 * predictor + 0.02 * (t as f64 - 40.))).exp());
            if rng.gen::<f64>() < probability {
                let noise: f64 = StandardNormal.sample(&mut rng);
                (0.8 + 0.7 * predictor + 0.4 * noise).exp()
            } else {
                0.
            }
        })
        .collect()];
    let mut config = cfg(Family::HurdleLogNormal);
    config.process_sd = 0.05;
    config.observation_sd = 0.4;
    config.draws = 1800;
    config.warmup = 800;
    let p = fit_dynamic_glm(&y, Some(&x), None, &config).unwrap();
    let severity: Vec<_> = p
        .chains
        .iter()
        .flatten()
        .map(|d| d.coefficients[0][0][1])
        .collect();
    let occurrence: Vec<_> = p
        .chains
        .iter()
        .flatten()
        .map(|d| d.coefficients[1][0][1])
        .collect();
    assert!(
        (mean(&severity) - 0.7).abs() < 0.2,
        "severity {}",
        mean(&severity)
    );
    assert!(mean(&occurrence) > 0.6, "occurrence {}", mean(&occurrence));
    let future = vec![vec![vec![-1.], vec![1.]]];
    let f = p.forecast(2, Some(&future), None, 40).unwrap();
    assert!(
        f.occurrence_paths
            .iter()
            .flatten()
            .map(|d| d[0][1] - d[0][0])
            .sum::<f64>()
            > 0.
    );
    assert!(
        f.positive_mean_paths
            .iter()
            .flatten()
            .map(|d| d[0][1] - d[0][0])
            .sum::<f64>()
            > 0.
    );
}

#[test]
fn nb_intercept_matches_grid_and_chains_are_thread_invariant() {
    let config = cfg(Family::NegativeBinomial);
    let y = vec![vec![0., 1., 4., 2.]];
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| fit_dynamic_glm(&y, None, None, &config).unwrap())
    };
    let p = run(1);
    assert_eq!(p.chains, run(3).chains);
    let samples: Vec<_> = p
        .chains
        .iter()
        .flatten()
        .map(|d| d.coefficients[0][0][0])
        .collect();
    let mut norm = 0.;
    let mut first = 0.;
    for i in 0..20001 {
        let b = -8. + i as f64 * 0.0008;
        // Independent NB mean parametrization, dropping constants in b.
        let likelihood = 7. * b - (4. * 5. + 7.) * (5. + b.exp()).ln();
        let weight = (-0.5 * b * b + likelihood + 50.).exp();
        norm += weight;
        first += weight * b;
    }
    assert!((mean(&samples) - first / norm).abs() < 0.04);
}

/// A rate learned per unit of exposure is not a count forecast, so a fit with
/// exposure must be told the future exposure instead of assuming one.
#[test]
fn a_fit_with_exposure_refuses_to_forecast_without_it() {
    for family in [Family::Poisson, Family::NegativeBinomial] {
        let mut config = cfg(family);
        config.chains = 1;
        config.draws = 200;
        config.warmup = 200;
        config.initial_mean = -6.;
        let y = vec![vec![18., 23., 20., f64::NAN, 21.]];
        let exposure = vec![vec![1e4; 5]];
        let fit = fit_dynamic_glm(&y, None, Some(&exposure), &config).unwrap();
        let (restored, _) = DynamicGlmPosterior::from_json(&fit.to_json(&y).unwrap()).unwrap();
        for posterior in [&fit, &restored] {
            let error = posterior.forecast(3, None, None, 7).unwrap_err();
            let error = error.to_string();
            assert!(error.contains("was fitted with exposure"), "{error}");
            assert!(error.contains("pass exposure"), "{error}");
            let future = vec![vec![1e4, 1e4, 0.]];
            let forecast = posterior.forecast(3, None, Some(&future), 7).unwrap();
            for path in forecast.mean_paths[0].iter().map(|draw| &draw[0]) {
                assert!(path[0] > 5. && path[0] < 80. && path[2] == 0., "{path:?}");
            }
        }
        let saved: serde_json::Value = serde_json::from_str(&fit.to_json(&y).unwrap()).unwrap();
        assert_eq!(saved["version"], 2);
        assert_eq!(saved["posterior"]["fitted_with_exposure"], true);
    }
}

/// Without exposure the fitted rate is per time step, so a forecast exposure
/// multiplies it and a unit exposure changes nothing.
#[test]
fn a_fit_without_exposure_forecasts_with_or_without_it() {
    for family in [Family::Poisson, Family::NegativeBinomial] {
        let mut config = cfg(family);
        config.draws = 50;
        config.warmup = 50;
        let y = vec![vec![3., 1., 4., 2.]];
        let fit = fit_dynamic_glm(&y, None, None, &config).unwrap();
        let (fit, _) = DynamicGlmPosterior::from_json(&fit.to_json(&y).unwrap()).unwrap();
        let plain = fit.forecast(2, None, None, 7).unwrap();
        let unit = fit.forecast(2, None, Some(&vec![vec![1.; 2]]), 7);
        assert_eq!(plain, unit.unwrap());
        let scaled = fit.forecast(2, None, Some(&vec![vec![8.; 2]]), 7).unwrap();
        for (a, b) in plain.mean_paths.iter().zip(&scaled.mean_paths) {
            for (a, b) in a
                .iter()
                .flatten()
                .flatten()
                .zip(b.iter().flatten().flatten())
            {
                assert!((b / a - 8.).abs() < 1e-12, "{a} {b}");
            }
        }
    }
}

#[test]
fn version_one_artifacts_load_but_do_not_guess_the_exposure() {
    let (old, y) = DynamicGlmPosterior::from_json(V1_EXPOSURE).unwrap();
    let error = old.forecast(2, None, None, 3).unwrap_err().to_string();
    assert!(error.contains("does not record"), "{error}");
    assert!(error.contains("all ones if it had none"), "{error}");
    // The fitted counts of about 20 and 10 at these exposures put the rate per
    // unit of exposure near 0.002. Ones stand in for a fit that had none.
    for exposure in [vec![vec![1e4; 2], vec![5e3; 2]], vec![vec![1.; 2]; 2]] {
        let forecast = old.forecast(2, None, Some(&exposure), 3).unwrap();
        for draw in forecast.mean_paths.iter().flatten() {
            for (mean, exposure) in draw.iter().flatten().zip(exposure.iter().flatten()) {
                assert!(
                    (0.001..0.006).contains(&(mean / exposure)),
                    "{mean} {exposure}"
                );
            }
        }
    }
    // Written back as it was, so 0.16.0 still loads it.
    assert_eq!(old.to_json(&y).unwrap(), V1_EXPOSURE);

    // Exposure exists only for counts, so nothing is unknown here.
    let (gaussian, y) = DynamicGlmPosterior::from_json(V1_GAUSSIAN).unwrap();
    gaussian.forecast(2, None, None, 3).unwrap();
    assert_eq!(gaussian.to_json(&y).unwrap(), V1_GAUSSIAN);
}

/// A saved fit keeps the record of the steps its chains took. One without a
/// record was saved before there was one, by a sampler whose steps always came
/// from the prior.
#[test]
fn artifacts_keep_the_steps_the_chains_took() {
    let y = vec![vec![1., 0., 2.]];
    let fit = fit_dynamic_glm(&y, None, None, &cfg(Family::Poisson)).unwrap();
    assert_eq!(fit.steps, Some(vec![Steps::Approximation]));
    let json = fit.to_json(&y).unwrap();
    let loaded = DynamicGlmPosterior::from_json(&json).unwrap().0;
    assert_eq!(loaded.steps, fit.steps);
    assert_eq!(loaded.fallback_reason(), None);

    let mut artifact: serde_json::Value = serde_json::from_str(&json).unwrap();
    let posterior = artifact["posterior"].as_object_mut().unwrap();
    posterior["steps"] = serde_json::json!(["Approximation", "Exact"]);
    assert!(DynamicGlmPosterior::from_json(&artifact.to_string()).is_err());
    // A null is not an absent record.
    artifact["posterior"]["steps"] = serde_json::Value::Null;
    assert!(DynamicGlmPosterior::from_json(&artifact.to_string()).is_err());
    let posterior = artifact["posterior"].as_object_mut().unwrap();
    posterior.remove("steps");
    let old = DynamicGlmPosterior::from_json(&artifact.to_string())
        .unwrap()
        .0;
    assert_eq!(old.sampler_name(), "block_elliptical_slice");
    assert_eq!(old.fallback_reason(), Some("saved by an earlier version"));

    // Version 1, which a posterior without a record of exposure is saved as,
    // has no steps.
    let unsaveable = DynamicGlmPosterior {
        fitted_with_exposure: None,
        ..fit
    };
    assert!(unsaveable.to_json(&y).is_err());
}

#[test]
fn artifact_versions_agree_with_whether_exposure_is_recorded() {
    let load = |edit: &dyn Fn(&mut serde_json::Value), source: &str| {
        let mut artifact: serde_json::Value = serde_json::from_str(source).unwrap();
        edit(&mut artifact);
        DynamicGlmPosterior::from_json(&artifact.to_string())
    };
    for (version, recorded, loads) in [
        (1, None, true),
        (2, Some(true.into()), true),
        (2, Some(false.into()), true),
        (2, None, false),
        (1, Some(true.into()), false),
        (1, Some(serde_json::Value::Null), false),
        (2, Some(serde_json::Value::Null), false),
        (3, Some(true.into()), false),
    ] {
        let edit = |artifact: &mut serde_json::Value| {
            artifact["version"] = version.into();
            if let Some(value) = &recorded {
                artifact["posterior"]["fitted_with_exposure"] = value.clone();
            }
        };
        let result = load(&edit, V1_EXPOSURE);
        assert_eq!(result.is_ok(), loads, "version {version}, {recorded:?}");
    }
    // Version 1 predates the record of the steps.
    let steps = |artifact: &mut serde_json::Value| {
        artifact["posterior"]["steps"] = serde_json::json!(["Approximation"]);
    };
    assert!(load(&steps, V1_EXPOSURE).is_err());
    let null = |artifact: &mut serde_json::Value| {
        artifact["posterior"]["steps"] = serde_json::Value::Null;
    };
    assert!(load(&null, V1_EXPOSURE).is_err());
    // Only count families take exposure.
    let gaussian = |exposure: bool| {
        load(
            &|artifact| {
                artifact["version"] = 2.into();
                artifact["posterior"]["fitted_with_exposure"] = exposure.into();
            },
            V1_GAUSSIAN,
        )
    };
    assert!(gaussian(false).is_ok());
    assert!(gaussian(true).is_err());
}

/// Forecasts and prior simulations run their chains in parallel; each chain
/// owns a stream, so the pool size must not change a single value.
#[test]
fn forecast_and_prior_predictive_are_thread_invariant() {
    let mut config = cfg(Family::HurdleLogNormal);
    config.chains = 4;
    config.draws = 50;
    config.warmup = 20;
    config.process_sd = 0.1;
    let y = vec![vec![0., 1.5, 0., 2.5, 3.], vec![1., 0., 0., 4., 0.5]];
    let fit = fit_dynamic_glm(&y, None, None, &config).unwrap();
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                (
                    fit.forecast(3, None, None, 17).unwrap(),
                    prior_predictive(&config, 2, 3, None, None).unwrap(),
                )
            })
    };
    let (forecast, prior) = run(1);
    assert_eq!(forecast, run(4).0);
    assert_eq!(prior, run(4).1);
    // Chains draw from distinct streams.
    assert_ne!(forecast.observation_paths[0], forecast.observation_paths[1]);
    assert_ne!(prior.mean_paths[0], prior.mean_paths[1]);
}

#[test]
fn all_zero_severity_retains_gaussian_prior_and_prior_predictive_timing() {
    let mut config = cfg(Family::HurdleLogNormal);
    config.draws = 5000;
    config.process_sd = 0.1;
    let p = fit_dynamic_glm(&vec![vec![0.; 5]], None, None, &config).unwrap();
    let severity: Vec<_> = p
        .chains
        .iter()
        .flatten()
        .map(|d| d.coefficients[0][0][0] + d.states[0][0][4])
        .collect();
    assert!(mean(&severity).abs() < 0.06);
    assert!((variance(&severity) - 1.05).abs() < 0.08);
    config.family = Family::Gaussian;
    config.draws = 40000;
    let f = prior_predictive(&config, 1, 3, None, None).unwrap();
    let first: Vec<_> = f.mean_paths.iter().flatten().map(|d| d[0][0]).collect();
    let third: Vec<_> = f.mean_paths.iter().flatten().map(|d| d[0][2]).collect();
    assert!((variance(&first) - 1.01).abs() < 0.03);
    assert!((variance(&third) - 1.03).abs() < 0.03);
}

#[test]
fn repeated_prior_simulations_have_reasonable_count_posterior_coverage() {
    use rand::SeedableRng;
    use rand_distr::{Distribution, Gamma, Poisson, StandardNormal};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(8517);
    let mut covered = 0;
    let mut ranks = Vec::new();
    for replicate in 0..16 {
        let family = if replicate % 2 == 0 {
            Family::Poisson
        } else {
            Family::NegativeBinomial
        };
        let truth: f64 = StandardNormal.sample(&mut rng);
        let y = vec![(0..12)
            .map(|_| {
                let rate = if family == Family::Poisson {
                    truth.exp()
                } else {
                    Gamma::new(5., truth.exp() / 5.).unwrap().sample(&mut rng)
                };
                Poisson::new(rate).unwrap().sample(&mut rng)
            })
            .collect()];
        let mut config = cfg(family);
        config.draws = 1000;
        config.warmup = 500;
        config.seed = 100 + replicate;
        let p = fit_dynamic_glm(&y, None, None, &config).unwrap();
        let values: Vec<_> = p
            .chains
            .iter()
            .flatten()
            .map(|d| d.coefficients[0][0][0])
            .collect();
        let rank = values.iter().filter(|b| **b < truth).count() as f64 / values.len() as f64;
        if (0.05..=0.95).contains(&rank) {
            covered += 1;
        }
        ranks.push(rank);
    }
    // Small repeated-simulation smoke gate; not a claim of uniform SBC ranks.
    assert!(
        covered >= 12,
        "90% intervals covered {covered}/16; ranks={ranks:?}"
    );
    assert!((0.25..0.75).contains(&mean(&ranks)), "ranks={ranks:?}");
}

#[test]
fn artifact_observations_must_obey_family_support() {
    for family in [
        Family::Poisson,
        Family::NegativeBinomial,
        Family::HurdleLogNormal,
    ] {
        let mut config = cfg(family);
        config.chains = 1;
        config.draws = 2;
        config.warmup = 1;
        let y = vec![vec![0.]];
        let p = fit_dynamic_glm(&y, None, None, &config).unwrap();
        let invalid_values = if family == Family::HurdleLogNormal {
            vec![-1.0]
        } else {
            vec![-1.0, 0.5, 9_007_199_254_740_992.0]
        };
        for value in invalid_values {
            assert!(p.to_json(&vec![vec![value]]).is_err());
            let mut archive: serde_json::Value =
                serde_json::from_str(&p.to_json(&y).unwrap()).unwrap();
            archive["observations"][0][0] = serde_json::json!(value);
            assert!(DynamicGlmPosterior::from_json(&archive.to_string()).is_err());
        }
    }
}
#[test]
fn posterior_must_preserve_zero_scale_constraints() {
    let p = known_posterior(Family::Gaussian, 2);
    let mut invalid = p.clone();
    invalid.chains[0][0].coefficients[0][0][0] += 1.;
    assert!(invalid.forecast(1, None, None, 42).is_err());
    let mut invalid = p.clone();
    invalid.chains[0][0].states[0][0][0] = 1.;
    assert!(invalid.forecast(1, None, None, 42).is_err());
    let mut invalid = p.clone();
    invalid.config.shared_process_sd = 0.1;
    invalid.chains[0][0].states[0][0][0] = 1.;
    assert!(invalid.forecast(1, None, None, 42).is_err());
}
#[test]
fn extreme_prior_dimensions_return_errors_without_panicking() {
    let mut config = cfg(Family::Gaussian);
    config.chains = 1;
    config.draws = 1;
    assert!(prior_predictive(&config, usize::MAX, 1, None, None).is_err());
    assert!(prior_predictive(&config, 1, usize::MAX, None, None).is_err());
}

#[test]
fn tiny_fitted_count_means_preserve_predictive_support() {
    for family in [Family::Poisson, Family::NegativeBinomial] {
        let config = DynamicGlmConfig {
            family,
            initial_mean: -50.0,
            coefficient_sd: 0.1,
            group_sd: 0.0,
            process_sd: 0.0,
            shared_process_sd: 0.0,
            chains: 1,
            draws: 20,
            warmup: 20,
            ..Default::default()
        };
        let fit = fit_dynamic_glm(&vec![vec![0.0, 0.0]], None, None, &config).unwrap();
        let forecast = fit.forecast(1, None, None, 42).unwrap();
        for draw in &forecast.observation_paths[0] {
            assert!(draw[0][0] >= 0.0 && draw[0][0].fract() == 0.0);
        }
        assert!(forecast.mean_paths[0].iter().all(|draw| draw[0][0] > 0.0));
    }
}

/// Posterior mean and variance of one component of a two-group, two-time,
/// intercept-only model with every latent block present, by summing over a
/// lattice. Every scale is `UNIT` except the population's, which is twice
/// that, so every predictor lands on a lattice too. `log_mass(g, t, eta)` is an
/// observation's log likelihood. The order is the population coefficient, the
/// two groups' coefficients, then their states by group and time.
fn lattice_posterior(initial: f64, log_mass: impl Fn(usize, usize, f64) -> f64) -> Vec<[f64; 2]> {
    const N: i32 = 12;
    let node = |i: i32| 0.5 * i as f64;
    let prior: Vec<f64> = (-N..=N).map(|i| (-0.5 * node(i).powi(2)).exp()).collect();
    let prior = |i: i32| prior[(i + N) as usize];
    // `mass[g][t][i]` is the likelihood at `initial + UNIT * node(i)`.
    let reach = 8 * N;
    let mass: Vec<Vec<Vec<f64>>> = (0..2)
        .map(|g| {
            (0..2)
                .map(|t| {
                    (-reach..=reach)
                        .map(|i| log_mass(g, t, initial + UNIT * node(i)).exp())
                        .collect()
                })
                .collect()
        })
        .collect();
    // For each value of the shared part of both predictors, one group's
    // likelihood with its own deviation and walk summed out, then the first and
    // second moments of the deviation and of the walk at each time.
    let own = |g: usize, first: i32, second: i32| {
        let mut sums = [0.0; 7];
        for d in -N..=N {
            for v in -N..=N {
                let head = prior(d) * prior(v) * mass[g][0][(first + d + v + reach) as usize];
                for u in -N..=N {
                    let at = (second + d + v + u + reach) as usize;
                    let weight = head * prior(u) * mass[g][1][at];
                    sums[0] += weight;
                    for (j, x) in [d, v, v + u].into_iter().enumerate() {
                        sums[1 + 2 * j] += weight * UNIT * node(x);
                        sums[2 + 2 * j] += weight * (UNIT * node(x)).powi(2);
                    }
                }
            }
        }
        sums
    };
    let mut table = std::collections::HashMap::new();
    let mut total = 0.0;
    let mut moments = vec![[0.0; 2]; 7];
    for p in -N..=N {
        for w in -N..=N {
            for step in -N..=N {
                let shared = 2 * p + w;
                let groups = *table
                    .entry((shared, step))
                    .or_insert_with(|| [0, 1].map(|g| own(g, shared, shared + step)));
                let weight = prior(p) * prior(w) * prior(step);
                let both = weight * groups[0][0] * groups[1][0];
                let population = initial + 2.0 * UNIT * node(p);
                total += both;
                moments[0][0] += both * population;
                moments[0][1] += both * population * population;
                for g in 0..2 {
                    let other = weight * groups[1 - g][0];
                    let sums = groups[g];
                    let walk = [UNIT * node(w), UNIT * node(w + step)];
                    for (j, base) in [population, walk[0], walk[1]].into_iter().enumerate() {
                        let slot = if j == 0 { 1 + g } else { 2 + 2 * g + j };
                        let (m1, m2) = (sums[1 + 2 * j], sums[2 + 2 * j]);
                        moments[slot][0] += other * (base * sums[0] + m1);
                        moments[slot][1] += other * (base * base * sums[0] + 2.0 * base * m1 + m2);
                    }
                }
            }
        }
    }
    (moments.into_iter())
        .map(|[first, second]| [first / total, second / total - (first / total).powi(2)])
        .collect()
}
const UNIT: f64 = 0.5;

/// Few observations with little information each, so the posterior is far from
/// the Gaussian the sampler starts from and the correction matters: leaving it
/// out moves these moments by many times the tolerance.
#[test]
fn small_panels_match_a_lattice_sum_of_the_posterior() {
    let ln_gamma = |x: f64| -> f64 { (1..x as u64).map(|i| (i as f64).ln()).sum() };
    let fit = |family, y: &Panel, exposure: Option<&Panel>, initial: f64| {
        let config = DynamicGlmConfig {
            family,
            initial_mean: initial,
            occurrence_initial_mean: initial,
            coefficient_sd: 2.0 * UNIT,
            group_sd: UNIT,
            process_sd: UNIT,
            shared_process_sd: UNIT,
            observation_sd: 0.8,
            dispersion: 2.0,
            draws: 50_000,
            warmup: 500,
            ..Default::default()
        };
        fit_dynamic_glm(y, None, exposure, &config).unwrap()
    };
    let check = |fit: &DynamicGlmPosterior, component: usize, reference: Vec<[f64; 2]>| {
        let quantities: [&dyn Fn(&DynamicGlmDraw) -> f64; 7] = [
            &|d| d.population_coefficients[component][0],
            &|d| d.coefficients[component][0][0],
            &|d| d.coefficients[component][1][0],
            &|d| d.states[component][0][0],
            &|d| d.states[component][0][1],
            &|d| d.states[component][1][0],
            &|d| d.states[component][1][1],
        ];
        for (i, (quantity, [m, v])) in quantities.iter().zip(reference).enumerate() {
            let values: Vec<f64> = fit.chains.iter().flatten().map(quantity).collect();
            let family = fit.config.family;
            let error = (mean(&values) - m) / v.sqrt();
            assert!(
                error.abs() < 0.015,
                "{family:?} mean {i}: {error} sd off {m}"
            );
            let ratio = variance(&values) / v;
            assert!(
                (ratio - 1.0).abs() < 0.025,
                "{family:?} variance {i}: {ratio}"
            );
        }
    };

    let y = vec![vec![0., 4.], vec![0., f64::NAN]];
    let exposure = vec![vec![1.5, 1.], vec![3., 0.]];
    let poisson = fit(Family::Poisson, &y, Some(&exposure), 0.5);
    let reference = lattice_posterior(0.5, |g, t, eta| {
        if y[g][t].is_nan() {
            return 0.0;
        }
        y[g][t] * eta - exposure[g][t] * eta.exp()
    });
    check(&poisson, 0, reference);

    let y = vec![vec![0., 9.], vec![1., 0.]];
    let negative_binomial = fit(Family::NegativeBinomial, &y, Some(&exposure_all(2.0)), 0.5);
    let reference = lattice_posterior(0.5, |g, t, eta| {
        let mu = 2.0 * eta.exp();
        y[g][t] * (mu / (mu + 2.0)).ln() + 2.0 * (2.0 / (mu + 2.0)).ln() + ln_gamma(y[g][t] + 2.0)
            - ln_gamma(y[g][t] + 1.0)
    });
    check(&negative_binomial, 0, reference);

    let y = vec![vec![0., 2.5], vec![0., 0.]];
    let hurdle = fit(Family::HurdleLogNormal, &y, None, 0.5);
    let severity = lattice_posterior(0.5, |g, t, eta| {
        if y[g][t] > 0.0 {
            -0.5 * ((y[g][t].ln() - eta) / 0.8).powi(2)
        } else {
            0.0
        }
    });
    check(&hurdle, 0, severity);
    let occurrence = lattice_posterior(0.5, |g, t, eta| {
        let p = 1.0 / (1.0 + (-eta).exp());
        if y[g][t] > 0.0 { p } else { 1.0 - p }.ln()
    });
    check(&hurdle, 1, occurrence);
}
fn exposure_all(value: f64) -> Panel {
    vec![vec![value; 2]; 2]
}

/// Counts this large leave a likelihood far narrower than the prior, whether
/// `initial_mean` is near their logs or at its default of zero, which is about
/// seven prior standard deviations from a count of 1,000.
#[test]
fn default_chain_settings_converge_for_large_counts() {
    for family in [Family::Poisson, Family::NegativeBinomial] {
        for level in [100f64, 1000.] {
            for length in [10, 50, 200] {
                let count = |g: usize, t: usize| {
                    level * (0.2 * g as f64 + 0.3 * (0.2 * t as f64).sin()).exp()
                };
                let y: Panel = (0..3)
                    .map(|g| (0..length).map(|t| count(g, t).round()).collect())
                    .collect();
                for initial_mean in [level.ln(), 0.] {
                    let config = DynamicGlmConfig {
                        family,
                        initial_mean,
                        ..Default::default()
                    };
                    let fit = fit_dynamic_glm(&y, None, None, &config).unwrap();
                    for p in &fit.diagnostics().params {
                        assert!(
                            p.r_hat < 1.02 && p.ess_bulk > 1000.,
                            "{family:?} {level} {length} {initial_mean} {}: {} {}",
                            p.name,
                            p.r_hat,
                            p.ess_bulk
                        );
                    }
                }
            }
        }
    }
}

/// A draw from the Gaussian approximation can overflow a count's rate.
#[test]
fn a_nearly_flat_prior_has_a_finite_start() {
    let config = DynamicGlmConfig {
        coefficient_sd: 2000.0,
        chains: 20,
        draws: 20,
        warmup: 20,
        ..Default::default()
    };
    fit_dynamic_glm(&vec![vec![0.0; 3]; 2], None, None, &config).unwrap();
}

/// A count of zero whose predictor is far below zero says almost nothing, and
/// the draws where its mean is not negligible are far from the mode. At -700
/// the mean at the mode underflows to zero.
#[test]
fn an_unscaled_predictor_keeps_the_tail_of_the_posterior() {
    let y = vec![vec![10., 0.]];
    let config = DynamicGlmConfig {
        draws: 12_000,
        ..Default::default()
    };
    for x in [670f64, 700.] {
        let predictor = vec![vec![vec![1.], vec![-x]]];
        let fit = fit_dynamic_glm(&y, Some(&predictor), None, &config).unwrap();
        let draws = fit.chains.iter().flatten();
        let above = draws.filter(|d| {
            let beta = &d.coefficients[0][0];
            beta[0] - x * beta[1] + d.states[0][0][1] > -25.
        });
        let fraction = above.count() as f64 / 48_000.;
        // The two predictors are jointly Gaussian a priori: sum the posterior
        // over a grid of them.
        let (v1, v2, c) = (
            2.5 + 0.01,
            1.25 * (1. + x * x) + 0.02,
            1.25 * (1. - x) + 0.01,
        );
        let determinant = v1 * v2 - c * c;
        let (mut total, mut tail) = (0., 0.);
        for i in 0..1000 {
            let first = -2. + 0.008 * i as f64;
            for j in 0..16_000 {
                let second = -3190. + 0.2 * j as f64 + 0.1;
                let quadratic = (v2 * first * first - 2. * c * first * second
                    + v1 * second * second)
                    / determinant;
                let mass = (-0.5 * quadratic + 10. * first - first.exp() - second.exp()).exp();
                total += mass;
                if second > -25. {
                    tail += mass;
                }
            }
        }
        let reference = tail / total;
        assert!((0.005..0.01).contains(&reference), "{reference}");
        assert!(
            (fraction - reference).abs() < 0.0025,
            "{fraction} vs {reference}"
        );
    }
}

/// Below a zero count the likelihood is flat and above it there is a wall, so
/// with a predictor this large the slope's posterior is the negative half of
/// its prior, whose variance is 1.25.
#[test]
fn a_zero_count_with_a_huge_predictor_leaves_half_of_the_prior() {
    for (family, component, x) in [
        (Family::Poisson, 0),
        (Family::NegativeBinomial, 0),
        (Family::HurdleLogNormal, 1),
    ]
    .into_iter()
    .flat_map(|(family, component)| [1e6, 1e8, 1e49].map(|x| (family, component, x)))
    {
        let config = DynamicGlmConfig {
            family,
            draws: 5000,
            ..Default::default()
        };
        let predictor = vec![vec![vec![x]]];
        let fit = fit_dynamic_glm(&vec![vec![0.]], Some(&predictor), None, &config).unwrap();
        let slopes: Vec<f64> = (fit.chains.iter().flatten())
            .map(|d| d.coefficients[component][0][1])
            .collect();
        let expected = -(1.25f64 * std::f64::consts::FRAC_2_PI).sqrt();
        assert!((mean(&slopes) - expected).abs() < 0.04, "{family:?} {x}");
        let spread = 1.25 * (1. - std::f64::consts::FRAC_2_PI);
        assert!(
            (variance(&slopes) / spread - 1.).abs() < 0.08,
            "{family:?} {x}"
        );
    }
}

/// Amounts in the millions against a prior of unit scales.
#[test]
fn gaussian_amounts_far_from_the_prior_are_drawn_exactly() {
    let config = DynamicGlmConfig {
        process_sd: 0.,
        ..cfg(Family::Gaussian)
    };
    let fit = fit_dynamic_glm(&vec![vec![1e7; 12]], None, None, &config).unwrap();
    let values: Vec<f64> = (fit.chains.iter().flatten())
        .map(|d| d.coefficients[0][0][0])
        .collect();
    // Prior precision 1, twelve observations of precision 1.
    assert!((mean(&values) - 1e7 * 12. / 13.).abs() < 0.02);
    assert!((variance(&values) * 13. - 1.).abs() < 0.08);
}

/// A missing period says nothing whatever its predictor is, so every draw is
/// the one an ordinary value there gives.
#[test]
fn the_predictor_of_a_missing_count_is_ignored() {
    let y = vec![vec![1000., 999., f64::NAN]];
    let fit = |x| {
        let predictor = vec![vec![vec![0.], vec![0.1], vec![x]]];
        fit_dynamic_glm(&y, Some(&predictor), None, &DynamicGlmConfig::default()).unwrap()
    };
    let ordinary = fit(0.2);
    for d in &ordinary.diagnostics().params {
        assert!(d.r_hat < 1.02, "{}: {}", d.name, d.r_hat);
    }
    for x in [1e10, 1e49] {
        assert!(fit(x).chains == ordinary.chains, "{x}");
    }
}

/// Zeros at a small exposure say little until a raw predictor swings the rate
/// by thousands of orders of magnitude. The approximation is then far wider
/// than the posterior in the slopes, and the short steps that forces on them
/// hold the intercept still, because one slice moves them all. The limit is
/// documented; what must hold is that the fit does not pass its checks, and
/// that a scaled predictor removes it.
#[test]
fn raw_predictors_in_a_sparse_panel_are_flagged_and_scaled_ones_mix() {
    let y = vec![vec![0.; 8]];
    let exposure = vec![vec![0.001; 8]];
    for (size, mixes) in [(1e4, false), (1e2, false), (1., true)] {
        let row = |t: usize| -> Vec<f64> {
            let sign = if t.is_multiple_of(2) { size } else { -size };
            (0..4).map(|j| if t / 2 == j { sign } else { 0. }).collect()
        };
        let predictors = vec![(0..8).map(row).collect::<Vec<_>>()];
        for seed in 0..5 {
            let config = DynamicGlmConfig {
                group_sd: 0.,
                process_sd: 0.,
                seed,
                ..Default::default()
            };
            let fit = fit_dynamic_glm(&y, Some(&predictors), Some(&exposure), &config).unwrap();
            let failed: Vec<_> = (fit.warnings().into_iter())
                .filter(|w| w.status == WarningStatus::Fail)
                .collect();
            assert_eq!(failed.is_empty(), mixes, "{size} {seed}: {failed:?}");
        }
    }
}

/// The zero says that the slope is negative and little more. References are
/// from importance sampling with 40 million draws from the prior.
#[test]
fn a_zero_count_with_a_huge_predictor_beside_a_positive_one_mixes() {
    let predictor = vec![vec![vec![1.], vec![1e6]]];
    for (family, expected, sd) in [
        (Family::NegativeBinomial, -0.6382, 0.5022),
        (Family::Poisson, -0.6318, 0.4967),
    ] {
        let config = DynamicGlmConfig {
            family,
            draws: 5000,
            ..Default::default()
        };
        let fit = fit_dynamic_glm(&vec![vec![2., 0.]], Some(&predictor), None, &config).unwrap();
        let slopes: Vec<f64> = (fit.chains.iter().flatten())
            .map(|d| d.coefficients[0][0][1])
            .collect();
        assert!((mean(&slopes) - expected).abs() < 0.03, "{family:?}");
        assert!((variance(&slopes).sqrt() / sd - 1.).abs() < 0.05);
    }
}

/// Halving a draw toward the mode a fixed small number of times is not enough
/// for this scale.
#[test]
fn an_enormous_shared_walk_has_a_finite_start() {
    let config = DynamicGlmConfig {
        shared_process_sd: 1e36,
        group_sd: 0.,
        process_sd: 0.,
        seed: 2,
        ..Default::default()
    };
    fit_dynamic_glm(&vec![vec![0.]], None, None, &config).unwrap();
}

/// The likelihood of a count this large keeps its width only if it is not
/// computed as a difference of numbers the size of the count.
#[test]
fn the_largest_negative_binomial_counts_match_a_grid() {
    let config = DynamicGlmConfig {
        family: Family::NegativeBinomial,
        process_sd: 0.,
        group_sd: 0.,
        draws: 12_000,
        ..Default::default()
    };
    let count = vec![vec![2e15]];
    let fit = fit_dynamic_glm(&count, None, Some(&count), &config).unwrap();
    let values: Vec<f64> = (fit.chains.iter().flatten())
        .map(|d| d.coefficients[0][0][0])
        .collect();
    let mut sums = [0.; 3];
    for i in 0..12_000 {
        let b = -6. + 0.001 * i as f64;
        let mass = (-0.5 * b * b - 5. * b - (2e15 + 5.) * (5. / 2e15 * (-b).exp()).ln_1p()).exp();
        for (power, sum) in sums.iter_mut().enumerate() {
            *sum += mass * b.powi(power as i32);
        }
    }
    let reference = sums[1] / sums[0];
    let spread = (sums[2] / sums[0] - reference * reference).sqrt();
    assert!((mean(&values) - reference).abs() < 0.02 * spread);
    assert!((variance(&values).sqrt() / spread - 1.).abs() < 0.02);
}

#[test]
fn equal_and_tiny_coefficient_scales_do_not_underflow() {
    let config = DynamicGlmConfig {
        coefficient_sd: 1e-180,
        group_sd: 1e-180,
        process_sd: 0.,
        draws: 5000,
        ..Default::default()
    };
    let fit = fit_dynamic_glm(&vec![vec![0.]], None, None, &config).unwrap();
    // A coefficient this close to its mean says nothing about the count.
    let draws = || fit.chains.iter().flatten();
    let population: Vec<f64> = draws()
        .map(|d| d.population_coefficients[0][0] * 1e180)
        .collect();
    let group: Vec<f64> = draws().map(|d| d.coefficients[0][0][0] * 1e180).collect();
    for (values, expected) in [(population, 1.), (group, 2.)] {
        assert!(mean(&values).abs() < 0.05 * expected);
        assert!((variance(&values) / expected - 1.).abs() < 0.06);
    }
}
