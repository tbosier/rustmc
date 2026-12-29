//! Seeded Bayesian inference and posterior prediction for a local-level model.
//!
//! The sampler updates each variance by a slice step with the level path
//! integrated out by a scalar Kalman filter. The model is
//!
//! ```text
//! level[-1] ~ Normal(initial_mean, initial_variance)
//! level[t] = level[t - 1] + Normal(0, process_variance)
//! y[t] = level[t] + Normal(0, observation_variance)
//! ```
//!
//! Both variances have caller-specified inverse-gamma priors; their scale is
//! in squared observation units, so there is deliberately no universal
//! default. Missing observations may be represented by `NaN`; their time
//! positions are retained, while infinities are rejected.
//!
//! Independent chains execute on the active Rayon pool (or its global pool),
//! while indexed collection preserves deterministic chain ordering.

use crate::diagnostics::{
    fit_warnings, DiagnosticsReport, FitWarning, InitialStateCheck, SamplerTelemetry,
};
use crate::forecast_common::{
    check_forecast_size, overdispersed_positive, require_finite_observations, run_gibbs_chains,
    simulate_draws, split_paths, standard_normal, validate_positive_variance, DrawValues,
    GibbsSchedule, LOCAL_LEVEL_FIT_SEED_DOMAIN as FIT_SEED_DOMAIN,
    LOCAL_LEVEL_FORECAST_SEED_DOMAIN as FORECAST_SEED_DOMAIN,
};
/// The types every forecasting sampler shares, defined in
/// [`crate::forecast_common`] and re-exported here under their original paths.
pub use crate::forecast_common::{
    BayesianForecastError, ForecastQuantile, InverseGammaPrior, PosteriorPredictiveForecast,
};
use crate::forecast_diagnostics::parameter_diagnostics;
use crate::marginal_filter::{slice_sweep, state_stream};
use crate::prior_conflict::{
    check_initial_state, check_seed, conflict_warning, widened_covariance, Drawn, Precisions,
    StateLabel, Sweeps,
};
use crate::seeding::data_seed;
use crate::state_space::LinearGaussianStateSpace;
use rand_chacha::ChaCha8Rng;

#[derive(Debug, Clone)]
pub struct BayesianLocalLevelConfig {
    pub initial_mean: f64,
    pub initial_variance: f64,
    pub process_variance_prior: InverseGammaPrior,
    pub observation_variance_prior: InverseGammaPrior,
    pub num_chains: usize,
    pub num_warmup: usize,
    pub num_draws: usize,
    pub thinning: usize,
    pub seed: u64,
}

impl BayesianLocalLevelConfig {
    fn validate(&self) -> Result<GibbsSchedule, BayesianForecastError> {
        if !self.initial_mean.is_finite() {
            return Err(BayesianForecastError::InvalidConfiguration(
                "initial mean must be finite".into(),
            ));
        }
        if !self.initial_variance.is_finite() || self.initial_variance <= 0.0 {
            return Err(BayesianForecastError::InvalidConfiguration(
                "initial variance must be finite and strictly positive".into(),
            ));
        }
        self.process_variance_prior
            .validate("process-variance prior")?;
        self.observation_variance_prior
            .validate("observation-variance prior")?;
        GibbsSchedule::new(
            self.num_chains,
            self.num_warmup,
            self.num_draws,
            self.thinning,
        )
    }
}

/// One joint posterior draw of variance parameters and the terminal level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalLevelPosteriorDraw {
    pub process_variance: f64,
    pub observation_variance: f64,
    pub terminal_level: f64,
}

impl DrawValues for LocalLevelPosteriorDraw {
    fn values(&self) -> Vec<f64> {
        vec![
            self.process_variance,
            self.observation_variance,
            self.terminal_level,
        ]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LocalLevelPosterior {
    /// Joint posterior samples indexed as `[chain][draw]`.
    pub chains: Vec<Vec<LocalLevelPosteriorDraw>>,
    /// How far the data put the initial state from its prior, which
    /// [`Self::warnings`] reads; `None` if that could not be computed.
    pub initial_state: Option<InitialStateCheck>,
}

impl LocalLevelPosterior {
    pub fn diagnostics(&self) -> DiagnosticsReport {
        let names =
            ["process_variance", "observation_variance", "terminal_level"].map(String::from);
        let samples = self
            .chains
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|d| vec![d.process_variance, d.observation_variance, d.terminal_level])
                    .collect()
            })
            .collect::<Vec<_>>();
        parameter_diagnostics(&samples, &names)
    }

    /// Every failed or unavailable check of this fit (see
    /// [`fit_warnings`]).
    pub fn warnings(&self) -> Vec<FitWarning> {
        let mut warnings = fit_warnings(
            &self.diagnostics(),
            SamplerTelemetry::NonHamiltonian {
                sampler: SAMPLER_NAME,
                constant: &[],
            },
        );
        let label = |_| StateLabel::new("initial level", "initial_mean", "initial_variance");
        warnings.extend(conflict_warning(
            self.initial_state.as_ref(),
            "first observation",
            label,
        ));
        warnings
    }

    /// Draw future observations, pairing each posterior draw with one path.
    pub fn forecast(
        &self,
        horizon: usize,
        seed: u64,
    ) -> Result<PosteriorPredictiveForecast, BayesianForecastError> {
        if horizon == 0 {
            return Err(BayesianForecastError::InvalidConfiguration(
                "forecast horizon must be positive".into(),
            ));
        }
        if self.chains.is_empty() || self.chains.iter().any(Vec::is_empty) {
            return Err(BayesianForecastError::InvalidConfiguration(
                "every posterior chain must contain at least one draw".into(),
            ));
        }

        check_forecast_size("local-level forecast", &self.chains, horizon, 2)?;

        let per_draw = simulate_draws(
            &self.chains,
            seed,
            FORECAST_SEED_DOMAIN,
            |_, _, draw: &LocalLevelPosteriorDraw, rng| {
                validate_positive_variance("process", draw.process_variance)?;
                validate_positive_variance("observation", draw.observation_variance)?;
                if !draw.terminal_level.is_finite() {
                    return Err(BayesianForecastError::NumericalFailure(
                        "posterior terminal level is not finite".into(),
                    ));
                }

                let process_sd = draw.process_variance.sqrt();
                let observation_sd = draw.observation_variance.sqrt();
                let mut level = draw.terminal_level;
                let mut state_path = Vec::with_capacity(horizon);
                let mut observation_path = Vec::with_capacity(horizon);
                for _ in 0..horizon {
                    level += standard_normal(rng) * process_sd;
                    let observation = level + standard_normal(rng) * observation_sd;
                    if !level.is_finite() || !observation.is_finite() {
                        return Err(BayesianForecastError::NumericalFailure(
                            "posterior predictive simulation overflowed".into(),
                        ));
                    }
                    state_path.push(level);
                    observation_path.push(observation);
                }
                Ok([state_path, observation_path])
            },
        )?;
        let [state_paths, observation_paths] = split_paths(per_draw);

        Ok(PosteriorPredictiveForecast {
            state_paths,
            observation_paths,
        })
    }
}

/// Fit the local-level model by seeded Gibbs sampling over its two variances
/// with the level path integrated out. Each takes one slice step per sweep on
/// its conditional given the other; a retained draw adds the terminal level
/// from its filtered distribution.
pub fn fit_bayesian_local_level(
    observations: &[f64],
    config: &BayesianLocalLevelConfig,
) -> Result<LocalLevelPosterior, BayesianForecastError> {
    let chains = sample_chains(observations, config)?;
    Ok(LocalLevelPosterior {
        chains,
        initial_state: check_prior(observations, config),
    })
}

/// Compare the initial level the data imply with its prior.
fn check_prior(y: &[f64], config: &BayesianLocalLevelConfig) -> Option<InitialStateCheck> {
    let (mean, variance) = (config.initial_mean, config.initial_variance);
    let model = LinearGaussianStateSpace::local_level(1.0, 1.0, mean, variance).ok()?;
    let widened = widened_covariance(y, &model, 1);
    let refit = |sweeps: Sweeps| {
        let widened = BayesianLocalLevelConfig {
            initial_variance: widened[0],
            num_chains: 1,
            num_warmup: sweeps.warmup,
            num_draws: sweeps.draws,
            thinning: 1,
            seed: check_seed(config.seed),
            ..config.clone()
        };
        let draws = sample_chains(y, &widened).ok()?.pop()?.into_iter();
        let drawn = draws.map(|draw| Drawn {
            variances: vec![draw.process_variance],
            noise: draw.observation_variance,
            precisions: Precisions::One,
        });
        Some(drawn.collect())
    };
    check_initial_state(y, &model, &widened, &[0], 1, refit)
}

fn sample_chains(
    observations: &[f64],
    config: &BayesianLocalLevelConfig,
) -> Result<Vec<Vec<LocalLevelPosteriorDraw>>, BayesianForecastError> {
    let schedule = config.validate()?;
    require_finite_observations(observations, 2, "local-level")?;
    // Three values per draw. The filter keeps only its current moments.
    schedule.check_fit_size("local-level fit", &[3], &[3])?;
    let priors = [
        config.process_variance_prior,
        config.observation_variance_prior,
    ];
    let slice_priors = priors.map(|prior| Some(prior.into()));

    run_gibbs_chains(
        &schedule,
        data_seed(config.seed, observations.iter().copied()),
        FIT_SEED_DOMAIN,
        |rng| {
            Ok::<_, BayesianForecastError>(
                priors.map(|prior| overdispersed_positive(prior.mode(), rng)),
            )
        },
        |variances, rng, retain| {
            let marginal = |variances: &[f64]| {
                local_level_marginal(
                    observations,
                    config.initial_mean,
                    config.initial_variance,
                    variances[0],
                    variances[1],
                )
            };
            slice_sweep(
                variances,
                &slice_priors,
                |variances| marginal(variances).log_likelihood,
                rng,
            )?;
            let mut state_rng = state_stream(rng);
            if !retain {
                return Ok(None);
            }
            let [process_variance, observation_variance] = *variances;
            Ok(Some(LocalLevelPosteriorDraw {
                process_variance,
                observation_variance,
                terminal_level: marginal(variances).sample_terminal(&mut state_rng)?,
            }))
        },
    )
}

/// One forward-filtering pass of the local-level Kalman recursion.
///
/// Index zero holds the pre-transition state `x[-1]`; index `time + 1` holds
/// the state filtered on observations up to and including `time`.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalLevelFilter {
    pub filtered_means: Vec<f64>,
    pub filtered_variances: Vec<f64>,
}

/// `a b / (a + b)` for two positive variances, evaluated so that no
/// intermediate leaves the range when the answer does not.
///
/// The three orderings are not interchangeable in floating point. `a * b`
/// first overflows once `a b > f64::MAX` and underflows once `a b` reaches the
/// subnormals, neither of which is a limit on the result: at `a = 6e-162,
/// b = 3e-162` the product is subnormal and the answer comes back 9.8% high,
/// and below about `1e-170` it underflows to zero, so the positivity guard
/// rejects a perfectly well scaled filtering problem. Dividing first is no
/// better in the other direction, because `a / (a + b)` itself underflows
/// once `a / b` falls below about `1e-308`: at `a = 1e-200, b = 1e120` that
/// costs eleven significant digits, and at `b = 1e200` it returns zero.
///
/// Dividing by the sum whichever factor is the larger keeps that quotient in
/// `[0.5, 1]`, so the surviving product lies in `[min(a, b) / 2, min(a, b)]`
/// and cannot leave the range in either direction. Both upper endpoints are
/// attained rather than approached: at `a = 1, b = 2^54` the sum rounds to `b`,
/// the quotient is exactly `1`, and the result is exactly `min(a, b)` — which
/// is also the correctly rounded answer, so the bound is what is inclusive, not
/// the accuracy that is lost. Over 400k log-uniform pairs
/// spanning `1e-300` to `1e300` this form is within two ulp of the correctly
/// rounded result everywhere and never returns zero or an infinity, where the
/// two single-ordering forms are wrong by up to 8e15 ulp and fail outright on
/// about 22% of the pairs for `a * b` first, which loses both ends of the
/// range, and about 11% for dividing first, which loses only the lower one.
/// The scalar collapse of the Joseph form, `(1 - k)^2 a + k^2 b`, scores the
/// same two ulp for more arithmetic and without the interval argument.
///
/// `sum` is passed in because both callers have already formed `a + b` for the
/// gain. A non-finite sum is not rescued here: it yields a zero or non-finite
/// result, which the caller's own positivity check rejects.
fn harmonic_half(a: f64, b: f64, sum: f64) -> f64 {
    if a <= b {
        a * (b / sum)
    } else {
        b * (a / sum)
    }
}

/// Run the forward-filtering pass, storing every filtered moment.
///
/// The sampler runs the same recursion without storing the path. This one is
/// exposed because the variance recursion is numerically delicate and a caller
/// can pin it exactly against a closed form: it is a
/// deterministic function of the three variances and of which observations are
/// present, with no dependence on the RNG.
///
/// This validates the variances and the initial mean, but takes `observations`
/// as given: an infinite observation is reported as a `NumericalFailure` on the
/// filtered level rather than as `InvalidObservations`, which is the check
/// [`fit_bayesian_local_level`] applies at its own boundary.
pub fn filter_local_level(
    observations: &[f64],
    initial_mean: f64,
    initial_variance: f64,
    process_variance: f64,
    observation_variance: f64,
) -> Result<LocalLevelFilter, BayesianForecastError> {
    validate_positive_variance("process", process_variance)?;
    validate_positive_variance("observation", observation_variance)?;
    validate_positive_variance("initial state", initial_variance)?;
    if !initial_mean.is_finite() {
        return Err(BayesianForecastError::NumericalFailure(
            "initial level must be finite".into(),
        ));
    }

    let len = observations.len();
    let mut filtered_means = Vec::with_capacity(len + 1);
    let mut filtered_variances = Vec::with_capacity(len + 1);
    filtered_means.push(initial_mean);
    filtered_variances.push(initial_variance);

    for (time, &observation) in observations.iter().enumerate() {
        let predicted_mean = filtered_means[time];
        let predicted_variance = filtered_variances[time] + process_variance;
        validate_positive_variance("predicted state", predicted_variance)?;

        let (filtered_mean, filtered_variance) = if observation.is_nan() {
            (predicted_mean, predicted_variance)
        } else {
            let innovation_variance = predicted_variance + observation_variance;
            validate_positive_variance("innovation", innovation_variance)?;
            let gain = predicted_variance / innovation_variance;
            let mean = predicted_mean + gain * (observation - predicted_mean);
            let variance = harmonic_half(
                predicted_variance,
                observation_variance,
                innovation_variance,
            );
            (mean, variance)
        };
        if !filtered_mean.is_finite() {
            return Err(BayesianForecastError::NumericalFailure(format!(
                "filtered level at time {time} is not finite"
            )));
        }
        validate_positive_variance("filtered state", filtered_variance)?;
        filtered_means.push(filtered_mean);
        filtered_variances.push(filtered_variance);
    }

    Ok(LocalLevelFilter {
        filtered_means,
        filtered_variances,
    })
}

/// The local level with its path integrated out: the log density of the
/// observations, and the terminal level's distribution given them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LocalLevelMarginal {
    /// `-inf` where the filter breaks down.
    pub log_likelihood: f64,
    pub terminal_mean: f64,
    pub terminal_variance: f64,
}

impl LocalLevelMarginal {
    pub(crate) fn sample_terminal(
        &self,
        rng: &mut ChaCha8Rng,
    ) -> Result<f64, BayesianForecastError> {
        sample_normal(self.terminal_mean, self.terminal_variance, rng)
    }
}

/// [`LocalLevelMarginal`] at the given variances, by the scalar recursion of
/// [`filter_local_level`] without storing the path. `NaN` marks a missing
/// observation.
pub(crate) fn local_level_marginal(
    observations: &[f64],
    initial_mean: f64,
    initial_variance: f64,
    process_variance: f64,
    observation_variance: f64,
) -> LocalLevelMarginal {
    let mut mean = initial_mean;
    let mut variance = initial_variance;
    let mut log_likelihood = 0.0;
    for &observation in observations {
        let predicted = variance + process_variance;
        if observation.is_nan() {
            variance = predicted;
            continue;
        }
        let total = predicted + observation_variance;
        let innovation = observation - mean;
        mean += predicted / total * innovation;
        variance = harmonic_half(predicted, observation_variance, total);
        // z^2 / 2 as (z / sqrt(2))^2 overflows only when the term does.
        let halved = innovation / total.sqrt() * std::f64::consts::FRAC_1_SQRT_2;
        log_likelihood -= 0.5 * (LOG_2_PI + total.ln()) + halved * halved;
    }
    if !(log_likelihood.is_finite() && mean.is_finite() && variance.is_finite()) {
        log_likelihood = f64::NEG_INFINITY;
    }
    LocalLevelMarginal {
        log_likelihood,
        terminal_mean: mean,
        terminal_variance: variance,
    }
}

const LOG_2_PI: f64 = 1.837_877_066_409_345_5;

/// The sampler every fit reports in its `sampler_stats`.
pub const SAMPLER_NAME: &str = "Gibbs over variances with states integrated out (slice steps)";

fn sample_normal(
    mean: f64,
    variance: f64,
    rng: &mut ChaCha8Rng,
) -> Result<f64, BayesianForecastError> {
    validate_positive_variance("normal", variance)?;
    let draw = mean + standard_normal(rng) * variance.sqrt();
    if !draw.is_finite() {
        return Err(BayesianForecastError::NumericalFailure(
            "normal simulation produced a non-finite draw".into(),
        ));
    }
    Ok(draw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn compact_config(seed: u64) -> BayesianLocalLevelConfig {
        BayesianLocalLevelConfig {
            initial_mean: 0.0,
            initial_variance: 4.0,
            process_variance_prior: InverseGammaPrior {
                shape: 2.5,
                scale: 0.3,
            },
            observation_variance_prior: InverseGammaPrior {
                shape: 2.5,
                scale: 0.6,
            },
            num_chains: 2,
            num_warmup: 100,
            num_draws: 200,
            thinning: 1,
            seed,
        }
    }

    #[test]
    fn fit_and_forecast_are_bitwise_identical_across_rayon_pool_sizes() {
        let observations = [0.2, -0.1, f64::NAN, 0.4, 0.3, 0.6];
        let config = compact_config(18);
        let run = || {
            let posterior = fit_bayesian_local_level(&observations, &config).unwrap();
            let forecast = posterior.forecast(5, 19).unwrap();
            (posterior, forecast)
        };
        let single_thread = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(run);
        let multi_thread = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(run);
        assert_eq!(single_thread, multi_thread);
    }

    #[test]
    fn posterior_and_forecast_are_seeded_and_quantiles_are_ordered() {
        let observations = [0.2, -0.1, f64::NAN, 0.4, 0.3, 0.6];
        let config = compact_config(17);
        let first = fit_bayesian_local_level(&observations, &config).unwrap();
        let second = fit_bayesian_local_level(&observations, &config).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.chains.len(), 2);
        assert!(first.chains.iter().all(|chain| chain.len() == 200));

        let forecast = first.forecast(4, 91).unwrap();
        assert_eq!(forecast, second.forecast(4, 91).unwrap());
        assert_eq!(forecast.state_paths.len(), 2);
        assert!(forecast
            .observation_paths
            .iter()
            .all(|chain| chain.len() == 200));
        assert_eq!(forecast.horizon(), 4);
        for quantiles in [
            forecast.state_quantiles(&[0.05, 0.5, 0.95]).unwrap(),
            forecast.observation_quantiles(&[0.05, 0.5, 0.95]).unwrap(),
        ] {
            for step in 0..4 {
                assert!(quantiles[0].values[step] <= quantiles[1].values[step]);
                assert!(quantiles[1].values[step] <= quantiles[2].values[step]);
            }
        }
    }

    #[test]
    fn invalid_inputs_are_rejected_without_panicking() {
        let config = compact_config(3);
        assert!(fit_bayesian_local_level(&[], &config).is_err());
        assert!(fit_bayesian_local_level(&[f64::NAN], &config).is_err());
        assert!(fit_bayesian_local_level(&[f64::INFINITY], &config).is_err());
        assert!(fit_bayesian_local_level(&[1.0, f64::NAN], &config).is_err());

        let mut invalid = config;
        invalid.thinning = 0;
        assert!(fit_bayesian_local_level(&[1.0, 2.0], &invalid).is_err());
    }

    #[test]
    fn recovers_variance_scale_and_builds_widening_forecasts() {
        let process_variance: f64 = 0.2;
        let observation_variance: f64 = 0.5;
        let mut rng = ChaCha8Rng::seed_from_u64(700);
        let mut level = 0.0;
        let mut observations = Vec::with_capacity(240);
        for _ in 0..240 {
            level += standard_normal(&mut rng) * process_variance.sqrt();
            observations.push(level + standard_normal(&mut rng) * observation_variance.sqrt());
        }

        let mut config = compact_config(701);
        config.initial_variance = 1.0;
        config.num_warmup = 400;
        config.num_draws = 500;
        config.thinning = 2;
        // compact_config's own priors have means 0.3/1.5 = 0.2 and 0.6/1.5 = 0.4. The
        // first is exactly `process_variance` and the second is 0.1 from
        // `observation_variance`, so under the tolerances below this test used to pass
        // on prior draws alone: it asserted nothing about the observations. Fit with a
        // prior deliberately far below both truths instead, so the windows can only be
        // reached by conditioning on the data. The negative control below keeps it so.
        config.process_variance_prior = InverseGammaPrior {
            shape: 3.0,
            scale: 0.05,
        };
        config.observation_variance_prior = config.process_variance_prior;
        let posterior = fit_bayesian_local_level(&observations, &config).unwrap();
        let draw_count = posterior.chains.iter().map(Vec::len).sum::<usize>();
        let mean_process = posterior
            .chains
            .iter()
            .flatten()
            .map(|draw| draw.process_variance)
            .sum::<f64>()
            / draw_count as f64;
        let mean_observation = posterior
            .chains
            .iter()
            .flatten()
            .map(|draw| draw.observation_variance)
            .sum::<f64>()
            / draw_count as f64;
        let process_tolerance = 0.06;
        let observation_tolerance = 0.10;
        assert!(
            (mean_process - process_variance).abs() < process_tolerance,
            "{mean_process}"
        );
        assert!(
            (mean_observation - observation_variance).abs() < observation_tolerance,
            "{mean_observation}"
        );

        // Negative control: a sampler that ignored the observations would report the
        // prior means, scale / (shape - 1) = 0.025 for both. Those must sit outside the
        // windows just asserted, or the two assertions above prove nothing.
        let prior_mean = |prior: InverseGammaPrior| prior.scale / (prior.shape - 1.0);
        assert!(
            (prior_mean(config.process_variance_prior) - process_variance).abs()
                > process_tolerance,
            "the process-variance prior mean is inside the accepted window"
        );
        assert!(
            (prior_mean(config.observation_variance_prior) - observation_variance).abs()
                > observation_tolerance,
            "the observation-variance prior mean is inside the accepted window"
        );

        let forecast = posterior.forecast(12, 702).unwrap();
        let intervals = forecast.observation_quantiles(&[0.1, 0.9]).unwrap();
        let first_width = intervals[1].values[0] - intervals[0].values[0];
        let last_width = intervals[1].values[11] - intervals[0].values[11];
        assert!(last_width > first_width, "{first_width} vs {last_width}");
    }

    /// The draws against moments of the exact joint posterior. Given the two variances,
    /// `x[t]` is the initial state plus the first `t + 1` innovations and each
    /// observation adds its own error, which is the model as written, with no
    /// filter or Gibbs conditional. One step inside the series and the last
    /// step are missing, so the terminal level is a one-step prediction.
    #[test]
    fn draws_match_the_exact_posterior_of_both_variances_and_the_terminal_level() {
        use crate::exact_reference::TermVariance::{Fixed, Inferred};
        use crate::exact_reference::{
            assert_matches, exact_posterior, seed_offset, Axis, Linear, LinearGaussianModel,
        };

        let mut rng = ChaCha8Rng::seed_from_u64(1203);
        let steps = 20;
        let mut level = 1.0;
        let mut observations = Vec::with_capacity(steps);
        for _ in 0..steps {
            level += standard_normal(&mut rng) * 0.6;
            observations.push(level + standard_normal(&mut rng) * 0.3);
        }
        observations[7] = f64::NAN;
        observations[steps - 1] = f64::NAN;
        // The two priors differ in shape as well as scale, so an update
        // that reads the other variance's prior shows.
        let config = BayesianLocalLevelConfig {
            initial_mean: 0.5,
            observation_variance_prior: InverseGammaPrior {
                shape: 4.0,
                scale: 1.2,
            },
            num_chains: 4,
            num_warmup: 1000,
            num_draws: 25_000,
            ..compact_config(1204 + seed_offset())
        };

        // Terms: the initial state x[-1], one innovation per step, and one
        // error per step.
        let mut terms = vec![Fixed(config.initial_variance)];
        terms.extend((0..steps).map(|_| Inferred(0)));
        terms.extend((0..steps).map(|_| Inferred(1)));
        let count = terms.len();
        let mut state = Linear {
            constant: config.initial_mean,
            ..Linear::term(0, count)
        };
        let mut observed = Vec::new();
        for (t, &value) in observations.iter().enumerate() {
            state = state.plus(&Linear::term(1 + t, count));
            if value.is_finite() {
                observed.push((state.plus(&Linear::term(1 + steps + t, count)), value));
            }
        }
        let model = LinearGaussianModel {
            terms,
            observed,
            latents: vec![state],
        };
        let priors = [
            config.process_variance_prior,
            config.observation_variance_prior,
        ];
        let exact = exact_posterior(
            &model,
            &priors,
            &[
                Axis {
                    low: -6.0,
                    high: 3.0,
                    points: 91,
                },
                Axis {
                    low: -6.0,
                    high: 3.0,
                    points: 91,
                },
            ],
        );

        let posterior = fit_bayesian_local_level(&observations, &config).unwrap();
        let draws = |name: &str, pick: &dyn Fn(&LocalLevelPosteriorDraw) -> f64| {
            let chains = posterior
                .chains
                .iter()
                .map(|chain| chain.iter().map(pick).collect())
                .collect();
            (name.to_string(), chains)
        };
        let all = vec![
            draws("process_variance", &|d| d.process_variance),
            draws("observation_variance", &|d| d.observation_variance),
            draws("terminal_level", &|d| d.terminal_level),
        ];
        assert_matches(&all, &exact, &priors);
    }

    /// Against the general state-space filter, a separate implementation, and
    /// through leading, interior and trailing missing values.
    #[test]
    fn the_marginal_likelihood_and_terminal_level_match_the_general_filter() {
        use crate::state_space::LinearGaussianStateSpace;

        for observations in [
            vec![0.3, -0.2, f64::NAN, f64::NAN],
            vec![f64::NAN, 1.4, f64::NAN, 0.2, 0.9],
            vec![5.0],
        ] {
            for (process_variance, observation_variance) in [(0.4, 0.7), (1e-6, 0.3), (2.0, 1e-4)] {
                let filter = LinearGaussianStateSpace::local_level(
                    process_variance,
                    observation_variance,
                    -0.1,
                    1.2,
                )
                .unwrap()
                .filter(&observations)
                .unwrap();
                let marginal = local_level_marginal(
                    &observations,
                    -0.1,
                    1.2,
                    process_variance,
                    observation_variance,
                );
                let expected_mean = filter.filtered_means.last().unwrap()[0];
                let expected_variance = filter.filtered_covariances.last().unwrap()[0];
                for (actual, expected) in [
                    (marginal.log_likelihood, filter.log_likelihood),
                    (marginal.terminal_mean, expected_mean),
                    (marginal.terminal_variance, expected_variance),
                ] {
                    assert!(
                        (actual - expected).abs() <= 1e-11 * expected.abs().max(1.0),
                        "{actual} against {expected}"
                    );
                }
            }
        }
        let broken = local_level_marginal(&[1e200, 0.0], 0.0, 1.0, 1.0, 1e-3);
        assert_eq!(broken.log_likelihood, f64::NEG_INFINITY);
    }
}
