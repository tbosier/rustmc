//! Conjugate Bayesian structural seasonal local-level inference.
//!
//! The latent state uses sum-to-zero dummy seasonality with one level and
//! `period - 1` seasonal states. Each time step has one level innovation and
//! one seasonal innovation; their variances and the observation variance have
//! inverse-gamma priors. Missing observations retain their calendar positions.
//!
//! Every fit integrates the states out: each inferred parameter in turn takes
//! one slice-sampling step on its conditional given the others, whose
//! likelihood is an exact Kalman filter likelihood. With independent
//! observation noise ([`ObservationNoise::Iid`], the default) the parameters
//! are the three variances, and a retained draw adds the terminal state from
//! its filtered distribution.
//!
//! With MA(1) observation noise ([`ObservationNoise::Ma1`]) the error is
//! `e[t] = eps[t] + coefficient * eps[t - 1]`, with `eps[t]` independent of
//! variance `observation_variance` and the coefficient strictly between -1
//! and 1 under a [`ShiftedBetaPrior`]. The coefficient takes a slice step of
//! its own, and the likelihood is that of [`crate::seasonal_ma1`]. A
//! retained draw adds the terminal state and the terminal noise innovation
//! `eps[T - 1]`, drawn jointly from their filtered distribution, which the
//! forecast needs: the first future error is `eps[T] + coefficient eps[T - 1]`.

use crate::diagnostics::{
    fit_warnings, DiagnosticsReport, FitWarning, InitialStateCheck, SamplerTelemetry,
};
use crate::forecast_common::{
    check_forecast_size, in_open_unit_interval, invalid_config, numerical, overdispersed_positive,
    overdispersed_unit_interval, path_means, path_quantiles, require_finite_observations,
    run_gibbs_chains, simulate_draws, slice_sample_positive, slice_sample_unit_interval,
    split_paths, standard_normal, validate_positive_variance, BayesianForecastError, DrawValues,
    ForecastQuantile, GibbsSchedule, InverseGammaPrior, ShiftedBetaPrior,
    SEASONAL_FIT_SEED_DOMAIN as FIT_SEED_DOMAIN,
    SEASONAL_FORECAST_SEED_DOMAIN as FORECAST_SEED_DOMAIN,
};
use crate::forecast_diagnostics::parameter_diagnostics;
use crate::marginal_filter::{slice_sweep, state_stream, MarginalFilter};
use crate::prior_conflict::{
    check_initial_state, check_seed, conflict_warning, widened_covariance, Drawn, Precisions,
    StateLabel, Sweeps,
};
use crate::seasonal_ma1::{Ma1Parameters, SeasonalMa1Filter};
use crate::seeding::data_seed;
use crate::state_space::LinearGaussianStateSpace;

/// How fit warnings name the independent-noise sampler.
pub const SAMPLER_NAME: &str = "Gibbs over variances with states integrated out (slice steps)";

/// How fit warnings name the MA(1)-noise sampler.
pub const MA1_SAMPLER_NAME: &str =
    "Gibbs over variances and MA(1) coefficient with states integrated out (slice steps)";

/// The observation noise of a seasonal local-level model.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ObservationNoise {
    /// Independent `Normal(0, observation_variance)` errors.
    #[default]
    Iid,
    /// MA(1) errors `eps[t] + coefficient * eps[t - 1]` with
    /// `eps[t] ~ Normal(0, observation_variance)` independent, including the
    /// pre-sample `eps[-1]`, and the coefficient in (-1, 1).
    Ma1 { coefficient_prior: ShiftedBetaPrior },
}

#[derive(Debug, Clone)]
pub struct BayesianSeasonalLocalLevelConfig {
    pub period: usize,
    pub initial_level: f64,
    pub initial_seasonal_effects: Vec<f64>,
    pub initial_level_variance: f64,
    pub initial_seasonal_variance: f64,
    pub level_variance_prior: InverseGammaPrior,
    pub seasonal_variance_prior: InverseGammaPrior,
    /// The prior on the variance of each independent error, or under MA(1)
    /// noise on the variance of each innovation `eps[t]`.
    pub observation_variance_prior: InverseGammaPrior,
    pub observation_noise: ObservationNoise,
    pub num_chains: usize,
    pub num_warmup: usize,
    pub num_draws: usize,
    pub thinning: usize,
    pub seed: u64,
}

impl BayesianSeasonalLocalLevelConfig {
    fn validate(&self) -> Result<GibbsSchedule, BayesianForecastError> {
        if self.period < 2 {
            return Err(invalid_config("seasonal period must be at least 2"));
        }
        if self.initial_seasonal_effects.len() != self.period {
            return Err(invalid_config(format!(
                "initial seasonal effects have {} entries; expected {}",
                self.initial_seasonal_effects.len(),
                self.period
            )));
        }
        if !self.initial_level.is_finite()
            || self
                .initial_seasonal_effects
                .iter()
                .any(|effect| !effect.is_finite())
        {
            return Err(invalid_config(
                "initial level and seasonal effects must be finite",
            ));
        }
        let scale = self
            .initial_seasonal_effects
            .iter()
            .map(|effect| effect.abs())
            .sum::<f64>()
            .max(1.0);
        let sum = self.initial_seasonal_effects.iter().sum::<f64>();
        if sum.abs() > 1e-10 * scale {
            return Err(invalid_config("initial seasonal effects must sum to zero"));
        }
        if !self.initial_level_variance.is_finite() || self.initial_level_variance <= 0.0 {
            return Err(invalid_config(
                "initial level variance must be finite and strictly positive",
            ));
        }
        if !self.initial_seasonal_variance.is_finite() || self.initial_seasonal_variance <= 0.0 {
            return Err(invalid_config(
                "initial seasonal variance must be finite and strictly positive",
            ));
        }
        for (name, prior) in [
            ("level-variance prior", self.level_variance_prior),
            ("seasonal-variance prior", self.seasonal_variance_prior),
            (
                "observation-variance prior",
                self.observation_variance_prior,
            ),
        ] {
            prior.validate(name)?;
        }
        if let ObservationNoise::Ma1 { coefficient_prior } = self.observation_noise {
            coefficient_prior.validate("MA(1) coefficient prior")?;
        }
        GibbsSchedule::new(
            self.num_chains,
            self.num_warmup,
            self.num_draws,
            self.thinning,
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeasonalLocalLevelPosteriorDraw {
    pub level_variance: f64,
    pub seasonal_variance: f64,
    pub observation_variance: f64,
    /// State at the final observed time: level followed by seasonal history.
    pub terminal_state: Vec<f64>,
    /// The MA(1) coefficient and terminal innovation; `None` for independent
    /// noise.
    pub ma1: Option<Ma1NoiseDraw>,
}

impl DrawValues for SeasonalLocalLevelPosteriorDraw {
    fn values(&self) -> Vec<f64> {
        let variances = [
            self.level_variance,
            self.seasonal_variance,
            self.observation_variance,
        ];
        let noise = self.ma1.map(|n| [n.coefficient, n.terminal_innovation]);
        let noise = noise.as_ref().map_or(&[][..], |values| values);
        [&variances[..], &self.terminal_state, noise].concat()
    }
}

/// The MA(1) part of a posterior draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ma1NoiseDraw {
    pub coefficient: f64,
    /// The last in-sample noise innovation `eps[T - 1]`, drawn jointly with
    /// the terminal state.
    pub terminal_innovation: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeasonalLocalLevelPosterior {
    pub period: usize,
    pub chains: Vec<Vec<SeasonalLocalLevelPosteriorDraw>>,
    /// How far the data put the initial state from its prior, which
    /// [`Self::warnings`] reads; `None` if that could not be computed.
    pub initial_state: Option<InitialStateCheck>,
}

/// The initial state's coordinates and the arguments that set their priors.
/// Seasonal state `k`, newest first, holds effect `period - k` of the cycle.
pub(crate) fn seasonal_label(period: usize, state: usize) -> StateLabel {
    if state == 0 {
        StateLabel::new("initial level", "initial_level", "initial_level_variance")
    } else {
        let effect = period - state;
        StateLabel {
            caveat: ", with the effects still summing to 0,",
            ..StateLabel::new(
                &format!("initial seasonal effect {effect}"),
                &format!("initial_seasonal_effects[{effect}]"),
                "initial_seasonal_variance",
            )
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeasonalPosteriorPredictiveForecast {
    pub level_paths: Vec<Vec<Vec<f64>>>,
    pub seasonal_paths: Vec<Vec<Vec<f64>>>,
    pub observation_paths: Vec<Vec<Vec<f64>>>,
    pub cumulative_observation_paths: Vec<Vec<Vec<f64>>>,
    /// Under MA(1) noise, the part of the first future error already known
    /// at the forecast origin, `coefficient * eps[T - 1]`, per `[chain][draw]`;
    /// `None` for independent noise.
    pub carried_noise: Option<Vec<Vec<f64>>>,
}

impl SeasonalLocalLevelPosterior {
    /// Whether the draws carry MA(1) noise, read off the first draw.
    pub fn is_ma1(&self) -> bool {
        self.chains
            .first()
            .and_then(|chain| chain.first())
            .is_some_and(|draw| draw.ma1.is_some())
    }

    /// The sampler that produced the draws.
    pub fn sampler_name(&self) -> &'static str {
        if self.is_ma1() {
            MA1_SAMPLER_NAME
        } else {
            SAMPLER_NAME
        }
    }

    pub fn diagnostics(&self) -> DiagnosticsReport {
        let ma1 = self.is_ma1();
        let mut names = vec![
            "level_variance".into(),
            "seasonal_variance".into(),
            "observation_variance".into(),
        ];
        if ma1 {
            names.push("ma_coefficient".into());
        }
        names.push("terminal_level".into());
        names.extend((1..self.period).map(|i| format!("terminal_seasonal[{}]", i - 1)));
        if ma1 {
            names.push("terminal_noise_innovation".into());
        }
        let samples = self
            .chains
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|d| {
                        let mut values = vec![
                            d.level_variance,
                            d.seasonal_variance,
                            d.observation_variance,
                        ];
                        // A draw without the MA(1) part in an MA(1) posterior
                        // reads as NaN, which the diagnostics report.
                        if ma1 {
                            values.push(d.ma1.map_or(f64::NAN, |noise| noise.coefficient));
                        }
                        values.extend_from_slice(&d.terminal_state);
                        if ma1 {
                            values.push(d.ma1.map_or(f64::NAN, |noise| noise.terminal_innovation));
                        }
                        values
                    })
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
                sampler: self.sampler_name(),
                constant: &[],
            },
        );
        warnings.extend(conflict_warning(
            self.initial_state.as_ref(),
            "first observation",
            |state| seasonal_label(self.period, state),
        ));
        warnings
    }

    pub fn forecast(
        &self,
        horizon: usize,
        seed: u64,
    ) -> Result<SeasonalPosteriorPredictiveForecast, BayesianForecastError> {
        if horizon == 0 {
            return Err(invalid_config("forecast horizon must be positive"));
        }
        if self.period < 2 || self.chains.is_empty() || self.chains.iter().any(Vec::is_empty) {
            return Err(invalid_config(
                "posterior must contain a valid period and non-empty chains",
            ));
        }
        let ma1 = self.is_ma1();
        // Four paths per draw, and under MA(1) noise the carried noise,
        // counted conservatively as a fifth.
        let paths = if ma1 { 5 } else { 4 };
        check_forecast_size("seasonal forecast", &self.chains, horizon, paths)?;
        let per_draw = simulate_draws(
            &self.chains,
            seed,
            FORECAST_SEED_DOMAIN,
            |_, _, draw: &SeasonalLocalLevelPosteriorDraw, rng| {
                validate_positive_variance("level", draw.level_variance)?;
                validate_positive_variance("seasonal", draw.seasonal_variance)?;
                validate_positive_variance("observation", draw.observation_variance)?;
                if draw.terminal_state.len() != self.period
                    || draw.terminal_state.iter().any(|value| !value.is_finite())
                {
                    return Err(numerical("posterior terminal seasonal state is invalid"));
                }
                if draw.ma1.is_some() != ma1 {
                    return Err(invalid_config(
                        "posterior draws must all have MA(1) noise or all independent noise",
                    ));
                }
                // The noise innovation of the previous step; under MA(1)
                // noise the first step's error carries `coefficient` times
                // the last in-sample innovation.
                let mut previous_innovation = 0.0;
                if let Some(noise) = draw.ma1 {
                    if !in_open_unit_interval(noise.coefficient)
                        || !noise.terminal_innovation.is_finite()
                    {
                        return Err(numerical("posterior MA(1) noise draw is invalid"));
                    }
                    previous_innovation = noise.terminal_innovation;
                }
                let mut state = draw.terminal_state.clone();
                let mut levels = Vec::with_capacity(horizon);
                let mut seasonals = Vec::with_capacity(horizon);
                let mut observations = Vec::with_capacity(horizon);
                let mut cumulative = Vec::with_capacity(horizon);
                let mut running_sum = 0.0;
                for _ in 0..horizon {
                    let next_level = state[0] + standard_normal(rng) * draw.level_variance.sqrt();
                    let next_seasonal = next_seasonal_mean(state[1..].iter())
                        + standard_normal(rng) * draw.seasonal_variance.sqrt();
                    for index in (2..self.period).rev() {
                        state[index] = state[index - 1];
                    }
                    state[0] = next_level;
                    state[1] = next_seasonal;
                    let observation = match draw.ma1 {
                        None => {
                            next_level
                                + next_seasonal
                                + standard_normal(rng) * draw.observation_variance.sqrt()
                        }
                        Some(noise) => {
                            let innovation =
                                standard_normal(rng) * draw.observation_variance.sqrt();
                            let error = innovation + noise.coefficient * previous_innovation;
                            previous_innovation = innovation;
                            next_level + next_seasonal + error
                        }
                    };
                    running_sum += observation;
                    if !observation.is_finite() || !running_sum.is_finite() {
                        return Err(numerical("seasonal forecast simulation overflowed"));
                    }
                    levels.push(next_level);
                    seasonals.push(next_seasonal);
                    observations.push(observation);
                    cumulative.push(running_sum);
                }
                Ok([levels, seasonals, observations, cumulative])
            },
        )?;
        let [level_paths, seasonal_paths, observation_paths, cumulative_observation_paths] =
            split_paths(per_draw);
        let carried_noise = ma1.then(|| {
            self.chains
                .iter()
                .map(|chain| {
                    chain
                        .iter()
                        .map(|draw| {
                            draw.ma1
                                .map_or(0.0, |noise| noise.coefficient * noise.terminal_innovation)
                        })
                        .collect()
                })
                .collect()
        });
        Ok(SeasonalPosteriorPredictiveForecast {
            level_paths,
            seasonal_paths,
            observation_paths,
            cumulative_observation_paths,
            carried_noise,
        })
    }
}

impl SeasonalPosteriorPredictiveForecast {
    pub fn horizon(&self) -> usize {
        self.observation_paths
            .first()
            .and_then(|chain| chain.first())
            .map_or(0, Vec::len)
    }

    /// The expected observation of each path given its draw and its future
    /// states: level plus seasonal effect, plus under MA(1) noise the carried
    /// `coefficient * eps[T - 1]` at the first step. Later steps' errors are
    /// all future noise, with mean zero.
    pub fn mean_paths(&self) -> Vec<Vec<Vec<f64>>> {
        self.level_paths
            .iter()
            .zip(&self.seasonal_paths)
            .enumerate()
            .map(|(chain, (levels, seasonals))| {
                levels
                    .iter()
                    .zip(seasonals)
                    .enumerate()
                    .map(|(draw, (level, seasonal))| {
                        let mut means: Vec<f64> =
                            level.iter().zip(seasonal).map(|(a, b)| a + b).collect();
                        if let (Some(carried), Some(first)) =
                            (&self.carried_noise, means.first_mut())
                        {
                            // A carried term missing from a hand-built
                            // forecast shows as NaN rather than a panic.
                            *first += carried
                                .get(chain)
                                .and_then(|draws| draws.get(draw))
                                .copied()
                                .unwrap_or(f64::NAN);
                        }
                        means
                    })
                    .collect()
            })
            .collect()
    }

    pub fn level_means(&self) -> Result<Vec<f64>, BayesianForecastError> {
        path_means(&self.level_paths)
    }
    pub fn seasonal_means(&self) -> Result<Vec<f64>, BayesianForecastError> {
        path_means(&self.seasonal_paths)
    }
    pub fn observation_means(&self) -> Result<Vec<f64>, BayesianForecastError> {
        path_means(&self.observation_paths)
    }
    pub fn cumulative_observation_means(&self) -> Result<Vec<f64>, BayesianForecastError> {
        path_means(&self.cumulative_observation_paths)
    }
    pub fn level_quantiles(
        &self,
        p: &[f64],
    ) -> Result<Vec<ForecastQuantile>, BayesianForecastError> {
        path_quantiles(&self.level_paths, p)
    }
    pub fn seasonal_quantiles(
        &self,
        p: &[f64],
    ) -> Result<Vec<ForecastQuantile>, BayesianForecastError> {
        path_quantiles(&self.seasonal_paths, p)
    }
    pub fn observation_quantiles(
        &self,
        p: &[f64],
    ) -> Result<Vec<ForecastQuantile>, BayesianForecastError> {
        path_quantiles(&self.observation_paths, p)
    }
    pub fn cumulative_observation_quantiles(
        &self,
        p: &[f64],
    ) -> Result<Vec<ForecastQuantile>, BayesianForecastError> {
        path_quantiles(&self.cumulative_observation_paths, p)
    }
}

/// The mean of the next seasonal state: minus the sum of the previous
/// `period - 1`, added newest first. The forecast and the MA(1) filter both
/// call it, so the same state gives the same prediction in both.
pub(crate) fn next_seasonal_mean<'a>(newest_first: impl Iterator<Item = &'a f64>) -> f64 {
    -newest_first.sum::<f64>()
}

pub fn fit_bayesian_seasonal_local_level(
    observations: &[f64],
    config: &BayesianSeasonalLocalLevelConfig,
) -> Result<SeasonalLocalLevelPosterior, BayesianForecastError> {
    let mut posterior = sample_posterior(observations, config)?;
    posterior.initial_state = check_prior(observations, config);
    Ok(posterior)
}

/// The model the check of the initial state filters, and the coordinates whose
/// innovation variances [`drawn`] gives.
///
/// MA(1) noise of coefficient `c` and innovation variance `r` has the
/// autocovariances of independent noise of variance `r (1 - |c|)^2` plus
/// `e[t] + sign(c) e[t - 1]` with `e` of variance `r |c|`. That is two more
/// states, `e[t]` and `e[t - 1]`, for each sign, of which one pair has
/// variance 0. The first observation's `e[-1]` is not a state but part of its
/// independent noise, so the pairs start at 0, or as near as a positive
/// definite covariance allows.
fn check_model(
    config: &BayesianSeasonalLocalLevelConfig,
) -> Option<(LinearGaussianStateSpace, Vec<usize>)> {
    let d = config.period;
    let model = LinearGaussianStateSpace::seasonal_local_level(
        d,
        1.0,
        1.0,
        1.0,
        config.initial_level,
        config.initial_seasonal_effects.clone(),
        config.initial_level_variance,
        config.initial_seasonal_variance,
    )
    .ok()?;
    if matches!(config.observation_noise, ObservationNoise::Iid) {
        return Some((model, vec![0, 1]));
    }
    let n = d + 4;
    let extend = |matrix: &[f64]| {
        let mut wide = vec![0.0; n * n];
        for (row, wide_row) in matrix.chunks(d).zip(wide.chunks_mut(n)) {
            wide_row[..d].copy_from_slice(row);
        }
        wide
    };
    let mut transition = extend(model.transition());
    let mut initial = extend(model.initial_covariance());
    for pair in [d, d + 2] {
        transition[(pair + 1) * n + pair] = 1.0;
        initial[pair * n + pair] = f64::MIN_POSITIVE;
        initial[(pair + 1) * n + pair + 1] = f64::MIN_POSITIVE;
    }
    let model = LinearGaussianStateSpace::new(
        n,
        transition,
        [model.observation(), &[1.0, 1.0, 1.0, -1.0]].concat(),
        extend(model.process_covariance()),
        1.0,
        [model.initial_mean(), &[0.0; 4]].concat(),
        initial,
    )
    .ok()?;
    Some((model, vec![0, 1, d, d + 2]))
}

/// One draw in the terms of [`check_model`].
fn drawn(draw: &SeasonalLocalLevelPosteriorDraw) -> Drawn {
    let mut variances = vec![draw.level_variance, draw.seasonal_variance];
    let Some(noise) = &draw.ma1 else {
        return Drawn {
            variances,
            noise: draw.observation_variance,
            precisions: Precisions::One,
        };
    };
    let (size, rest) = (noise.coefficient.abs(), 1.0 - noise.coefficient.abs());
    let shared = draw.observation_variance * size;
    variances.extend(if noise.coefficient < 0.0 {
        [0.0, shared]
    } else {
        [shared, 0.0]
    });
    Drawn {
        variances,
        noise: draw.observation_variance * rest * rest,
        precisions: Precisions::First(rest * rest / (rest * rest + size)),
    }
}

/// Compare the initial level and seasonal effects the data imply with their
/// prior.
fn check_prior(y: &[f64], config: &BayesianSeasonalLocalLevelConfig) -> Option<InitialStateCheck> {
    let (model, inferred) = check_model(config)?;
    let (period, n) = (config.period, model.dimension());
    let mut widened = widened_covariance(y, &model, period);
    // The model gives every effect one variance.
    let widest = (1..period).map(|k| widened[k * n + k]).fold(0.0, f64::max);
    for k in 1..period {
        widened[k * n + k] = widest;
    }
    let refit = |sweeps: Sweeps| {
        let widened = BayesianSeasonalLocalLevelConfig {
            initial_level_variance: widened[0],
            initial_seasonal_variance: widest,
            num_chains: 1,
            num_warmup: sweeps.warmup,
            num_draws: sweeps.draws,
            thinning: 1,
            seed: check_seed(config.seed),
            ..config.clone()
        };
        let draws = sample_posterior(y, &widened).ok()?.chains.pop()?;
        Some(draws.iter().map(drawn).collect())
    };
    check_initial_state(y, &model, &widened, &inferred, period, refit)
}

/// Fit without the check of the initial state.
fn sample_posterior(
    observations: &[f64],
    config: &BayesianSeasonalLocalLevelConfig,
) -> Result<SeasonalLocalLevelPosterior, BayesianForecastError> {
    let schedule = config.validate()?;
    // Level, seasonal and observation variances.
    require_finite_observations(observations, 3, "seasonal local-level")?;
    if let ObservationNoise::Ma1 { coefficient_prior } = config.observation_noise {
        return fit_ma1(observations, config, coefficient_prior, &schedule);
    }
    // A chain's filter holds two square roots of the state covariance and a
    // few vectors, whatever the length of the series.
    schedule.check_fit_size(
        "seasonal fit",
        &[config.period + 3],
        &[config.period, config.period, 3],
    )?;
    let model = LinearGaussianStateSpace::seasonal_local_level(
        config.period,
        config.level_variance_prior.mode(),
        config.seasonal_variance_prior.mode(),
        config.observation_variance_prior.mode(),
        config.initial_level,
        config.initial_seasonal_effects.clone(),
        config.initial_level_variance,
        config.initial_seasonal_variance,
    )
    .map_err(|error| numerical(format!("could not build seasonal state model: {error}")))?;
    // The level (0) and newest seasonal (1) innovation variances are inferred.
    let filter = MarginalFilter::new(&model, &[0, 1])
        .map_err(|error| numerical(format!("could not build seasonal filter: {error}")))?;
    let priors = [
        config.level_variance_prior,
        config.seasonal_variance_prior,
        config.observation_variance_prior,
    ];
    let slice_priors = priors.map(|prior| Some(prior.into()));
    let chains = run_gibbs_chains(
        &schedule,
        data_seed(config.seed, observations.iter().copied()),
        FIT_SEED_DOMAIN,
        |rng| {
            Ok::<_, BayesianForecastError>((
                filter.clone(),
                priors.map(|prior| overdispersed_positive(prior.mode(), rng)),
            ))
        },
        |(filter, variances), rng, retain| {
            let mut log_likelihood = |variances: &[f64]| {
                filter.log_likelihood(observations, &variances[..2], variances[2], None)
            };
            slice_sweep(variances, &slice_priors, &mut log_likelihood, rng)?;
            let mut state_rng = state_stream(rng);
            if !retain {
                return Ok(None);
            }
            // Leaves the filter at its terminal distribution.
            log_likelihood(variances);
            let terminal_state = filter
                .sample_terminal(&mut state_rng)
                .map_err(|error| numerical(format!("seasonal terminal draw failed: {error}")))?;
            let [level_variance, seasonal_variance, observation_variance] = *variances;
            Ok(Some(SeasonalLocalLevelPosteriorDraw {
                level_variance,
                seasonal_variance,
                observation_variance,
                terminal_state,
                ma1: None,
            }))
        },
    )?;
    Ok(SeasonalLocalLevelPosterior {
        period: config.period,
        chains,
        initial_state: None,
    })
}

/// One MA(1) chain's position and its filter's buffers.
struct Ma1Chain {
    /// Level, seasonal and observation (innovation) variances.
    variances: [f64; 3],
    coefficient: f64,
    filter: SeasonalMa1Filter,
}

impl Ma1Chain {
    fn parameters(&self) -> Ma1Parameters {
        let [level_variance, seasonal_variance, innovation_variance] = self.variances;
        Ma1Parameters {
            level_variance,
            seasonal_variance,
            innovation_variance,
            coefficient: self.coefficient,
        }
    }
}

/// Fit the MA(1)-noise model by Gibbs sampling over the three variances and
/// the coefficient with the states integrated out.
///
/// Each sweep updates the level, seasonal and observation variances and then
/// the coefficient, each by one slice-sampling step on its conditional given
/// the other three, `prior(q) * p(y | q, others)`, where `p(y | ...)` is the
/// exact Kalman filter likelihood with every state and noise innovation
/// integrated out. No update conditions on the states, so the variances do not
/// inherit the states' autocorrelation. A retained draw adds `[x[T - 1], eps[T - 1]]`
/// from the filter's last filtered distribution.
fn fit_ma1(
    observations: &[f64],
    config: &BayesianSeasonalLocalLevelConfig,
    coefficient_prior: ShiftedBetaPrior,
    schedule: &GibbsSchedule,
) -> Result<SeasonalLocalLevelPosterior, BayesianForecastError> {
    // Errors two or more steps apart share no innovation, so without two
    // neighboring observed values the likelihood depends on the coefficient
    // only through its square: the data cannot tell its sign, and its size is
    // confounded with the observation variance.
    if !observations
        .windows(2)
        .any(|pair| !pair[0].is_nan() && !pair[1].is_nan())
    {
        return Err(BayesianForecastError::InvalidObservations(
            "MA(1) observation noise needs at least two neighboring observed values; \
             with every observed value isolated by missing ones the data carry no \
             information about the sign of the coefficient"
                .into(),
        ));
    }
    // Per draw: three variances, the coefficient, the state and the
    // innovation. A chain's filter holds one square root of the augmented
    // state's covariance, with a row and column for the previous innovation.
    let width = config.period + 2;
    schedule.check_fit_size("seasonal MA(1) fit", &[config.period + 5], &[width, width])?;
    let priors = [
        config.level_variance_prior,
        config.seasonal_variance_prior,
        config.observation_variance_prior,
    ];
    let filter = SeasonalMa1Filter::new(
        config.period,
        config.initial_level,
        &config.initial_seasonal_effects,
        config.initial_level_variance,
        config.initial_seasonal_variance,
    );
    let chains = run_gibbs_chains(
        schedule,
        data_seed(config.seed, observations.iter().copied()),
        FIT_SEED_DOMAIN,
        |rng| {
            Ok::<_, BayesianForecastError>(Ma1Chain {
                variances: priors.map(|prior| overdispersed_positive(prior.mode(), rng)),
                coefficient: overdispersed_unit_interval(coefficient_prior.mean(), rng),
                filter: filter.clone(),
            })
        },
        |chain, rng, retain| {
            for (index, prior) in priors.iter().enumerate() {
                let others = chain.parameters();
                let filter = &mut chain.filter;
                chain.variances[index] = slice_sample_positive(
                    chain.variances[index],
                    |candidate| {
                        let mut trial = others;
                        match index {
                            0 => trial.level_variance = candidate,
                            1 => trial.seasonal_variance = candidate,
                            _ => trial.innovation_variance = candidate,
                        }
                        prior.log_density(candidate) + filter.log_likelihood(observations, trial)
                    },
                    rng,
                )?;
            }
            let others = chain.parameters();
            let filter = &mut chain.filter;
            chain.coefficient = slice_sample_unit_interval(
                chain.coefficient,
                |candidate| {
                    coefficient_prior.log_density(candidate)
                        + filter.log_likelihood(
                            observations,
                            Ma1Parameters {
                                coefficient: candidate,
                                ..others
                            },
                        )
                },
                rng,
            )?;
            if !retain {
                return Ok(None);
            }
            let parameters = chain.parameters();
            let (terminal_state, terminal_innovation) =
                chain
                    .filter
                    .sample_terminal(observations, parameters, rng)?;
            let [level_variance, seasonal_variance, observation_variance] = chain.variances;
            Ok(Some(SeasonalLocalLevelPosteriorDraw {
                level_variance,
                seasonal_variance,
                observation_variance,
                terminal_state,
                ma1: Some(Ma1NoiseDraw {
                    coefficient: chain.coefficient,
                    terminal_innovation,
                }),
            }))
        },
    )?;
    Ok(SeasonalLocalLevelPosterior {
        period: config.period,
        chains,
        initial_state: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> BayesianSeasonalLocalLevelConfig {
        BayesianSeasonalLocalLevelConfig {
            period: 4,
            initial_level: 5.0,
            initial_seasonal_effects: vec![1.0, -0.5, -0.25, -0.25],
            initial_level_variance: 4.0,
            initial_seasonal_variance: 2.0,
            level_variance_prior: InverseGammaPrior::new(3.0, 0.2).unwrap(),
            seasonal_variance_prior: InverseGammaPrior::new(3.0, 0.1).unwrap(),
            observation_variance_prior: InverseGammaPrior::new(3.0, 0.5).unwrap(),
            observation_noise: ObservationNoise::Iid,
            num_chains: 2,
            num_warmup: 30,
            num_draws: 40,
            thinning: 1,
            seed: 7,
        }
    }

    /// The prior check reads MA(1) noise as more states.
    #[test]
    fn noise_written_as_states_has_the_likelihood_of_the_ma1_filter() {
        let mut config = config();
        config.observation_noise = ObservationNoise::Ma1 {
            coefficient_prior: ShiftedBetaPrior::new(2.0, 2.0).unwrap(),
        };
        let y = [6.0, 4.0, f64::NAN, 7.5, 5.0, 9.0, 3.0, 4.5];
        let (model, inferred) = check_model(&config).unwrap();
        let mut states = MarginalFilter::new(&model, &inferred).unwrap();
        let mut filter = SeasonalMa1Filter::new(
            config.period,
            config.initial_level,
            &config.initial_seasonal_effects,
            config.initial_level_variance,
            config.initial_seasonal_variance,
        );
        // The two may differ by a constant.
        let mut offset = None;
        for coefficient in [0.6, -0.7, 0.0, 0.99] {
            for innovation_variance in [0.3, 2.0] {
                let draw = SeasonalLocalLevelPosteriorDraw {
                    level_variance: 0.4,
                    seasonal_variance: 0.1,
                    observation_variance: innovation_variance,
                    terminal_state: Vec::new(),
                    ma1: Some(Ma1NoiseDraw {
                        coefficient,
                        terminal_innovation: 0.0,
                    }),
                };
                let drawn = drawn(&draw);
                let precisions: Vec<f64> = (0..y.len()).map(|t| drawn.precision(t)).collect();
                let extended =
                    states.log_likelihood(&y, &drawn.variances, drawn.noise, Some(&precisions));
                let direct = filter.log_likelihood(
                    &y,
                    Ma1Parameters {
                        level_variance: 0.4,
                        seasonal_variance: 0.1,
                        innovation_variance,
                        coefficient,
                    },
                );
                let difference = extended - direct;
                let first = *offset.get_or_insert(difference);
                assert!(
                    (difference - first).abs() < 1e-9,
                    "{coefficient} {innovation_variance}: {difference} against {first}"
                );
            }
        }
    }

    #[test]
    fn fit_and_forecast_are_seeded_coherent_and_support_missing_values() {
        let observations = [
            6.0,
            4.6,
            4.8,
            4.9,
            6.1,
            f64::NAN,
            4.7,
            5.0,
            6.2,
            4.7,
            4.9,
            5.1,
        ];
        let first = fit_bayesian_seasonal_local_level(&observations, &config()).unwrap();
        let second = fit_bayesian_seasonal_local_level(&observations, &config()).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.chains.len(), 2);
        assert!(first.chains.iter().all(|chain| chain.len() == 40));
        for draw in first.chains.iter().flatten() {
            assert!(draw.level_variance > 0.0);
            assert!(draw.seasonal_variance > 0.0);
            assert!(draw.observation_variance > 0.0);
            assert_eq!(draw.terminal_state.len(), 4);
        }

        let forecast = first.forecast(8, 9).unwrap();
        assert_eq!(forecast, first.forecast(8, 9).unwrap());
        assert_eq!(forecast.horizon(), 8);
        for chain in &forecast.observation_paths {
            assert!(chain.iter().all(|path| path.len() == 8));
        }
        for (observations, cumulative) in forecast
            .observation_paths
            .iter()
            .flatten()
            .zip(forecast.cumulative_observation_paths.iter().flatten())
        {
            let mut running = 0.0;
            for (observation, cumulative) in observations.iter().zip(cumulative) {
                running += observation;
                assert_eq!(*cumulative, running);
            }
        }
    }

    #[test]
    fn validation_requires_finite_data_and_sum_to_zero_effects() {
        // One finite observation per inferred variance: three.
        assert!(fit_bayesian_seasonal_local_level(&[0.0; 3], &config()).is_ok());
        assert!(matches!(
            fit_bayesian_seasonal_local_level(&[0.0, f64::NAN, 0.0, f64::NAN], &config()),
            Err(BayesianForecastError::InvalidObservations(_))
        ));
        let mut invalid_config = config();
        invalid_config.initial_seasonal_effects[0] += 1.0;
        assert!(matches!(
            fit_bayesian_seasonal_local_level(&[0.0; 12], &invalid_config),
            Err(BayesianForecastError::InvalidConfiguration(_))
        ));
        assert!(matches!(
            fit_bayesian_seasonal_local_level(&[0.0, f64::NAN], &config()),
            Err(BayesianForecastError::InvalidObservations(_))
        ));
    }

    /// The draws against moments of the exact joint posterior. Given the three
    /// variances, the model is the textbook dummy seasonal: the level is a
    /// random walk, the new seasonal effect is minus the sum of the previous
    /// `period - 1` plus an innovation, and each observation is level plus
    /// effect plus error. Written from that definition, without the
    /// state-space matrices or filter the sampler uses. The initial effects are
    /// placed as documented, one cycle in forecast order: their expected value
    /// at step `t` is `initial_seasonal_effects[t % period]`. The initial
    /// states' independence and variances follow `seasonal_local_level`, so
    /// this test does not check them.
    #[test]
    fn draws_match_the_exact_posterior_of_every_variance_and_the_terminal_state() {
        use crate::exact_reference::TermVariance::{Fixed, Inferred};
        use crate::exact_reference::{
            assert_matches, exact_posterior, seed_offset, Axis, Linear, LinearGaussianModel,
        };
        use rand::SeedableRng;

        let period = 4;
        let steps = 16;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1301);
        let mut level = 5.0;
        let mut effects = vec![1.2, -0.3, -0.9];
        let mut observations = Vec::with_capacity(steps);
        for _ in 0..steps {
            level += standard_normal(&mut rng) * 0.4;
            let effect = -effects.iter().sum::<f64>() + standard_normal(&mut rng) * 0.2;
            effects.insert(0, effect);
            effects.pop();
            observations.push(level + effect + standard_normal(&mut rng) * 0.5);
        }
        observations[5] = f64::NAN;
        // The three priors differ in shape as well as scale, so an update
        // that reads another variance's prior shows.
        let config = BayesianSeasonalLocalLevelConfig {
            seasonal_variance_prior: InverseGammaPrior::new(4.0, 0.15).unwrap(),
            observation_variance_prior: InverseGammaPrior::new(3.5, 0.6).unwrap(),
            num_chains: 4,
            num_warmup: 1000,
            num_draws: 25_000,
            seed: 7 + seed_offset(),
            ..config()
        };
        let initial = &config.initial_seasonal_effects;
        assert!(initial.iter().any(|&effect| effect != 0.0));

        // Terms: the initial level and `period - 1` initial effects, then one
        // level innovation, one seasonal innovation and one error per step.
        let mut terms = vec![Fixed(config.initial_level_variance)];
        terms.extend((1..period).map(|_| Fixed(config.initial_seasonal_variance)));
        terms.extend((0..steps).map(|_| Inferred(0)));
        terms.extend((0..steps).map(|_| Inferred(1)));
        terms.extend((0..steps).map(|_| Inferred(2)));
        let count = terms.len();
        let mut level = Linear {
            constant: config.initial_level,
            ..Linear::term(0, count)
        };
        // Newest first: effects[0] is the current effect. The effect `lag`
        // steps before the first observation belongs to step `-lag`, which is
        // step `period - lag` of the cycle.
        let mut effects = (1..period)
            .map(|lag| Linear {
                constant: initial[period - lag],
                ..Linear::term(lag, count)
            })
            .collect::<Vec<_>>();
        let mut observed = Vec::new();
        for (t, &value) in observations.iter().enumerate() {
            level = level.plus(&Linear::term(period + t, count));
            let effect = effects
                .iter()
                .fold(Linear::term(period + steps + t, count), |sum, previous| {
                    sum.scaled_plus(-1.0, previous)
                });
            assert!((effect.constant - initial[t % period]).abs() < 1e-12);
            effects.insert(0, effect);
            effects.pop();
            if value.is_finite() {
                let error = Linear::term(period + 2 * steps + t, count);
                observed.push((level.plus(&effects[0]).plus(&error), value));
            }
        }
        let model = LinearGaussianModel {
            terms,
            observed,
            latents: std::iter::once(level).chain(effects).collect(),
        };
        let priors = [
            config.level_variance_prior,
            config.seasonal_variance_prior,
            config.observation_variance_prior,
        ];
        let exact = exact_posterior(
            &model,
            &priors,
            &[
                Axis {
                    low: -6.0,
                    high: 2.0,
                    points: 55,
                },
                Axis {
                    low: -8.0,
                    high: 3.0,
                    points: 75,
                },
                Axis {
                    low: -6.0,
                    high: 3.0,
                    points: 61,
                },
            ],
        );

        let posterior = fit_bayesian_seasonal_local_level(&observations, &config).unwrap();
        let draws = |name: String, pick: &dyn Fn(&SeasonalLocalLevelPosteriorDraw) -> f64| {
            let chains = posterior
                .chains
                .iter()
                .map(|chain| chain.iter().map(pick).collect())
                .collect();
            (name, chains)
        };
        let mut all = vec![
            draws("level_variance".into(), &|d| d.level_variance),
            draws("seasonal_variance".into(), &|d| d.seasonal_variance),
            draws("observation_variance".into(), &|d| d.observation_variance),
        ];
        all.extend(
            (0..period).map(|i| draws(format!("terminal_state[{i}]"), &|d| d.terminal_state[i])),
        );
        assert_matches(&all, &exact, &priors);
    }

    fn ma1_config(coefficient_prior: ShiftedBetaPrior) -> BayesianSeasonalLocalLevelConfig {
        BayesianSeasonalLocalLevelConfig {
            observation_noise: ObservationNoise::Ma1 { coefficient_prior },
            ..config()
        }
    }

    /// A seasonal local level of period 4 with MA(1) noise, from its
    /// definition, with one sequence of standard normals.
    fn simulate_ma1(
        steps: usize,
        [level_variance, seasonal_variance, innovation_variance]: [f64; 3],
        coefficient: f64,
        seed: u64,
    ) -> Vec<f64> {
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut level = 5.0;
        let mut effects = vec![-0.25, -0.25, -0.5];
        let mut previous = standard_normal(&mut rng) * innovation_variance.sqrt();
        (0..steps)
            .map(|_| {
                level += standard_normal(&mut rng) * level_variance.sqrt();
                let effect = -effects.iter().sum::<f64>()
                    + standard_normal(&mut rng) * seasonal_variance.sqrt();
                effects.insert(0, effect);
                effects.pop();
                let innovation = standard_normal(&mut rng) * innovation_variance.sqrt();
                let error = innovation + coefficient * previous;
                previous = innovation;
                level + effect + error
            })
            .collect()
    }

    #[test]
    fn ma1_fit_and_forecast_are_seeded_and_carry_the_last_innovation() {
        let mut observations = simulate_ma1(24, [0.04, 0.01, 0.2], 0.6, 3);
        observations[5] = f64::NAN;
        let config = ma1_config(ShiftedBetaPrior::MA_COEFFICIENT_DEFAULT);
        let first = fit_bayesian_seasonal_local_level(&observations, &config).unwrap();
        assert_eq!(
            first,
            fit_bayesian_seasonal_local_level(&observations, &config).unwrap()
        );
        assert!(first.is_ma1());
        assert_eq!(first.sampler_name(), MA1_SAMPLER_NAME);
        assert!(first.chains.iter().all(|chain| chain.len() == 40));
        for draw in first.chains.iter().flatten() {
            let noise = draw.ma1.unwrap();
            assert!(noise.coefficient.abs() < 1.0 && noise.terminal_innovation.is_finite());
            assert_eq!(draw.terminal_state.len(), 4);
        }
        let names = first
            .diagnostics()
            .params
            .iter()
            .map(|row| row.name.clone())
            .collect::<Vec<_>>();
        assert_eq!(names[3], "ma_coefficient");
        assert_eq!(names.last().unwrap(), "terminal_noise_innovation");
        assert_eq!(names.len(), 3 + 1 + 4 + 1);
        assert!(first
            .warnings()
            .iter()
            .all(|warning| warning.code != crate::diagnostics::WarningCode::KnownLimitation));

        let forecast = first.forecast(6, 9).unwrap();
        assert_eq!(forecast, first.forecast(6, 9).unwrap());
        let carried = forecast.carried_noise.as_ref().unwrap();
        let means = forecast.mean_paths();
        for (chain, draws) in first.chains.iter().enumerate() {
            for (index, draw) in draws.iter().enumerate() {
                let noise = draw.ma1.unwrap();
                assert_eq!(
                    carried[chain][index],
                    noise.coefficient * noise.terminal_innovation
                );
                let level = &forecast.level_paths[chain][index];
                let seasonal = &forecast.seasonal_paths[chain][index];
                assert_eq!(
                    means[chain][index][0],
                    level[0] + seasonal[0] + carried[chain][index]
                );
                for step in 1..6 {
                    assert_eq!(means[chain][index][step], level[step] + seasonal[step]);
                }
            }
        }

        // Exog regression assumes independent errors and refuses MA(1).
        assert!(crate::bayesian_regression::RegressionConfig::from_seasonal(
            &config,
            crate::bayesian_regression::GaussianCoefficientPrior::new(vec![0.0], vec![1.0])
                .unwrap(),
        )
        .is_err());
        // Shapes below 1, or so large that the prior's mass sits closer to an
        // end than a coefficient can be represented, are refused.
        for (alpha, beta) in [(0.5, 2.0), (1e20, 1.0), (1.0, 2e6)] {
            let mut shape = config.clone();
            shape.observation_noise = ObservationNoise::Ma1 {
                coefficient_prior: ShiftedBetaPrior { alpha, beta },
            };
            assert!(matches!(
                fit_bayesian_seasonal_local_level(&observations, &shape),
                Err(BayesianForecastError::InvalidConfiguration(_))
            ));
        }
        // A diffuse initial state is accepted: the square-root filter keeps
        // its precision there.
        let diffuse = BayesianSeasonalLocalLevelConfig {
            initial_level_variance: 1e20,
            initial_seasonal_variance: 1e20,
            ..config.clone()
        };
        assert!(fit_bayesian_seasonal_local_level(&observations, &diffuse).is_ok());
    }

    /// With every observed value isolated by missing ones, the errors of the
    /// observed values share no innovation, the likelihood is the same at
    /// `coefficient` and `-coefficient`, and an MA(1) fit is refused. A
    /// series with exactly one neighboring pair is accepted, and the
    /// independent-noise model fits either way.
    #[test]
    fn ma1_fits_need_two_neighboring_observed_values() {
        let observations = simulate_ma1(24, [0.04, 0.01, 0.2], 0.6, 3);
        let isolated = observations
            .iter()
            .enumerate()
            .map(|(t, &value)| if t % 2 == 1 { f64::NAN } else { value })
            .collect::<Vec<_>>();
        let config = ma1_config(ShiftedBetaPrior::MA_COEFFICIENT_DEFAULT);
        assert!(matches!(
            fit_bayesian_seasonal_local_level(&isolated, &config),
            Err(BayesianForecastError::InvalidObservations(message))
                if message.contains("neighboring")
        ));
        // The symmetry the refusal rests on.
        let mut filter = SeasonalMa1Filter::new(
            config.period,
            config.initial_level,
            &config.initial_seasonal_effects,
            config.initial_level_variance,
            config.initial_seasonal_variance,
        );
        let parameters = Ma1Parameters {
            level_variance: 0.04,
            seasonal_variance: 0.01,
            innovation_variance: 0.2,
            coefficient: 0.6,
        };
        let positive = filter.log_likelihood(&isolated, parameters);
        let negative = filter.log_likelihood(
            &isolated,
            Ma1Parameters {
                coefficient: -0.6,
                ..parameters
            },
        );
        assert!((positive - negative).abs() < 1e-12 * positive.abs());
        let mut one_pair = isolated.clone();
        one_pair[3] = observations[3];
        one_pair[4] = f64::NAN;
        let pairs = one_pair
            .windows(2)
            .filter(|pair| !pair[0].is_nan() && !pair[1].is_nan())
            .count();
        assert_eq!(pairs, 1);
        assert!(fit_bayesian_seasonal_local_level(&one_pair, &config).is_ok());
        let iid = BayesianSeasonalLocalLevelConfig {
            observation_noise: ObservationNoise::Iid,
            ..config
        };
        assert!(fit_bayesian_seasonal_local_level(&isolated, &iid).is_ok());
    }

    /// Each future error is `eps[T + h] + coefficient eps[T + h - 1]`: given a
    /// draw, the first step's error has mean `coefficient eps[T - 1]` and
    /// variance `observation_variance`, later steps' errors have variance
    /// `observation_variance (1 + coefficient^2)`, and neighboring errors
    /// covary by `coefficient observation_variance`. Checked on a posterior of
    /// one fixed draw with the state variances near zero, so the paths' errors
    /// are the observations less the level and seasonal paths.
    #[test]
    fn ma1_forecast_errors_have_the_ma1_moments() {
        let (coefficient, innovation_variance, last) = (0.7, 0.5, 1.3);
        let draw = SeasonalLocalLevelPosteriorDraw {
            level_variance: 1e-300,
            seasonal_variance: 1e-300,
            observation_variance: innovation_variance,
            terminal_state: vec![2.0, 0.5, -0.25, -0.25],
            ma1: Some(Ma1NoiseDraw {
                coefficient,
                terminal_innovation: last,
            }),
        };
        let posterior = SeasonalLocalLevelPosterior {
            period: 4,
            chains: vec![vec![draw; 50_000]; 4],
            initial_state: None,
        };
        let forecast = posterior.forecast(3, 11).unwrap();
        let errors = (0..3)
            .map(|step| {
                forecast
                    .observation_paths
                    .iter()
                    .flatten()
                    .zip(forecast.level_paths.iter().flatten())
                    .zip(forecast.seasonal_paths.iter().flatten())
                    .map(|((y, level), seasonal)| y[step] - level[step] - seasonal[step])
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let n = errors[0].len() as f64;
        let mean = |e: &[f64]| e.iter().sum::<f64>() / n;
        let covariance = |a: &[f64], b: &[f64]| {
            let (ma, mb) = (mean(a), mean(b));
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - ma) * (y - mb))
                .sum::<f64>()
                / n
        };
        // Standard errors: a mean's is sd / sqrt(n); a (co)variance's at
        // most about sqrt(2) variance / sqrt(n) for these normal errors.
        let within = |estimate: f64, exact: f64, scale: f64| {
            assert!(
                (estimate - exact).abs() < 5.0 * scale / n.sqrt(),
                "{estimate} against {exact}"
            );
        };
        let marginal = innovation_variance * (1.0 + coefficient * coefficient);
        within(
            mean(&errors[0]),
            coefficient * last,
            innovation_variance.sqrt(),
        );
        within(mean(&errors[1]), 0.0, marginal.sqrt());
        within(
            covariance(&errors[0], &errors[0]),
            innovation_variance,
            1.5 * marginal,
        );
        within(covariance(&errors[1], &errors[1]), marginal, 1.5 * marginal);
        within(covariance(&errors[2], &errors[2]), marginal, 1.5 * marginal);
        within(
            covariance(&errors[0], &errors[1]),
            coefficient * innovation_variance,
            1.5 * marginal,
        );
        within(
            covariance(&errors[1], &errors[2]),
            coefficient * innovation_variance,
            1.5 * marginal,
        );
        within(covariance(&errors[0], &errors[2]), 0.0, 1.5 * marginal);
    }

    /// The MA(1) sampler's draws against moments of the exact joint posterior
    /// of the three variances, the coefficient, the terminal state and the
    /// terminal innovation, as for the independent-noise sampler above. The
    /// reference writes each error as `eps[t] + coefficient eps[t - 1]` from
    /// the definition, with `eps[-1]` a term of its own, and integrates the
    /// coefficient on a grid of its own (see
    /// `exact_reference::Coefficient`). Neither the filter nor the slice steps
    /// are involved.
    #[test]
    fn ma1_draws_match_the_exact_posterior_of_every_parameter_and_the_terminal_state() {
        use crate::exact_reference::TermVariance::{Fixed, Inferred};
        use crate::exact_reference::{
            assert_matches, exact_posterior_with_coefficient, seed_offset, Axis, Coefficient,
            Linear, LinearGaussianModel,
        };

        let period = 3;
        let steps = 14;
        let initial_effects = vec![0.8, -0.3, -0.5];
        let mut observations = {
            use rand::SeedableRng;
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1302);
            let mut level = 5.0;
            let mut effects = vec![-0.5, -0.3];
            let mut previous = standard_normal(&mut rng) * 0.5;
            (0..steps)
                .map(|_| {
                    level += standard_normal(&mut rng) * 0.3;
                    let effect = -effects.iter().sum::<f64>() + standard_normal(&mut rng) * 0.2;
                    effects.insert(0, effect);
                    effects.pop();
                    let innovation = standard_normal(&mut rng) * 0.5;
                    let error = innovation + 0.6 * previous;
                    previous = innovation;
                    level + effect + error
                })
                .collect::<Vec<_>>()
        };
        observations[4] = f64::NAN;
        let coefficient_prior = ShiftedBetaPrior::new(2.5, 2.0).unwrap();
        let config = BayesianSeasonalLocalLevelConfig {
            period,
            initial_seasonal_effects: initial_effects.clone(),
            level_variance_prior: InverseGammaPrior::new(4.0, 0.3).unwrap(),
            seasonal_variance_prior: InverseGammaPrior::new(4.5, 0.15).unwrap(),
            observation_variance_prior: InverseGammaPrior::new(3.5, 0.8).unwrap(),
            num_chains: 4,
            num_warmup: 1000,
            num_draws: 25_000,
            seed: 11 + seed_offset(),
            ..ma1_config(coefficient_prior)
        };

        // Terms: the initial level and `period - 1` initial effects, then one
        // level innovation, one seasonal innovation and, from eps[-1], one
        // noise innovation per step.
        let mut terms = vec![Fixed(config.initial_level_variance)];
        terms.extend((1..period).map(|_| Fixed(config.initial_seasonal_variance)));
        terms.extend((0..steps).map(|_| Inferred(0)));
        terms.extend((0..steps).map(|_| Inferred(1)));
        terms.extend((0..=steps).map(|_| Inferred(2)));
        let count = terms.len();
        // eps[t - 1] is term `noise(t)`.
        let noise = |t: usize| Linear::term(period + 2 * steps + t, count);
        let model_at = |coefficient: f64| {
            let mut level = Linear {
                constant: config.initial_level,
                ..Linear::term(0, count)
            };
            let mut effects = (1..period)
                .map(|lag| Linear {
                    constant: initial_effects[period - lag],
                    ..Linear::term(lag, count)
                })
                .collect::<Vec<_>>();
            let mut observed = Vec::new();
            for (t, &value) in observations.iter().enumerate() {
                level = level.plus(&Linear::term(period + t, count));
                let effect = effects
                    .iter()
                    .fold(Linear::term(period + steps + t, count), |sum, previous| {
                        sum.scaled_plus(-1.0, previous)
                    });
                effects.insert(0, effect);
                effects.pop();
                if value.is_finite() {
                    let error = noise(t + 1).scaled_plus(coefficient, &noise(t));
                    observed.push((level.plus(&effects[0]).plus(&error), value));
                }
            }
            let mut latents = vec![level];
            latents.extend(effects);
            latents.push(noise(steps));
            LinearGaussianModel {
                terms: terms.clone(),
                observed,
                latents,
            }
        };
        let priors = [
            config.level_variance_prior,
            config.seasonal_variance_prior,
            config.observation_variance_prior,
        ];
        let exact = exact_posterior_with_coefficient(
            &Coefficient {
                model_at: &model_at,
                // The Beta(2.5, 2) log density of (1 + value) / 2, written
                // out here rather than taken from the prior the sampler uses.
                log_prior: &|value| {
                    1.5 * ((1.0 + value) / 2.0).ln() + 1.0 * ((1.0 - value) / 2.0).ln()
                },
                axis: Axis {
                    low: -5.0,
                    high: 5.0,
                    points: 81,
                },
            },
            &priors,
            &[
                Axis {
                    low: -6.0,
                    high: 3.0,
                    points: 37,
                },
                Axis {
                    low: -7.0,
                    high: 1.0,
                    points: 33,
                },
                Axis {
                    low: -6.0,
                    high: 3.0,
                    points: 37,
                },
            ],
        );

        let posterior = fit_bayesian_seasonal_local_level(&observations, &config).unwrap();
        let draws = |name: String, pick: &dyn Fn(&SeasonalLocalLevelPosteriorDraw) -> f64| {
            let chains = posterior
                .chains
                .iter()
                .map(|chain| chain.iter().map(pick).collect())
                .collect();
            (name, chains)
        };
        let mut all = vec![
            draws("level_variance".into(), &|d| d.level_variance),
            draws("seasonal_variance".into(), &|d| d.seasonal_variance),
            draws("observation_variance".into(), &|d| d.observation_variance),
            draws("ma_coefficient".into(), &|d| d.ma1.unwrap().coefficient),
        ];
        all.extend(
            (0..period).map(|i| draws(format!("terminal_state[{i}]"), &|d| d.terminal_state[i])),
        );
        all.push(draws("terminal_noise_innovation".into(), &|d| {
            d.ma1.unwrap().terminal_innovation
        }));
        assert_matches(&all, &exact, &priors);
    }
}
