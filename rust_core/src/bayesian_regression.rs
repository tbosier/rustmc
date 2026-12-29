//! Joint Gaussian regression and structural-state inference.
//!
//! Proper Gaussian coefficient priors are independent of variance priors.
//! Coefficients are static latent states with exactly zero innovation variance.
//! Each variance is updated by one slice step with every state and coefficient
//! integrated out (see `marginal_filter`), and a retained draw adds the
//! coefficients and the terminal state from their joint filtered distribution;
//! every forecast path retains one joint coefficient/state/variance draw.
use crate::forecast_common::{
    check_forecast_size, overdispersed_positive, require_finite_observations, run_gibbs_chains,
    simulate_draws, split_paths, standard_normal, DrawValues, GibbsSchedule, InverseGammaPrior,
    REGRESSION_FIT_SEED_DOMAIN as FIT_SEED_DOMAIN,
    REGRESSION_FORECAST_SEED_DOMAIN as FORECAST_SEED_DOMAIN,
};
use crate::marginal_filter::{slice_sweep, state_stream, MarginalFilter, VariancePrior};
use crate::prior_conflict::{
    check_initial_state, check_seed, conflict_warning, widened_covariance, Drawn,
    InitialStateCheck, Precisions, StateLabel, Sweeps,
};
use crate::seeding::data_seed;
use crate::state_space::{LinearGaussianStateSpace, StateSpaceError};

/// How fit warnings name this model's sampler.
/// The sampler every fit reports in its warnings and `sampler_stats`.
pub const SAMPLER_NAME: &str =
    "Gibbs over variances with states and coefficients integrated out (slice steps)";

#[derive(Clone, Debug)]
pub struct GaussianCoefficientPrior {
    pub mean: Vec<f64>,
    /// Full, positive-definite covariance in row-major order.
    pub covariance: Vec<f64>,
}

impl GaussianCoefficientPrior {
    /// A validated prior: `mean` is nonempty and finite, and `covariance` is
    /// its finite, symmetric, strictly positive-definite row-major matrix.
    pub fn new(mean: Vec<f64>, covariance: Vec<f64>) -> Result<Self, StateSpaceError> {
        crate::state_space::validate_gaussian_prior("coefficient prior", &mean, &covariance)?;
        Ok(Self { mean, covariance })
    }
}

#[derive(Clone, Debug)]
pub struct RegressionConfig {
    pub structural_model: LinearGaussianStateSpace,
    /// Coordinates with independent Gaussian state innovations.
    pub innovation_indices: Vec<usize>,
    pub variance_priors: Vec<InverseGammaPrior>,
    pub variance_names: Vec<String>,
    pub observation_variance_prior: InverseGammaPrior,
    pub coefficient_prior: GaussianCoefficientPrior,
    pub num_chains: usize,
    pub num_draws: usize,
    pub num_warmup: usize,
    pub thinning: usize,
    pub seed: u64,
    /// Set by `from_seasonal`: the structural model is the seasonal
    /// local-level template, so the second state path is the seasonal effect
    /// rather than a slope. The sampler does not read it.
    pub seasonal: bool,
}

impl RegressionConfig {
    pub fn from_local_level(
        c: &crate::bayesian_forecast::BayesianLocalLevelConfig,
        coefficient_prior: GaussianCoefficientPrior,
    ) -> Result<Self, StateSpaceError> {
        Ok(Self {
            structural_model: LinearGaussianStateSpace::local_level(
                1.0,
                1.0,
                c.initial_mean,
                c.initial_variance,
            )?,
            innovation_indices: vec![0],
            variance_priors: vec![c.process_variance_prior],
            variance_names: vec!["process_variance".into()],
            observation_variance_prior: c.observation_variance_prior,
            coefficient_prior,
            num_chains: c.num_chains,
            num_draws: c.num_draws,
            num_warmup: c.num_warmup,
            thinning: c.thinning,
            seed: c.seed,
            seasonal: false,
        })
    }
    pub fn from_trend(
        c: &crate::bayesian_trend::BayesianLocalLinearTrendConfig,
        coefficient_prior: GaussianCoefficientPrior,
    ) -> Result<Self, StateSpaceError> {
        Ok(Self {
            structural_model: LinearGaussianStateSpace::new(
                2,
                vec![1.0, 1.0, 0.0, 1.0],
                vec![1.0, 0.0],
                vec![1.0, 0.0, 0.0, 1.0],
                1.0,
                c.initial_mean.to_vec(),
                c.initial_covariance.to_vec(),
            )?,
            innovation_indices: vec![0, 1],
            variance_priors: vec![c.level_variance_prior, c.slope_variance_prior],
            variance_names: vec!["level_variance".into(), "slope_variance".into()],
            observation_variance_prior: c.observation_variance_prior,
            coefficient_prior,
            num_chains: c.num_chains,
            num_draws: c.num_draws,
            num_warmup: c.num_warmup,
            thinning: c.thinning,
            seed: c.seed,
            seasonal: false,
        })
    }
    pub fn from_seasonal(
        c: &crate::bayesian_seasonal::BayesianSeasonalLocalLevelConfig,
        coefficient_prior: GaussianCoefficientPrior,
    ) -> Result<Self, StateSpaceError> {
        // This sampler's observation errors are independent.
        if c.observation_noise != crate::bayesian_seasonal::ObservationNoise::Iid {
            return Err(StateSpaceError::InvalidParameter(
                "exog is not supported with MA(1) observation noise".into(),
            ));
        }
        Ok(Self {
            structural_model: LinearGaussianStateSpace::seasonal_local_level(
                c.period,
                1.0,
                1.0,
                1.0,
                c.initial_level,
                c.initial_seasonal_effects.clone(),
                c.initial_level_variance,
                c.initial_seasonal_variance,
            )?,
            innovation_indices: vec![0, 1],
            variance_priors: vec![c.level_variance_prior, c.seasonal_variance_prior],
            variance_names: vec!["level_variance".into(), "seasonal_variance".into()],
            observation_variance_prior: c.observation_variance_prior,
            coefficient_prior,
            num_chains: c.num_chains,
            num_draws: c.num_draws,
            num_warmup: c.num_warmup,
            thinning: c.thinning,
            seed: c.seed,
            seasonal: true,
        })
    }

    /// Whether the structural model is the local-linear-trend template that
    /// `from_trend` builds: two states with transition `[[1, 1], [0, 1]]`
    /// and a sampled innovation variance on each.
    pub fn is_local_linear_trend(&self) -> bool {
        !self.seasonal
            && self.structural_model.dimension() == 2
            && self.structural_model.transition() == [1.0, 1.0, 0.0, 1.0]
            && self.samples_first_two_variances()
    }

    /// Whether exactly the first two state variances are sampled, in either
    /// order.
    fn samples_first_two_variances(&self) -> bool {
        let mut indices = self.innovation_indices.clone();
        indices.sort_unstable();
        indices == [0, 1]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RegressionDraw {
    pub variances: Vec<f64>,
    pub observation_variance: f64,
    pub coefficients: Vec<f64>,
    pub terminal_state: Vec<f64>,
}

impl DrawValues for RegressionDraw {
    fn values(&self) -> Vec<f64> {
        [
            &self.variances[..],
            &[self.observation_variance],
            &self.coefficients,
            &self.terminal_state,
        ]
        .concat()
    }
}

#[derive(Clone, Debug)]
pub struct RegressionPosterior {
    pub config: RegressionConfig,
    pub chains: Vec<Vec<RegressionDraw>>,
    /// How far the data put the initial state and the coefficients from their
    /// prior, which [`Self::warnings`] reads; `None` if that could not be
    /// computed.
    pub initial_state: Option<InitialStateCheck>,
}

pub use crate::forecast_common::Paths;
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RegressionForecast {
    pub level_paths: Paths,
    pub secondary_paths: Paths,
    pub regression_paths: Paths,
    pub mean_paths: Paths,
    pub observation_paths: Paths,
    pub cumulative_observation_paths: Paths,
}

fn invalid(message: &str) -> StateSpaceError {
    StateSpaceError::InvalidParameter(message.into())
}
pub fn fit_regression(
    y: &[f64],
    design: &[Vec<f64>],
    config: &RegressionConfig,
) -> Result<RegressionPosterior, StateSpaceError> {
    let mut posterior = sample_posterior(y, design, config)?;
    posterior.initial_state = check_prior(y, design, config);
    Ok(posterior)
}

/// Compare the initial state and the coefficients the data imply with their
/// prior.
fn check_prior(
    y: &[f64],
    design: &[Vec<f64>],
    config: &RegressionConfig,
) -> Option<InitialStateCheck> {
    let coefficients = &config.coefficient_prior;
    let model = config
        .structural_model
        .with_static_regression(design, &coefficients.mean, &coefficients.covariance)
        .ok()?;
    let (d, n) = (config.structural_model.dimension(), model.dimension());
    let widened = widened_covariance(y, &model, n);
    let block = |range: std::ops::Range<usize>| -> Vec<f64> {
        let rows = range.clone();
        rows.flat_map(|i| widened[i * n + range.start..i * n + range.end].to_vec())
            .collect()
    };
    let refit = |sweeps: Sweeps| {
        let widened = RegressionConfig {
            structural_model: config
                .structural_model
                .clone()
                .with_initial_covariance(block(0..d)),
            coefficient_prior: GaussianCoefficientPrior {
                mean: coefficients.mean.clone(),
                covariance: block(d..n),
            },
            num_chains: 1,
            num_warmup: sweeps.warmup,
            num_draws: sweeps.draws,
            thinning: 1,
            seed: check_seed(config.seed),
            ..config.clone()
        };
        let draws = sample_posterior(y, design, &widened).ok()?.chains.pop()?;
        let drawn = draws.into_iter().map(|draw| Drawn {
            variances: draw.variances,
            noise: draw.observation_variance,
            precisions: Precisions::One,
        });
        Some(drawn.collect())
    };
    check_initial_state(y, &model, &widened, &config.innovation_indices, n, refit)
}

/// Fit without the check of the initial state.
fn sample_posterior(
    y: &[f64],
    design: &[Vec<f64>],
    config: &RegressionConfig,
) -> Result<RegressionPosterior, StateSpaceError> {
    // No infinite observations, and one finite observation per inferred
    // variance, the observation variance included.
    require_finite_observations(y, config.innovation_indices.len() + 1, "regression")?;
    if design.len() != y.len() {
        return Err(invalid(
            "exog must have one row per observation, including missing observations",
        ));
    }
    let schedule = GibbsSchedule::new(
        config.num_chains,
        config.num_warmup,
        config.num_draws,
        config.thinning,
    )?;
    if config.structural_model.has_observation_variances() {
        return Err(invalid(
            "regression variance inference requires a constant observation variance",
        ));
    }
    let d = config.structural_model.dimension();
    if config.innovation_indices.len() != config.variance_priors.len()
        || config.variance_names.len() != config.variance_priors.len()
        || config.innovation_indices.iter().any(|&i| i >= d)
    {
        return Err(invalid("innovation indices, priors and names must align"));
    }
    let mut unique = std::collections::HashSet::new();
    for &i in &config.innovation_indices {
        if !unique.insert(i)
            || (0..d)
                .any(|j| j != i && config.structural_model.process_covariance()[i * d + j] != 0.0)
        {
            return Err(invalid("inferred innovation indices must be unique and uncorrelated with all other innovations"));
        }
    }
    for (prior, name) in config
        .variance_priors
        .iter()
        .zip(&config.variance_names)
        .chain(std::iter::once((
            &config.observation_variance_prior,
            &"observation_variance".to_string(),
        )))
    {
        prior.validate(&format!("{name} prior"))?;
    }
    let augmented = d.saturating_add(config.coefficient_prior.mean.len());
    schedule.check_fit_size(
        "regression fit",
        &[augmented.saturating_add(config.variance_priors.len() + 1)],
        // The observation rows, and the filter's square roots and buffers.
        &[
            y.len().saturating_add(augmented.saturating_mul(4)),
            augmented,
        ],
    )?;
    let template = config.structural_model.with_static_regression(
        design,
        &config.coefficient_prior.mean,
        &config.coefficient_prior.covariance,
    )?;
    let filter = MarginalFilter::new(&template, &config.innovation_indices)?;
    // The innovation variances, then the observation variance.
    let priors: Vec<InverseGammaPrior> = config
        .variance_priors
        .iter()
        .copied()
        .chain(std::iter::once(config.observation_variance_prior))
        .collect();
    let slice_priors: Vec<Option<VariancePrior>> =
        priors.iter().map(|&prior| Some(prior.into())).collect();
    let inferred = config.innovation_indices.len();
    let chains = run_gibbs_chains(
        &schedule,
        data_seed(config.seed, y.iter().copied()),
        FIT_SEED_DOMAIN,
        |rng| {
            let variances: Vec<f64> = priors
                .iter()
                .map(|prior| overdispersed_positive(prior.mode(), rng))
                .collect();
            Ok::<_, StateSpaceError>((filter.clone(), variances))
        },
        |(filter, variances), rng, retain| {
            // Coefficients are static states, so they are integrated out with
            // the rest.
            let mut log_likelihood = |variances: &[f64]| {
                filter.log_likelihood(y, &variances[..inferred], variances[inferred], None)
            };
            slice_sweep(variances, &slice_priors, &mut log_likelihood, rng)?;
            let mut state_rng = state_stream(rng);
            if !retain {
                return Ok(None);
            }
            // Leaves the filter at its terminal distribution.
            log_likelihood(variances);
            let state = filter.sample_terminal(&mut state_rng)?;
            Ok(Some(RegressionDraw {
                variances: variances[..inferred].to_vec(),
                observation_variance: variances[inferred],
                coefficients: state[d..].to_vec(),
                terminal_state: state[..d].to_vec(),
            }))
        },
    )?;
    Ok(RegressionPosterior {
        config: config.clone(),
        chains,
        initial_state: None,
    })
}

impl RegressionPosterior {
    /// Variances, regression coefficients and every terminal structural state.
    pub fn diagnostics(&self) -> crate::diagnostics::DiagnosticsReport {
        let mut names = self.config.variance_names.clone();
        names.push("observation_variance".into());
        names.extend(
            (0..self.config.coefficient_prior.mean.len()).map(|i| format!("coefficient[{i}]")),
        );
        names.extend(
            (0..self.config.structural_model.dimension()).map(|i| format!("terminal_state[{i}]")),
        );
        let samples = self
            .chains
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|draw| {
                        let mut values = draw.variances.clone();
                        values.push(draw.observation_variance);
                        values.extend_from_slice(&draw.coefficients);
                        values.extend_from_slice(&draw.terminal_state);
                        values
                    })
                    .collect()
            })
            .collect::<Vec<_>>();
        crate::forecast_diagnostics::parameter_diagnostics(&samples, &names)
    }

    /// Every failed or unavailable check of this fit (see
    /// [`crate::diagnostics::fit_warnings`]).
    pub fn warnings(&self) -> Vec<crate::diagnostics::FitWarning> {
        // A terminal state that no innovation or initial variance can reach
        // (a zero transition row with no innovation pins it to 0) is
        // deterministic, so it is declared constant. Every other state has
        // positive prior variance, and so positive posterior variance.
        let constant: Vec<String> = self
            .config
            .structural_model
            .deterministic_coordinates(&self.config.innovation_indices)
            .into_iter()
            .enumerate()
            .filter(|(_, deterministic)| *deterministic)
            .map(|(i, _)| format!("terminal_state[{i}]"))
            .collect();
        let mut warnings = crate::diagnostics::fit_warnings(
            &self.diagnostics(),
            crate::diagnostics::SamplerTelemetry::NonHamiltonian {
                sampler: SAMPLER_NAME,
                constant: &constant,
            },
        );
        warnings.extend(conflict_warning(
            self.initial_state.as_ref(),
            "first observation",
            |state| self.state_label(state),
        ));
        warnings
    }

    /// The coordinate's name and the arguments that set its prior: those of
    /// the model the configuration came from, or for any other structural
    /// model the entries of its initial moments.
    fn state_label(&self, state: usize) -> StateLabel {
        let d = self.config.structural_model.dimension();
        if state >= d {
            StateLabel::coefficient(state - d)
        } else if self.config.seasonal {
            crate::bayesian_seasonal::seasonal_label(d, state)
        } else if self.config.is_local_linear_trend() {
            crate::bayesian_trend::trend_label(state)
        } else if d == 1 && self.config.structural_model.transition()[0] == 1.0 {
            StateLabel::new("initial level", "initial_mean", "initial_variance")
        } else {
            StateLabel::entry("", state)
        }
    }

    pub fn forecast(
        &self,
        design: &[Vec<f64>],
        seed: u64,
    ) -> Result<RegressionForecast, StateSpaceError> {
        let p = self.config.coefficient_prior.mean.len();
        if design.is_empty()
            || design
                .iter()
                .any(|row| row.len() != p || row.iter().any(|v| !v.is_finite()))
        {
            return Err(invalid(
                "future exog must be nonempty, finite, and match training feature count/order",
            ));
        }
        let d = self.config.structural_model.dimension();
        if self.chains.is_empty()
            || self.chains.iter().any(Vec::is_empty)
            || self
                .config
                .innovation_indices
                .iter()
                .any(|&index| index >= d)
            || self.chains.iter().flatten().any(|draw| {
                draw.coefficients.len() != p
                    || draw.terminal_state.len() != d
                    || draw.variances.len() != self.config.innovation_indices.len()
                    || draw
                        .coefficients
                        .iter()
                        .chain(&draw.terminal_state)
                        .any(|v| !v.is_finite())
                    || draw
                        .variances
                        .iter()
                        .chain(std::iter::once(&draw.observation_variance))
                        .any(|v| !v.is_finite() || *v <= 0.0)
            })
        {
            return Err(invalid(
                "posterior chains must contain finite, dimensionally valid joint draws",
            ));
        }
        check_forecast_size("regression forecast", &self.chains, design.len(), 6)?;
        let per_draw = simulate_draws(
            &self.chains,
            seed,
            FORECAST_SEED_DOMAIN,
            |_, _, draw: &RegressionDraw, rng| {
                let mut simulation = self.config.structural_model.clone();
                simulation.set_variances(
                    &self.config.innovation_indices,
                    &draw.variances,
                    draw.observation_variance,
                );
                let mut state = draw.terminal_state.clone();
                let (mut l, mut s, mut r, mut m, mut o, mut c) =
                    (vec![], vec![], vec![], vec![], vec![], vec![]);
                let mut total = 0.0;
                for row in design {
                    let next = simulation.simulate_transition(&state, rng)?;
                    let reg: f64 = row.iter().zip(&draw.coefficients).map(|(a, b)| a * b).sum();
                    let mean = reg
                        + self
                            .config
                            .structural_model
                            .observation()
                            .iter()
                            .zip(&next)
                            .map(|(a, b)| a * b)
                            .sum::<f64>();
                    let observation =
                        mean + standard_normal(rng) * draw.observation_variance.sqrt();
                    total += observation;
                    if !total.is_finite() || next.iter().any(|v| !v.is_finite()) {
                        return Err(StateSpaceError::NumericalFailure(
                            "forecast overflowed".into(),
                        ));
                    }
                    l.push(next[0]);
                    s.push(if d > 1 { next[1] } else { 0.0 });
                    r.push(reg);
                    m.push(mean);
                    o.push(observation);
                    c.push(total);
                    state = next;
                }
                Ok([l, s, r, m, o, c])
            },
        )?;
        let [level_paths, secondary_paths, regression_paths, mean_paths, observation_paths, cumulative_observation_paths] =
            split_paths(per_draw);
        Ok(RegressionForecast {
            level_paths,
            secondary_paths,
            regression_paths,
            mean_paths,
            observation_paths,
            cumulative_observation_paths,
        })
    }
}

/// Number of columns [`fourier_design`] produces: a sine and a cosine per
/// harmonic, except the even-period Nyquist harmonic, whose sine is zero.
pub fn fourier_width(period: usize, harmonics: usize) -> Result<usize, StateSpaceError> {
    if period < 2 || harmonics == 0 || harmonics > period / 2 {
        return Err(invalid(
            "period must be at least two; harmonics must be between one and floor(period/2)",
        ));
    }
    Ok(2 * harmonics - usize::from(2 * harmonics == period))
}

/// Calendar Fourier rows at integer positions `start..start+count`. Column order
/// is sin(1), cos(1), ..., with only cos at the even-period Nyquist harmonic.
pub fn fourier_design(
    count: usize,
    period: usize,
    harmonics: usize,
    start: i64,
) -> Result<Vec<Vec<f64>>, StateSpaceError> {
    let width = fourier_width(period, harmonics)?;
    crate::forecast_common::checked_value_count(
        "Fourier design",
        &[count, width],
        crate::forecast_common::MAX_MATERIALIZED_VALUES,
    )?;
    let mut rows = Vec::with_capacity(count);
    for offset in 0..count {
        let time = i128::from(start) + offset as i128;
        let phase = time.rem_euclid(period as i128) as f64;
        let mut row = Vec::with_capacity(width);
        for k in 1..=harmonics {
            let angle = std::f64::consts::TAU * k as f64 * phase / period as f64;
            if 2 * k != period {
                row.push(angle.sin());
            }
            row.push(angle.cos());
        }
        rows.push(row);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn coefficient_prior_validates_itself_and_fourier_width_matches_rows() {
        assert!(GaussianCoefficientPrior::new(vec![0.0, 1.0], vec![2.0, 0.5, 0.5, 1.0]).is_ok());
        for (mean, covariance, message) in [
            (vec![], vec![], "must not be empty"),
            (vec![0.0], vec![1.0, 0.0], "entries"),
            (vec![f64::NAN], vec![1.0], "finite"),
            (vec![0.0, 0.0], vec![1.0, 0.9, 0.0, 1.0], "symmetric"),
            (
                vec![0.0, 0.0],
                vec![1.0, 2.0, 2.0, 1.0],
                "positive definite",
            ),
        ] {
            let error = GaussianCoefficientPrior::new(mean, covariance).unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
        }
        for (period, harmonics) in [(12, 1), (12, 5), (12, 6), (7, 3), (2, 1)] {
            let rows = fourier_design(3, period, harmonics, 0).unwrap();
            assert!(rows
                .iter()
                .all(|row| row.len() == fourier_width(period, harmonics).unwrap()));
        }
        assert!(fourier_width(12, 7).is_err());
        assert!(fourier_width(1, 1).is_err());
    }

    #[test]
    fn joint_static_regression_matches_analytic_posterior_and_future_covariance() {
        let y = vec![1.0, 2.0, f64::NAN, 4.0];
        let x = vec![vec![-1.0], vec![0.0], vec![1.0], vec![2.0]];
        let model = LinearGaussianStateSpace::local_level(0.0, 0.5, 0.0, 2.0)
            .unwrap()
            .with_static_regression(&x, &[0.0], &[3.0])
            .unwrap();
        // Posterior precision: diag(1/2,1/3) + Z'Z / .5, omitting missing y.
        let (a, b, c) = (6.5, 2.0, 10.0 + 1.0 / 3.0);
        let det = a * c - b * b;
        let covariance = [c / det, -b / det, -b / det, a / det];
        let mean = [
            covariance[0] * 14.0 + covariance[1] * 14.0,
            covariance[2] * 14.0 + covariance[3] * 14.0,
        ];
        let smooth = model.smooth(&y).unwrap();
        for m in &smooth.smoothed_means {
            for i in 0..2 {
                assert!((m[i] - mean[i]).abs() < 1e-10);
            }
        }
        for v in &smooth.smoothed_covariances {
            for i in 0..4 {
                assert!((v[i] - covariance[i]).abs() < 1e-10);
            }
        }
        let future = vec![vec![1.0, 3.0], vec![1.0, -2.0]];
        let forecast = model.forecast_with_observation_rows(&y, &future).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let expected = covariance[0]
                    + future[i][1] * covariance[2]
                    + future[j][1] * covariance[1]
                    + future[i][1] * future[j][1] * covariance[3]
                    + if i == j { 0.5 } else { 0.0 };
                assert!((forecast.observation_covariance[2 * i + j] - expected).abs() < 1e-10);
            }
        }
        assert!(
            (forecast.cumulative_observation_variances[1]
                - forecast.observation_covariance.iter().sum::<f64>())
            .abs()
                < 1e-10
        );
        let mut rng = ChaCha8Rng::seed_from_u64(182);
        let mut draws = vec![];
        for _ in 0..6000 {
            let states = model.sample_states_ffbs(&y, &mut rng).unwrap();
            for state in &states {
                for (i, value) in state.iter().enumerate() {
                    assert!((value - states[0][i]).abs() < 1e-6);
                }
            }
            draws.push(states[0].clone());
        }
        let empirical: Vec<f64> = (0..2)
            .map(|i| draws.iter().map(|d| d[i]).sum::<f64>() / draws.len() as f64)
            .collect();
        for i in 0..2 {
            assert!((empirical[i] - mean[i]).abs() < 0.025);
            for j in 0..2 {
                let v = draws
                    .iter()
                    .map(|d| (d[i] - empirical[i]) * (d[j] - empirical[j]))
                    .sum::<f64>()
                    / draws.len() as f64;
                assert!((v - covariance[2 * i + j]).abs() < 0.012);
            }
        }
    }
    /// Exact `P(V <= v)` for `V ~ InverseGamma(3, scale)`. At integer shape the
    /// upper incomplete gamma closes in elementary terms, so the prior mass
    /// inside an acceptance window can be stated rather than guessed at.
    fn inverse_gamma3_cdf(scale: f64, v: f64) -> f64 {
        let t = scale / v;
        (-t).exp() * (1.0 + t + t * t / 2.0)
    }

    fn config() -> RegressionConfig {
        RegressionConfig {
            structural_model: LinearGaussianStateSpace::local_level(1.0, 1.0, 0.0, 2.0).unwrap(),
            innovation_indices: vec![0],
            variance_priors: vec![InverseGammaPrior {
                shape: 3.0,
                scale: 0.08,
            }],
            variance_names: vec!["process_variance".into()],
            // Mean 0.6, six times the observation variance the recovery test
            // simulates, and 1.4% of its mass inside that test's acceptance
            // window: the fit cannot meet the window by echoing this prior back.
            // Moving it there costs little: given the residuals, a scale of 1.2
            // instead of 0.4 raises the variance's mean by about 0.006 at that
            // test's 250 rows, an eighth of its window. See
            // `seeded_recovery_and_pool_independence`.
            observation_variance_prior: InverseGammaPrior {
                shape: 3.0,
                scale: 1.2,
            },
            coefficient_prior: GaussianCoefficientPrior {
                mean: vec![0.0],
                covariance: vec![9.0],
            },
            num_chains: 2,
            num_draws: 500,
            num_warmup: 250,
            thinning: 1,
            seed: 32,
            seasonal: false,
        }
    }
    #[test]
    fn a_deterministic_state_raises_no_false_failure() {
        use crate::diagnostics::{WarningCode, WarningStatus};
        let y: Vec<f64> = (0..30).map(|t| (t as f64 * 0.3).sin()).collect();
        let x: Vec<Vec<f64>> = (0..30).map(|t| vec![t as f64 / 30.0]).collect();
        let fails = |posterior: &RegressionPosterior, code| {
            posterior
                .warnings()
                .iter()
                .filter(|w| w.code == code && w.status == WarningStatus::Fail)
                .count()
        };

        // A state with a zero transition and no process variance is 0 after
        // its first step: its constant terminal draws are not a stuck chain.
        let mut zero = config();
        zero.structural_model = LinearGaussianStateSpace::new(
            1,
            vec![0.0],
            vec![1.0],
            vec![0.0],
            1.0,
            vec![0.0],
            vec![1.0],
        )
        .unwrap();
        zero.innovation_indices.clear();
        zero.variance_priors.clear();
        zero.variance_names.clear();
        let posterior = fit_regression(&y, &x, &zero).unwrap();
        assert_eq!(fails(&posterior, WarningCode::DiagnosticsUnavailable), 0);
    }

    /// Which variances are sampled, and in which order the configuration lists
    /// them, is the caller's choice.
    #[test]
    fn variances_are_sampled_as_listed_and_the_rest_stay_fixed() {
        let y: Vec<f64> = (0..60)
            .map(|t| (t % 4) as f64 + (t as f64 * 0.3).sin())
            .collect();
        let x: Vec<Vec<f64>> = (0..60).map(|t| vec![(t as f64 * 0.37).cos()]).collect();
        let mut sampled = config();
        sampled.structural_model = LinearGaussianStateSpace::seasonal_local_level(
            4,
            0.1,
            0.1,
            1.0,
            0.0,
            vec![0.0; 4],
            4.0,
            4.0,
        )
        .unwrap();
        let prior = |scale| InverseGammaPrior { shape: 4.0, scale };
        sampled.innovation_indices = vec![0, 1];
        sampled.variance_priors = vec![prior(0.6), prior(0.03)];
        sampled.variance_names = vec!["level_variance".into(), "seasonal_variance".into()];
        sampled.num_draws = 4000;
        let mean = |posterior: &RegressionPosterior, index: usize| {
            let draws = posterior.chains.iter().flatten();
            draws.clone().map(|draw| draw.variances[index]).sum::<f64>() / draws.count() as f64
        };
        let listed = fit_regression(&y, &x, &sampled).unwrap();
        let mut reversed = sampled.clone();
        reversed.innovation_indices.reverse();
        reversed.variance_priors.reverse();
        reversed.variance_names.reverse();
        let other = fit_regression(&y, &x, &reversed).unwrap();
        for index in 0..2 {
            let (a, b) = (mean(&listed, index), mean(&other, 1 - index));
            assert!(
                (a / b - 1.0).abs() < 0.1,
                "variance {index}: {a} against {b}"
            );
        }
        assert!(mean(&listed, 0) > 3.0 * mean(&listed, 1));

        let mut fixed = sampled;
        fixed.innovation_indices.clear();
        fixed.variance_priors.clear();
        fixed.variance_names.clear();
        let posterior = fit_regression(&y, &x, &fixed).unwrap();
        let mut draws = posterior.chains.iter().flatten();
        assert!(draws.all(|draw| draw.variances.is_empty()));
    }

    /// Moments of the local linear trend with one covariate, against quadrature
    /// over the three log variances with every state and the coefficient
    /// integrated out in closed form from the model as written: no filter and
    /// no augmented state. One step inside the series and the last are missing.
    #[test]
    fn draws_match_the_exact_posterior_of_every_variance_state_and_coefficient() {
        use crate::exact_reference::TermVariance::{Fixed, Inferred};
        use crate::exact_reference::{
            assert_matches, exact_posterior, seed_offset, Axis, Linear, LinearGaussianModel,
        };
        use crate::forecast_common::standard_normal;

        let mut rng = ChaCha8Rng::seed_from_u64(2207);
        let steps = 16;
        let design: Vec<Vec<f64>> = (0..steps).map(|t| vec![(1.3 * t as f64).cos()]).collect();
        let (mut level, mut slope) = (0.5, 0.2);
        let mut y = Vec::with_capacity(steps);
        for row in &design {
            level += slope + standard_normal(&mut rng) * 0.6;
            slope += standard_normal(&mut rng) * 0.3;
            y.push(level + 1.5 * row[0] + standard_normal(&mut rng) * 0.4);
        }
        y[6] = f64::NAN;
        y[steps - 1] = f64::NAN;

        // The priors differ in shape as well as scale, so an update that reads
        // another variance's prior shows.
        let ig = |shape, scale| InverseGammaPrior { shape, scale };
        let trend = crate::bayesian_trend::BayesianLocalLinearTrendConfig {
            initial_mean: [0.3, -0.1],
            initial_covariance: [1.5, 0.0, 0.0, 0.4],
            level_variance_prior: ig(3.0, 0.6),
            slope_variance_prior: ig(4.0, 0.5),
            observation_variance_prior: ig(5.0, 1.5),
            num_chains: 4,
            num_warmup: 1000,
            num_draws: 25_000,
            thinning: 1,
            seed: 2208 + seed_offset(),
        };
        let coefficient_prior = GaussianCoefficientPrior::new(vec![0.5], vec![2.0]).unwrap();
        let config = RegressionConfig::from_trend(&trend, coefficient_prior).unwrap();

        // Terms: the two initial states, the coefficient, then one level
        // innovation, one slope innovation and one error per step.
        let mut terms = vec![Fixed(1.5), Fixed(0.4), Fixed(2.0)];
        for variance in 0..3 {
            terms.extend((0..steps).map(|_| Inferred(variance)));
        }
        let count = terms.len();
        let start = |index, constant| Linear {
            constant,
            ..Linear::term(index, count)
        };
        let (mut level, mut slope) = (start(0, 0.3), start(1, -0.1));
        let coefficient = start(2, 0.5);
        let mut observed = Vec::new();
        for t in 0..steps {
            level = level.plus(&slope).plus(&Linear::term(3 + t, count));
            slope = slope.plus(&Linear::term(3 + steps + t, count));
            if y[t].is_finite() {
                let error = Linear::term(3 + 2 * steps + t, count);
                let mean = level.scaled_plus(design[t][0], &coefficient);
                observed.push((mean.plus(&error), y[t]));
            }
        }
        let model = LinearGaussianModel {
            terms,
            observed,
            latents: vec![level, slope, coefficient],
        };
        let priors = [
            trend.level_variance_prior,
            trend.slope_variance_prior,
            trend.observation_variance_prior,
        ];
        let axis = |low, high, points| Axis { low, high, points };
        let exact = exact_posterior(
            &model,
            &priors,
            &[
                axis(-7.0, 4.0, 67),
                axis(-7.0, 3.0, 61),
                axis(-5.0, 3.0, 55),
            ],
        );

        let posterior = fit_regression(&y, &design, &config).unwrap();
        let draws = |name: &str, pick: &dyn Fn(&RegressionDraw) -> f64| {
            let chains = posterior
                .chains
                .iter()
                .map(|chain| chain.iter().map(pick).collect())
                .collect();
            (name.to_string(), chains)
        };
        let all = vec![
            draws("level_variance", &|d| d.variances[0]),
            draws("slope_variance", &|d| d.variances[1]),
            draws("observation_variance", &|d| d.observation_variance),
            draws("terminal_level", &|d| d.terminal_state[0]),
            draws("terminal_slope", &|d| d.terminal_state[1]),
            draws("coefficient", &|d| d.coefficients[0]),
        ];
        assert_matches(&all, &exact, &priors);
    }

    #[test]
    fn only_states_no_variance_can_reach_are_deterministic() {
        // Seasonal local level, period 4: the level and the current seasonal
        // effect have innovations; the two lag coordinates have none but copy
        // the seasonal effect, so all four vary.
        let seasonal = LinearGaussianStateSpace::seasonal_local_level(
            4,
            0.1,
            0.1,
            1.0,
            0.0,
            vec![0.0; 4],
            1.0,
            1.0,
        )
        .unwrap();
        assert_eq!(seasonal.deterministic_coordinates(&[0, 1]), vec![false; 4]);
        // A random walk with no innovation keeps its initial variance.
        let static_level = LinearGaussianStateSpace::new(
            1,
            vec![1.0],
            vec![1.0],
            vec![0.0],
            1.0,
            vec![0.0],
            vec![1.0],
        )
        .unwrap();
        assert_eq!(static_level.deterministic_coordinates(&[]), vec![false]);
        // A zero transition row with no innovation forgets the initial state.
        let zero = LinearGaussianStateSpace::new(
            1,
            vec![0.0],
            vec![1.0],
            vec![0.0],
            1.0,
            vec![0.0],
            vec![1.0],
        )
        .unwrap();
        assert_eq!(zero.deterministic_coordinates(&[]), vec![true]);
        assert_eq!(zero.deterministic_coordinates(&[0]), vec![false]);
    }

    #[test]
    fn seeded_recovery_and_pool_independence() {
        let mut rng = ChaCha8Rng::seed_from_u64(188);
        let mut level = 0.0;
        let x: Vec<Vec<f64>> = (0..250).map(|_| vec![standard_normal(&mut rng)]).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|x| {
                level += standard_normal(&mut rng) * 0.02_f64.sqrt();
                level + 1.8 * x[0] + standard_normal(&mut rng) * 0.1_f64.sqrt()
            })
            .collect();
        let fit = fit_regression(&y, &x, &config()).unwrap();
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| fit_regression(&y, &x, &config()))
            .unwrap();
        assert_eq!(fit.chains, single.chains);
        let coefficients: Vec<f64> = fit
            .chains
            .iter()
            .flatten()
            .map(|d| d.coefficients[0])
            .collect();
        let mean = coefficients.iter().sum::<f64>() / coefficients.len() as f64;
        // The coefficient prior is N(0, 9), so a fit that ignored the series
        // would report 0. Asserted at run time rather than stated in a comment,
        // so widening the window back onto the prior turns this red.
        assert!(
            (0.0f64 - 1.8).abs() > 2.0 * 0.12,
            "the coefficient prior mean is within one tolerance-width of the window"
        );
        assert!((mean - 1.8).abs() < 0.12, "{mean}");
        let obs = fit
            .chains
            .iter()
            .flatten()
            .map(|d| d.observation_variance)
            .sum::<f64>()
            / coefficients.len() as f64;
        // The window this replaced, `0.05..0.2`, held 66.3% of the
        // InverseGamma(3, 0.4) prior it was checked against, and that prior's
        // median of 0.1496 sat inside it. The assertion is on an average of
        // hundreds of draws rather than on one, so the relevant figure is where
        // the prior mean falls: at 0.2, exactly the window's excluded upper
        // edge, which makes a prior-only fit a coin flip rather than a certain
        // failure. Both the prior mean and the prior mass inside the window are
        // now asserted to stay clear of it, which keeps a future widening
        // honest.
        const OBSERVATION_VARIANCE: f64 = 0.1;
        const WINDOW: f64 = 0.05;
        let prior = config().observation_variance_prior;
        assert_eq!(
            prior.shape, 3.0,
            "the closed-form prior CDF below assumes shape 3"
        );
        let prior_mean = prior.scale / (prior.shape - 1.0);
        assert!(
            (prior_mean - OBSERVATION_VARIANCE).abs() > 2.0 * WINDOW,
            "prior mean {prior_mean} is not clear of the acceptance window"
        );
        let prior_mass = inverse_gamma3_cdf(prior.scale, OBSERVATION_VARIANCE + WINDOW)
            - inverse_gamma3_cdf(prior.scale, OBSERVATION_VARIANCE - WINDOW);
        assert!(
            prior_mass < 0.02,
            "the observation-variance prior puts {prior_mass} of its mass inside the \
             acceptance window, so the window does not demonstrate recovery"
        );
        assert!((obs - OBSERVATION_VARIANCE).abs() < WINDOW, "{obs}");
        let future = vec![vec![1.0]; 4];
        let paths = fit.forecast(&future, 7).unwrap();
        assert_eq!(paths, fit.forecast(&future, 7).unwrap());
        for ((reg, means), levels) in paths
            .regression_paths
            .iter()
            .flatten()
            .zip(paths.mean_paths.iter().flatten())
            .zip(paths.level_paths.iter().flatten())
        {
            assert!(reg.iter().all(|v| *v == reg[0]));
            for h in 0..4 {
                assert!((means[h] - reg[h] - levels[h]).abs() < 1e-12);
            }
        }
    }
    #[test]
    fn forecast_keeps_fixed_correlated_process_noise() {
        let mut c = config();
        c.structural_model = LinearGaussianStateSpace::new(
            2,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![1.0, 0.0],
            vec![0.8, 0.3, 0.3, 0.6],
            1.0,
            vec![0.0; 2],
            vec![1.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        c.innovation_indices.clear();
        c.variance_priors.clear();
        c.variance_names.clear();
        let draw = RegressionDraw {
            variances: vec![],
            observation_variance: 1.0,
            coefficients: vec![0.0],
            terminal_state: vec![0.0; 2],
        };
        let post = RegressionPosterior {
            config: c,
            chains: vec![vec![draw; 15000]],
            initial_state: None,
        };
        let paths = post.forecast(&[vec![0.0], vec![0.0]], 81).unwrap();
        let product = |a: &Vec<Vec<f64>>, b: &Vec<Vec<f64>>, i: usize, j: usize| {
            a.iter().zip(b).map(|(x, y)| x[i] * y[j]).sum::<f64>() / a.len() as f64
        };
        assert!((product(&paths.level_paths[0], &paths.level_paths[0], 0, 0) - 0.8).abs() < 0.035);
        assert!(
            (product(&paths.level_paths[0], &paths.secondary_paths[0], 0, 0) - 0.3).abs() < 0.035
        );
        assert!((product(&paths.level_paths[0], &paths.level_paths[0], 0, 1) - 0.8).abs() < 0.045);
    }
    #[test]
    fn independent_inverse_gamma_updates_reject_correlations_and_duplicate_indices() {
        let mut c = config();
        c.innovation_indices = vec![0, 0];
        c.variance_priors.push(c.variance_priors[0]);
        c.variance_names.push("duplicate".into());
        assert!(fit_regression(&[1.0, 2.0], &[vec![1.0], vec![1.0]], &c).is_err());
        let mut c = config();
        c.structural_model = LinearGaussianStateSpace::new(
            2,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![1.0, 0.0],
            vec![1.0, 0.3, 0.3, 1.0],
            1.0,
            vec![0.0; 2],
            vec![1.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        assert!(fit_regression(&[1.0, 2.0], &[vec![1.0], vec![1.0]], &c).is_err());
    }
    #[test]
    fn fourier_phase_and_nyquist() {
        let all = fourier_design(30, 12, 6, 0).unwrap();
        assert_eq!(all[0].len(), 11);
        assert_eq!(fourier_design(12, 12, 6, 18).unwrap(), all[18..]);
        assert_eq!(all[0], all[12]);
        assert!(fourier_design(1, 12, 7, 0).is_err());
        for (count, period, harmonics) in [(1 << 40, 12, 3), (2, 1 << 40, 1 << 39)] {
            let error = fourier_design(count, period, harmonics, 0).unwrap_err();
            assert!(error.to_string().contains("safety limit"), "{error}");
        }
        assert!(fourier_design(1, 1, 1, 0).is_err());
        assert_eq!(
            fourier_design(1, 12, 2, -1).unwrap(),
            fourier_design(1, 12, 2, 11).unwrap()
        );
    }
}
