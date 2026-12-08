//! Joint Gaussian regression and structural-state Gibbs/FFBS inference.
//!
//! Proper Gaussian coefficient priors are independent of variance priors.
//! Coefficients are static latent states with exactly zero innovation variance;
//! every forecast path retains one joint coefficient/state/variance draw.
use crate::forecast_common::{
    check_forecast_size, overdispersed_positive, require_finite_observations, run_gibbs_chains,
    simulate_draws, split_paths, standard_normal, GibbsSchedule, InverseGammaPrior,
    REGRESSION_FIT_SEED_DOMAIN as FIT_SEED_DOMAIN,
    REGRESSION_FORECAST_SEED_DOMAIN as FORECAST_SEED_DOMAIN,
};
use crate::state_space::{LinearGaussianStateSpace, StateSpaceError};

/// How fit warnings name this model's sampler.
const SAMPLER_NAME: &str = "joint conjugate Gibbs/FFBS";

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
    /// and a sampled innovation variance on each. This sampler draws the
    /// states by FFBS and then each variance given them, so its level and
    /// slope variances mix slowly; the local-linear-trend sampler without
    /// `exog` integrates the states out instead.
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

#[derive(Clone, Debug)]
pub struct RegressionPosterior {
    pub config: RegressionConfig,
    pub chains: Vec<Vec<RegressionDraw>>,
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
    // No infinite observations, and one finite observation per inferred
    // variance, the observation variance included.
    let observed =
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
            return Err(invalid("inferred innovation indices must be unique and uncorrelated with all other innovations for inverse-gamma conjugacy"));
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
        &[y.len() + 1, augmented, augmented, 3],
    )?;
    let template = config.structural_model.with_static_regression(
        design,
        &config.coefficient_prior.mean,
        &config.coefficient_prior.covariance,
    )?;
    let chains = run_gibbs_chains(
        &schedule,
        config.seed,
        FIT_SEED_DOMAIN,
        |rng| {
            let variances: Vec<f64> = config
                .variance_priors
                .iter()
                .map(|prior| overdispersed_positive(prior.mode(), rng))
                .collect();
            let observation_variance =
                overdispersed_positive(config.observation_variance_prior.mode(), rng);
            Ok::<_, StateSpaceError>((template.clone(), variances, observation_variance))
        },
        |(model, variances, observation_variance), rng, retain| {
            model.set_variances(&config.innovation_indices, variances, *observation_variance);
            let states = model.sample_states_ffbs(y, rng)?;
            for (variance, (&index, &prior)) in variances.iter_mut().zip(
                config
                    .innovation_indices
                    .iter()
                    .zip(&config.variance_priors),
            ) {
                let ss = states
                    .windows(2)
                    .map(|pair| {
                        let predicted: f64 = config.structural_model.transition()
                            [index * d..(index + 1) * d]
                            .iter()
                            .zip(&pair[0][..d])
                            .map(|(a, b)| a * b)
                            .sum();
                        (pair[1][index] - predicted).powi(2)
                    })
                    .sum();
                *variance = prior.conditional_draw(y.len(), ss, rng)?;
            }
            let ss = y
                .iter()
                .zip(design)
                .zip(&states[1..])
                .filter(|((y, _), _)| y.is_finite())
                .map(|((&y, x), state)| {
                    let structural: f64 = config
                        .structural_model
                        .observation()
                        .iter()
                        .zip(state)
                        .map(|(a, b)| a * b)
                        .sum();
                    let regression: f64 = x.iter().zip(&state[d..]).map(|(a, b)| a * b).sum();
                    (y - structural - regression).powi(2)
                })
                .sum();
            *observation_variance = config
                .observation_variance_prior
                .conditional_draw(observed, ss, rng)?;
            Ok(retain.then(|| {
                let state = states.last().expect("validated nonempty data");
                RegressionDraw {
                    variances: variances.clone(),
                    observation_variance: *observation_variance,
                    coefficients: state[d..].to_vec(),
                    terminal_state: state[..d].to_vec(),
                }
            }))
        },
    )?;
    Ok(RegressionPosterior {
        config: config.clone(),
        chains,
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
    /// [`crate::diagnostics::fit_warnings`]), followed by a
    /// `known_limitation` record when the structural model is the local
    /// linear trend or the seasonal local level, whose state variances this
    /// sampler mixes slowly.
    pub fn warnings(&self) -> Vec<crate::diagnostics::FitWarning> {
        use crate::diagnostics::warnings::slow_state_variance_mixing;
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
        // Ranges measured by benchmarks/state_variance_mixing.py, which
        // samples both state variances; a config that fixes them has nothing
        // to mix.
        if self.config.is_local_linear_trend() {
            warnings.push(slow_state_variance_mixing(
                "the level and slope variances of a local linear trend fitted with exog",
                1.057,
                2.621,
            ));
        } else if self.config.seasonal && self.config.samples_first_two_variances() {
            warnings.push(slow_state_variance_mixing(
                "the level and seasonal variances of a seasonal local level fitted with exog",
                1.012,
                1.423,
            ));
        }
        warnings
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
            // The cost of moving it there is small and one-directional - the
            // conjugate update adds `scale / (shape + n / 2 - 1)`, so raising
            // the scale from 0.4 to 1.2 pushes the posterior mean up by about
            // 0.006 at that test's 250 rows, an eighth of its window. See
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
    fn deterministic_states_and_fixed_variances_raise_no_false_failure() {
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

        // A seasonal local level whose state variances are fixed samples none,
        // so it has none to mix slowly.
        let prior = InverseGammaPrior {
            shape: 3.0,
            scale: 0.4,
        };
        let seasonal = crate::bayesian_seasonal::BayesianSeasonalLocalLevelConfig {
            period: 4,
            initial_level: 0.0,
            initial_seasonal_effects: vec![0.0; 4],
            initial_level_variance: 4.0,
            initial_seasonal_variance: 1.0,
            level_variance_prior: prior,
            seasonal_variance_prior: prior,
            observation_variance_prior: prior,
            observation_noise: crate::bayesian_seasonal::ObservationNoise::Iid,
            num_chains: 2,
            num_warmup: 50,
            num_draws: 100,
            thinning: 1,
            seed: 5,
        };
        let mut fixed =
            RegressionConfig::from_seasonal(&seasonal, config().coefficient_prior).unwrap();
        let sampled = fixed.clone();
        fixed.innovation_indices.clear();
        fixed.variance_priors.clear();
        fixed.variance_names.clear();
        fixed.num_draws = 100;
        fixed.num_warmup = 50;
        let posterior = fit_regression(&y, &x, &fixed).unwrap();
        assert_eq!(fails(&posterior, WarningCode::KnownLimitation), 0);
        let mut sampled = sampled;
        sampled.num_draws = 100;
        sampled.num_warmup = 50;
        let posterior = fit_regression(&y, &x, &sampled).unwrap();
        assert_eq!(fails(&posterior, WarningCode::KnownLimitation), 1);

        // The same model with its sampled variances listed in the other order.
        let mut reversed = sampled;
        reversed.innovation_indices.reverse();
        reversed.variance_priors.reverse();
        reversed.variance_names.reverse();
        let posterior = fit_regression(&y, &x, &reversed).unwrap();
        assert_eq!(fails(&posterior, WarningCode::KnownLimitation), 1);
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
