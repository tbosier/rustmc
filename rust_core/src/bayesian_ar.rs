//! Conjugate Bayesian autoregression and posterior-predictive forecasting.
//!
//! For a caller-selected order `p >= 1`, the fitted model is
//!
//! ```text
//! y[t] = intercept + phi[1] y[t - 1] + ... + phi[p] y[t - p] + epsilon[t]
//! epsilon[t] ~ Normal(0, innovation_variance)
//! ```
//!
//! The likelihood is conditional on the first `p` observations. The prior is
//! the explicit Normal-Inverse-Gamma distribution
//!
//! ```text
//! innovation_variance ~ InverseGamma(variance_shape, variance_scale)
//! coefficients | innovation_variance
//!     ~ Normal(coefficient_mean, innovation_variance * coefficient_precision^-1)
//! ```
//!
//! where the inverse-gamma density is proportional to
//! `x^(-shape - 1) * exp(-scale / x)`. Coefficients are ordered as
//! `[intercept, lag_1, ..., lag_p]`.
//!
//! This is a direct observed-data autoregression, distinct from a latent
//! state-space AR model with an additional observation-noise layer.
//!
//! Posterior coefficient draws are deliberately **not** restricted to the
//! stationary region. This preserves the exact conjugate posterior. Users
//! who require a stationary model should inspect/filter draws explicitly or
//! use a correctly normalized constrained prior; no silent clipping occurs.
//!
//! Independent chains execute on the active Rayon pool (or its global pool),
//! while indexed collection preserves deterministic chain ordering.

use crate::diagnostics::DiagnosticsReport;
use crate::forecast_common::{
    check_forecast_size, checked_value_count, cholesky, invalid_config, path_means, path_quantiles,
    run_chains, sample_inverse_gamma, simulate_draws, solve_lower_transpose, split_paths,
    standard_normal, BayesianForecastError, DrawValues, ForecastQuantile,
    AR_FIT_SEED_DOMAIN as FIT_SEED_DOMAIN, AR_FORECAST_SEED_DOMAIN as FORECAST_SEED_DOMAIN,
    MAX_MATERIALIZED_VALUES,
};
use crate::forecast_diagnostics::parameter_diagnostics;
use crate::seeding::data_seed;

/// Explicit Normal-Inverse-Gamma prior for an AR(p) regression.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalInverseGammaPrior {
    /// Mean of `[intercept, lag_1, ..., lag_p]`.
    pub coefficient_mean: Vec<f64>,
    /// Symmetric positive-definite precision matrix before variance scaling.
    pub coefficient_precision: Vec<Vec<f64>>,
    /// Shape of the innovation-variance inverse-gamma prior.
    pub variance_shape: f64,
    /// Scale of the innovation-variance inverse-gamma prior.
    pub variance_scale: f64,
}

impl NormalInverseGammaPrior {
    /// Construct and validate a prior.
    ///
    /// The coefficient dimension must be at least two (intercept plus one
    /// lag), and `coefficient_precision` must be finite, symmetric, and
    /// positive definite.
    pub fn new(
        coefficient_mean: Vec<f64>,
        coefficient_precision: Vec<Vec<f64>>,
        variance_shape: f64,
        variance_scale: f64,
    ) -> Result<Self, BayesianForecastError> {
        let prior = Self {
            coefficient_mean,
            coefficient_precision,
            variance_shape,
            variance_scale,
        };
        let dimension = prior.coefficient_mean.len();
        if dimension < 2 {
            return Err(invalid_config(
                "coefficient prior must include an intercept and at least one lag",
            ));
        }
        dimension
            .checked_mul(dimension)
            .ok_or_else(|| invalid_config("coefficient prior precision dimensions overflow"))?;
        validate_prior(&prior, dimension)?;
        Ok(prior)
    }
}

/// Sampling configuration for a conjugate Bayesian AR(p) model.
#[derive(Debug, Clone, PartialEq)]
pub struct BayesianArConfig {
    pub order: usize,
    pub prior: NormalInverseGammaPrior,
    pub num_chains: usize,
    pub num_draws: usize,
    pub seed: u64,
}

/// One joint posterior draw.
#[derive(Debug, Clone, PartialEq)]
pub struct BayesianArPosteriorDraw {
    /// `[intercept, lag_1, ..., lag_p]`.
    pub coefficients: Vec<f64>,
    pub innovation_variance: f64,
}

impl DrawValues for BayesianArPosteriorDraw {
    fn values(&self) -> Vec<f64> {
        [&self.coefficients[..], &[self.innovation_variance]].concat()
    }
}

/// Exact conjugate posterior samples, preserving chain/draw provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct BayesianArPosterior {
    pub order: usize,
    /// The final `order` observations in chronological order.
    pub terminal_observations: Vec<f64>,
    /// Joint samples indexed as `[chain][draw]`.
    pub chains: Vec<Vec<BayesianArPosteriorDraw>>,
}

impl BayesianArPosterior {
    pub fn diagnostics(&self) -> DiagnosticsReport {
        let mut names = vec!["intercept".into()];
        names.extend((1..=self.order).map(|i| format!("lag_{i}")));
        names.push("innovation_variance".into());
        let samples = self
            .chains
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|d| {
                        let mut values = d.coefficients.clone();
                        values.push(d.innovation_variance);
                        values
                    })
                    .collect()
            })
            .collect::<Vec<_>>();
        parameter_diagnostics(&samples, &names)
    }

    /// Simulate coherent recursive conditional-mean and observation paths.
    ///
    /// At each horizon the conditional mean uses the already simulated
    /// observations from earlier horizons. Consequently each mean path is
    /// paired with, and conditional on, its corresponding observation path.
    pub fn forecast(
        &self,
        horizon: usize,
        seed: u64,
    ) -> Result<BayesianArForecast, BayesianForecastError> {
        if horizon == 0 {
            return Err(invalid_config("forecast horizon must be positive"));
        }
        if self.order == 0 {
            return Err(invalid_config("AR order must be positive"));
        }
        if self.terminal_observations.len() != self.order
            || self
                .terminal_observations
                .iter()
                .any(|value| !value.is_finite())
        {
            return Err(invalid_config(
                "posterior terminal observations must contain one finite value per lag",
            ));
        }
        if self.chains.is_empty() || self.chains.iter().any(Vec::is_empty) {
            return Err(invalid_config(
                "every posterior chain must contain at least one draw",
            ));
        }

        let expected_coefficients = self
            .order
            .checked_add(1)
            .ok_or_else(|| invalid_config("AR order is too large to represent its coefficients"))?;
        self.order
            .checked_add(horizon)
            .ok_or_else(|| invalid_config("AR forecast history length overflows"))?;
        check_forecast_size("AR forecast", &self.chains, horizon, 2)?;
        let per_draw = simulate_draws(
            &self.chains,
            seed,
            FORECAST_SEED_DOMAIN,
            |chain_index, draw_index, draw: &BayesianArPosteriorDraw, rng| {
                if draw.coefficients.len() != expected_coefficients
                    || draw.coefficients.iter().any(|value| !value.is_finite())
                {
                    return Err(invalid_config(
                        "each posterior draw must contain finite intercept and lag coefficients",
                    ));
                }
                validate_positive_finite("innovation variance", draw.innovation_variance)?;

                let mut history = self.terminal_observations.clone();
                history.reserve(horizon);
                let mut means = Vec::with_capacity(horizon);
                let mut observations = Vec::with_capacity(horizon);
                let innovation_sd = draw.innovation_variance.sqrt();
                for step in 0..horizon {
                    let mut mean = draw.coefficients[0];
                    for lag in 1..=self.order {
                        mean += draw.coefficients[lag] * history[history.len() - lag];
                    }
                    let observation = mean + standard_normal(rng) * innovation_sd;
                    if !mean.is_finite() || !observation.is_finite() {
                        // Failing names the draw rather than dropping it or
                        // returning an infinite path: a silently thinned
                        // forecast would misstate its own uncertainty, and an
                        // infinite one breaks every summary downstream.
                        return Err(BayesianForecastError::NumericalFailure(format!(
                            "recursive AR forecast left the floating-point range at step {} of \
                             {horizon} for chain {chain_index}, draw {draw_index} (coefficients \
                             {:?}); AR posterior draws are not restricted to the stationary \
                             region and this one grows without bound. Shorten the horizon, or \
                             remove nonstationary draws or use a prior concentrated on stationary \
                             coefficients before forecasting",
                            step + 1,
                            draw.coefficients
                        )));
                    }
                    means.push(mean);
                    observations.push(observation);
                    history.push(observation);
                }
                Ok([means, observations])
            },
        )?;
        let [conditional_mean_paths, observation_paths] = split_paths(per_draw);

        Ok(BayesianArForecast {
            conditional_mean_paths,
            observation_paths,
        })
    }
}

/// Posterior-predictive AR(p) paths indexed as `[chain][draw][forecast_step]`.
#[derive(Debug, Clone, PartialEq)]
pub struct BayesianArForecast {
    pub conditional_mean_paths: Vec<Vec<Vec<f64>>>,
    pub observation_paths: Vec<Vec<Vec<f64>>>,
}

impl BayesianArForecast {
    pub fn horizon(&self) -> usize {
        self.observation_paths
            .first()
            .and_then(|chain| chain.first())
            .map_or(0, Vec::len)
    }

    pub fn conditional_mean_means(&self) -> Result<Vec<f64>, BayesianForecastError> {
        path_means(&self.conditional_mean_paths)
    }

    pub fn observation_means(&self) -> Result<Vec<f64>, BayesianForecastError> {
        path_means(&self.observation_paths)
    }

    pub fn conditional_mean_quantiles(
        &self,
        probabilities: &[f64],
    ) -> Result<Vec<ForecastQuantile>, BayesianForecastError> {
        path_quantiles(&self.conditional_mean_paths, probabilities)
    }

    pub fn observation_quantiles(
        &self,
        probabilities: &[f64],
    ) -> Result<Vec<ForecastQuantile>, BayesianForecastError> {
        path_quantiles(&self.observation_paths, probabilities)
    }
}

/// Fit an exact conjugate Bayesian AR(p) model.
pub fn fit_bayesian_ar(
    observations: &[f64],
    config: &BayesianArConfig,
) -> Result<BayesianArPosterior, BayesianForecastError> {
    let dimension = validate_inputs(observations, config)?;
    let posterior = conjugate_posterior(observations, config.order, &config.prior)?;

    let chains = run_chains(
        config.num_chains,
        data_seed(config.seed, observations.iter().copied()),
        FIT_SEED_DOMAIN,
        |_, _, rng| {
            let mut chain = Vec::with_capacity(config.num_draws);
            for _ in 0..config.num_draws {
                let innovation_variance =
                    sample_inverse_gamma(posterior.shape, posterior.scale, rng)?;
                let standard_draw: Vec<f64> =
                    (0..dimension).map(|_| standard_normal(rng)).collect();
                let precision_scaled_draw =
                    solve_lower_transpose(&posterior.factor, dimension, &standard_draw);
                ensure_finite_vector("linear solve", &precision_scaled_draw)?;
                let innovation_sd = innovation_variance.sqrt();
                let centered: Vec<f64> = posterior
                    .mean
                    .iter()
                    .zip(precision_scaled_draw)
                    .map(|(mean, draw)| mean + innovation_sd * draw)
                    .collect();
                let coefficients = posterior.coefficients(&centered);
                ensure_finite_vector("sampled coefficients", &coefficients)?;
                chain.push(BayesianArPosteriorDraw {
                    coefficients,
                    innovation_variance,
                });
            }
            Ok::<_, BayesianForecastError>(chain)
        },
    )?;

    Ok(BayesianArPosterior {
        order: config.order,
        terminal_observations: observations[observations.len() - config.order..].to_vec(),
        chains,
    })
}

/// The Normal-Inverse-Gamma posterior of an equivalent model for the series
/// minus `center`. Its coefficients are the lag coefficients, which centering
/// leaves alone, followed by the intercept of the centered series. Given the
/// innovation variance `v` they are normal with this mean and precision
/// `factor factor' / v`.
struct ConjugatePosterior {
    center: f64,
    /// Row-major lower-triangular factor of the coefficient precision.
    factor: Vec<f64>,
    mean: Vec<f64>,
    shape: f64,
    scale: f64,
}

impl ConjugatePosterior {
    /// The intercept and lag coefficients of the original series.
    fn coefficients(&self, centered: &[f64]) -> Vec<f64> {
        let (intercept, lags) = centered.split_last().expect("an intercept");
        let mut coefficients = Vec::with_capacity(centered.len());
        coefficients.push(intercept + self.center * (1.0 - lags.iter().sum::<f64>()));
        coefficients.extend(lags);
        coefficients
    }
}

/// The triangular factor of a least-squares problem, built one row at a time by
/// orthogonal rotations. Summing the rows' outer products instead would square
/// the problem's condition number.
struct RotatedRows {
    dimension: usize,
    /// Row-major and lower-triangular: the transpose of the usual `R`.
    factor: Vec<f64>,
    target: Vec<f64>,
    sum_of_squares: f64,
}

impl RotatedRows {
    fn new(dimension: usize) -> Self {
        Self {
            dimension,
            factor: vec![0.0; dimension * dimension],
            target: vec![0.0; dimension],
            sum_of_squares: 0.0,
        }
    }

    /// Adds one row and its target, overwriting `row`.
    fn push(&mut self, row: &mut [f64], mut target: f64) {
        for pivot in 0..self.dimension {
            if row[pivot] == 0.0 {
                continue;
            }
            let diagonal = self.factor[pivot * self.dimension + pivot];
            let length = diagonal.hypot(row[pivot]);
            let (cosine, sine) = (diagonal / length, row[pivot] / length);
            let rotate = |stored: &mut f64, entry: &mut f64| {
                let (a, b) = (*stored, *entry);
                *stored = cosine * a + sine * b;
                *entry = cosine * b - sine * a;
            };
            for (k, entry) in row.iter_mut().enumerate().skip(pivot) {
                rotate(&mut self.factor[k * self.dimension + pivot], entry);
            }
            rotate(&mut self.target[pivot], &mut target);
        }
        self.sum_of_squares += target * target;
    }
}

fn conjugate_posterior(
    observations: &[f64],
    order: usize,
    prior: &NormalInverseGammaPrior,
) -> Result<ConjugatePosterior, BayesianForecastError> {
    let dimension = order + 1;
    // Fit the series minus a typical value, so that a high level costs no
    // precision: the lags of the original series are nearly multiples of the
    // intercept's column of ones. The median of up to 101 evenly spaced
    // observations is one of them, resists outliers and needs little memory.
    let stride = observations.len().div_ceil(101);
    let mut sample: Vec<f64> = observations.iter().copied().step_by(stride).collect();
    sample.sort_unstable_by(f64::total_cmp);
    let center = sample[sample.len() / 2];

    // With `P = L L'` the prior is the rows `L' (coefficients - prior mean)`.
    // Only the first has the intercept, which is the centered one plus
    // `center * (1 - sum of the lag coefficients)`. That row can be far larger
    // than the others, so it goes in first and the intercept's column last:
    // then no later row takes on its size.
    let prior_factor = factor_positive_definite(
        &flatten(&prior.coefficient_precision),
        dimension,
        "coefficient prior precision",
    )?;
    let mut rows = RotatedRows::new(dimension);
    let mut row = vec![0.0; dimension];
    for k in 0..dimension {
        let entry = |j: usize| prior_factor[j * dimension + k];
        let shift = if k == 0 { center * entry(0) } else { 0.0 };
        for lag in 1..dimension {
            row[lag - 1] = entry(lag) - shift;
        }
        row[order] = if k == 0 { entry(0) } else { 0.0 };
        let target = (0..dimension)
            .map(|j| entry(j) * prior.coefficient_mean[j])
            .sum::<f64>()
            - shift;
        rows.push(&mut row, target);
    }
    for time in order..observations.len() {
        for lag in 1..dimension {
            row[lag - 1] = observations[time - lag] - center;
        }
        row[order] = 1.0;
        rows.push(&mut row, observations[time] - center);
    }
    let RotatedRows {
        factor,
        target,
        sum_of_squares,
        ..
    } = rows;
    ensure_finite_vector("posterior precision factor", &factor)?;
    ensure_finite_vector("posterior right-hand side", &target)?;
    let mean = solve_lower_transpose(&factor, dimension, &target);
    ensure_finite_vector("posterior mean", &mean)?;

    let shape = prior.variance_shape + (observations.len() - order) as f64 / 2.0;
    let scale = prior.variance_scale + 0.5 * sum_of_squares;
    validate_positive_finite("posterior variance shape", shape)?;
    validate_positive_finite("posterior variance scale", scale)?;
    Ok(ConjugatePosterior {
        center,
        factor,
        mean,
        shape,
        scale,
    })
}

fn validate_inputs(
    observations: &[f64],
    config: &BayesianArConfig,
) -> Result<usize, BayesianForecastError> {
    if config.order == 0 {
        return Err(invalid_config("AR order must be at least one"));
    }
    let dimension = config
        .order
        .checked_add(1)
        .ok_or_else(|| invalid_config("AR order is too large to represent its coefficients"))?;
    dimension
        .checked_mul(dimension)
        .ok_or_else(|| invalid_config("AR coefficient precision dimensions overflow"))?;
    if observations.len() <= config.order {
        return Err(BayesianForecastError::InvalidObservations(format!(
            "AR({}) requires more than {} observations for its conditional likelihood",
            config.order, config.order
        )));
    }
    if observations.iter().any(|value| !value.is_finite()) {
        return Err(BayesianForecastError::InvalidObservations(
            "AR observations must all be finite; missing values are not currently supported".into(),
        ));
    }
    if config.num_chains == 0 {
        return Err(invalid_config("number of chains must be positive"));
    }
    if config.num_draws == 0 {
        return Err(invalid_config("number of posterior draws must be positive"));
    }
    checked_value_count(
        "AR posterior",
        &[config.num_chains, config.num_draws, dimension + 1],
        MAX_MATERIALIZED_VALUES,
    )?;
    validate_prior(&config.prior, dimension)?;
    Ok(dimension)
}

fn validate_prior(
    prior: &NormalInverseGammaPrior,
    dimension: usize,
) -> Result<(), BayesianForecastError> {
    if prior.coefficient_mean.len() != dimension {
        return Err(invalid_config(format!(
            "coefficient prior mean must have length {dimension}"
        )));
    }
    if prior
        .coefficient_mean
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(invalid_config(
            "coefficient prior mean must contain only finite values",
        ));
    }
    if prior.coefficient_precision.len() != dimension
        || prior
            .coefficient_precision
            .iter()
            .any(|row| row.len() != dimension)
    {
        return Err(invalid_config(format!(
            "coefficient prior precision must have shape {dimension} by {dimension}"
        )));
    }
    if prior
        .coefficient_precision
        .iter()
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err(invalid_config(
            "coefficient prior precision must contain only finite values",
        ));
    }
    validate_symmetric(&prior.coefficient_precision)?;
    validate_positive_finite("variance prior shape", prior.variance_shape)?;
    validate_positive_finite("variance prior scale", prior.variance_scale)?;
    // Factoring is how positive definiteness is established. The fit factors
    // the matrix again when it needs the result.
    factor_positive_definite(
        &flatten(&prior.coefficient_precision),
        dimension,
        "coefficient prior precision",
    )?;
    Ok(())
}

fn validate_symmetric(matrix: &[Vec<f64>]) -> Result<(), BayesianForecastError> {
    for (row_index, row) in matrix.iter().enumerate() {
        for (column_index, &value) in row.iter().take(row_index).enumerate() {
            let transposed = matrix[column_index][row_index];
            // Precision entries also carry units; use the marginal scale
            // for this pair instead of accepting absolute asymmetry below 1.
            let scale = (matrix[row_index][row_index].abs().sqrt()
                * matrix[column_index][column_index].abs().sqrt())
            .max(value.abs())
            .max(transposed.abs());
            if (value - transposed).abs() > 1e-12 * scale {
                return Err(invalid_config(
                    "coefficient prior precision must be symmetric",
                ));
            }
        }
    }
    Ok(())
}

fn flatten(matrix: &[Vec<f64>]) -> Vec<f64> {
    matrix.iter().flatten().copied().collect()
}

/// Cholesky factor of a row-major precision matrix, reporting a failed pivot
/// as a configuration error naming the matrix.
fn factor_positive_definite(
    matrix: &[f64],
    dimension: usize,
    name: &str,
) -> Result<Vec<f64>, BayesianForecastError> {
    cholesky(matrix, dimension)
        .map_err(|()| invalid_config(format!("{name} must be positive definite")))
}

fn ensure_finite_vector(name: &str, values: &[f64]) -> Result<(), BayesianForecastError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(BayesianForecastError::NumericalFailure(format!(
            "{name} contains a non-finite value"
        )));
    }
    Ok(())
}

fn validate_positive_finite(name: &str, value: f64) -> Result<(), BayesianForecastError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(invalid_config(format!(
            "{name} must be finite and strictly positive"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn prior_precision_symmetry_is_independent_of_coefficient_units() {
        for scale in [1e-20, 1e-14, 1.0, 1e20] {
            let asymmetric = vec![vec![scale, 0.0], vec![0.5 * scale, scale]];
            assert!(NormalInverseGammaPrior::new(vec![0.0; 2], asymmetric, 3.0, 1.0).is_err());
            let symmetric = vec![vec![scale, 0.5 * scale], vec![0.5 * scale, scale]];
            NormalInverseGammaPrior::new(vec![0.0; 2], symmetric, 3.0, 1.0).unwrap();
        }
        let heteroscaled = vec![vec![1e-14, 5e-8], vec![5e-8, 1.0]];
        NormalInverseGammaPrior::new(vec![0.0; 2], heteroscaled, 3.0, 1.0).unwrap();
    }

    #[test]
    fn fit_and_forecast_are_bitwise_identical_across_rayon_pool_sizes() {
        let observations = simulate_ar2(120, 43);
        let fit_config = config(2, 44);
        let run = || {
            let posterior = fit_bayesian_ar(&observations, &fit_config).unwrap();
            let forecast = posterior.forecast(6, 45).unwrap();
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

    fn diagonal_prior(order: usize) -> NormalInverseGammaPrior {
        let dimension = order + 1;
        let mut precision = vec![vec![0.0; dimension]; dimension];
        for (index, row) in precision.iter_mut().enumerate() {
            row[index] = 0.2;
        }
        NormalInverseGammaPrior {
            coefficient_mean: vec![0.0; dimension],
            coefficient_precision: precision,
            variance_shape: 2.5,
            variance_scale: 0.5,
        }
    }

    fn config(order: usize, seed: u64) -> BayesianArConfig {
        BayesianArConfig {
            order,
            prior: diagonal_prior(order),
            num_chains: 2,
            num_draws: 500,
            seed,
        }
    }

    fn simulate_ar2(length: usize, seed: u64) -> Vec<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut values = vec![0.1, -0.1];
        while values.len() < length {
            let end = values.len();
            let mean = 0.35 + 0.65 * values[end - 1] - 0.2 * values[end - 2];
            values.push(mean + 0.4 * standard_normal(&mut rng));
        }
        values
    }

    #[test]
    fn fits_caller_selected_order_with_seeded_chain_draw_shapes() {
        let observations = simulate_ar2(500, 10);
        let posterior = fit_bayesian_ar(&observations, &config(2, 11)).unwrap();
        assert_eq!(posterior.order, 2);
        assert_eq!(posterior.terminal_observations, observations[498..]);
        assert_eq!(posterior.chains.len(), 2);
        assert!(posterior.chains.iter().all(|chain| chain.len() == 500));
        assert!(posterior
            .chains
            .iter()
            .flatten()
            .all(|draw| draw.coefficients.len() == 3));
        assert_eq!(
            posterior,
            fit_bayesian_ar(&observations, &config(2, 11)).unwrap()
        );
        assert_ne!(posterior.chains[0], posterior.chains[1]);

        let draw_count = posterior.chains.iter().map(Vec::len).sum::<usize>() as f64;
        let coefficient_means: Vec<f64> = (0..3)
            .map(|index| {
                posterior
                    .chains
                    .iter()
                    .flatten()
                    .map(|draw| draw.coefficients[index])
                    .sum::<f64>()
                    / draw_count
            })
            .collect();
        assert!((coefficient_means[0] - 0.35).abs() < 0.1);
        assert!((coefficient_means[1] - 0.65).abs() < 0.1);
        assert!((coefficient_means[2] + 0.2).abs() < 0.1);
    }

    #[test]
    fn recursive_forecasts_are_coherent_and_empirical_summaries_are_exact() {
        let posterior = fit_bayesian_ar(&simulate_ar2(200, 20), &config(2, 21)).unwrap();
        let forecast = posterior.forecast(5, 22).unwrap();
        assert_eq!(forecast, posterior.forecast(5, 22).unwrap());
        assert_eq!(forecast.horizon(), 5);
        assert_eq!(forecast.conditional_mean_paths.len(), 2);
        assert!(forecast
            .observation_paths
            .iter()
            .all(|chain| chain.len() == 500));

        for (chain_index, chain) in posterior.chains.iter().enumerate() {
            for (draw_index, draw) in chain.iter().enumerate() {
                let mut history = posterior.terminal_observations.clone();
                for step in 0..5 {
                    let expected = draw.coefficients[0]
                        + draw.coefficients[1] * history[history.len() - 1]
                        + draw.coefficients[2] * history[history.len() - 2];
                    assert_eq!(
                        forecast.conditional_mean_paths[chain_index][draw_index][step],
                        expected
                    );
                    history.push(forecast.observation_paths[chain_index][draw_index][step]);
                }
            }
        }

        let means = forecast.observation_means().unwrap();
        let manual_first = forecast
            .observation_paths
            .iter()
            .flatten()
            .map(|path| path[0])
            .sum::<f64>()
            / 1000.0;
        // `observation_means` centres and scales the draws before it sums them,
        // so that a forecast near the top of the representable range still has a
        // representable mean. It therefore no longer reproduces a naive running
        // sum bit for bit; neither form is the correctly rounded answer, and
        // here they agree to within eight ulp of the mean.
        assert!(
            (means[0] - manual_first).abs() <= 8.0 * f64::EPSILON * manual_first.abs(),
            "{} vs {manual_first}",
            means[0]
        );
        let quantiles = forecast
            .observation_quantiles(&[0.025, 0.5, 0.975])
            .unwrap();
        let mut ordered_first: Vec<f64> = forecast
            .observation_paths
            .iter()
            .flatten()
            .map(|path| path[0])
            .collect();
        ordered_first.sort_by(f64::total_cmp);
        let quantile_index = 0.025 * (ordered_first.len() - 1) as f64;
        let lower_index = quantile_index.floor() as usize;
        let upper_index = quantile_index.ceil() as usize;
        let weight = quantile_index - lower_index as f64;
        let expected_lower = ordered_first[lower_index]
            + (ordered_first[upper_index] - ordered_first[lower_index]) * weight;
        assert_eq!(quantiles[0].values[0], expected_lower);
        for step in 0..5 {
            assert!(quantiles[0].values[step] <= quantiles[1].values[step]);
            assert!(quantiles[1].values[step] <= quantiles[2].values[step]);
        }
    }

    /// Largest error of a conjugate posterior against exact values: of a mean in
    /// units of its standard deviation at unit innovation variance, of a covariance
    /// relative to the standard deviations of its two coefficients, and of the scale
    /// relative to itself. `covariance` lists the lower triangle by rows.
    fn posterior_error(
        posterior: &ConjugatePosterior,
        mean: &[f64],
        scale: f64,
        covariance: &[f64],
    ) -> f64 {
        let d = mean.len();
        let whitened: Vec<Vec<f64>> = (0..d)
            .map(|i| {
                let unit: Vec<f64> = (0..d).map(|j| f64::from(i == j)).collect();
                crate::forecast_common::solve_lower(&posterior.factor, d, &unit)
            })
            .collect();
        let exact = |i: usize, j: usize| covariance[i * (i + 1) / 2 + j];
        let mut worst = (posterior.scale / scale - 1.0).abs();
        for i in 0..d {
            worst = worst.max((posterior.mean[i] - mean[i]).abs() / exact(i, i).sqrt());
            for j in 0..=i {
                let got: f64 = whitened[i]
                    .iter()
                    .zip(&whitened[j])
                    .map(|(a, b)| a * b)
                    .sum();
                worst = worst.max((got - exact(i, j)).abs() / (exact(i, i) * exact(j, j)).sqrt());
            }
        }
        worst
    }

    /// The expected values are the closed form in exact rational arithmetic
    /// (Python's `fractions`), and the integers keep every level exact in f64.
    /// Normal equations, which this fit once used, lose digits as the square of
    /// the level.
    #[test]
    fn a_high_level_costs_the_conjugate_posterior_no_precision() {
        let shifts = [
            3, -1, 4, 1, -5, 9, 2, -6, 5, 3, -5, 8, 9, -7, 9, 3, 2, -3, 8, 4, 6, -2, 6, 4,
        ];
        let unit = 1.0 / 4096.0;
        let prior = NormalInverseGammaPrior::new(
            vec![0.5, 0.25, -0.25],
            vec![
                vec![8.0 * unit, 2.0 * unit, 0.0],
                vec![2.0 * unit, 4.0 * unit, -unit],
                vec![0.0, -unit, 4.0 * unit],
            ],
            2.0,
            1.5,
        )
        .unwrap();
        for (level, mean, scale, covariance, step) in [
            (
                0.0,
                [
                    -0.6607965652780342,
                    -0.5667877759106145,
                    -1.4704759876341198,
                ],
                158.29458369037968,
                [
                    0.002198260678455934,
                    0.000972947263409927,
                    0.0022534442426978166,
                    0.0024395869076803164,
                    0.002654356459167417,
                    0.049518095651653035,
                ],
                -4.831635880643997,
            ),
            (
                1e4,
                [0.44249587363575765, 0.5557085681337277, 0.30016423033118356],
                545.791407322717,
                [
                    0.0006275972538946978,
                    -0.0006250550850622727,
                    0.00062762715001288,
                    -8.11350863793296e-05,
                    8.974614185240561e-05,
                    0.045476657657522374,
                ],
                1.4097858083681243,
            ),
            (
                1e8,
                [0.4433883830002604, 0.5566116154971248, 0.30317415184314067],
                546.1065868769872,
                [
                    0.0006263336104287296,
                    -0.0006263336096916054,
                    0.0006263336090056858,
                    -8.540890274600736e-05,
                    8.540935723515763e-05,
                    0.045466192877452634,
                ],
                1.4163973813347754,
            ),
            (
                1e11,
                [0.44338838399192476, 0.5566116160065904, 0.3031743111142779],
                546.1065873965618,
                [
                    0.0006263336097112509,
                    -0.0006263336097105391,
                    0.0006263336097098274,
                    -8.540912837106184e-05,
                    8.540912882551027e-05,
                    0.045466192154623095,
                ],
                1.4163975431259739,
            ),
        ] {
            let y: Vec<f64> = shifts.iter().map(|&s| level + f64::from(s)).collect();
            let posterior = conjugate_posterior(&y, 2, &prior).unwrap();
            assert_eq!(posterior.center, level + 3.0);
            assert_eq!(posterior.shape, 13.0);
            let error = posterior_error(&posterior, &mean, scale, &covariance);
            assert!(error < 1e-11, "level {level}: {error:e}");

            // The draws are for the original series. Rounding alone moves a sum
            // of terms this large by a few units in its last place.
            let mut sampling = config(2, 5);
            (sampling.num_chains, sampling.num_draws) = (4, 5_000);
            sampling.prior = prior.clone();
            let changes: Vec<f64> = fit_bayesian_ar(&y, &sampling)
                .unwrap()
                .chains
                .iter()
                .flatten()
                .map(|draw| {
                    let c = &draw.coefficients;
                    c[0] + c[1] * y[23] + c[2] * y[22] - y[23]
                })
                .collect();
            let count = changes.len() as f64;
            let average = changes.iter().sum::<f64>() / count;
            let variance = changes.iter().map(|v| (v - average).powi(2)).sum::<f64>() / count;
            let row = [y[23] - posterior.center, y[22] - posterior.center, 1.0];
            let exact_variance = scale / 12.0
                * (0..3)
                    .flat_map(|i| (0..3).map(move |j| (i, j)))
                    .map(|(i, j)| {
                        row[i] * row[j] * covariance[i.max(j) * (i.max(j) + 1) / 2 + i.min(j)]
                    })
                    .sum::<f64>();
            let error = 5.0 * (exact_variance / count).sqrt() + 8.0 * f64::EPSILON * level;
            assert!((average - step).abs() < error, "level {level}: {average}");
            assert!(
                (variance / exact_variance - 1.0).abs() < 0.06,
                "level {level}: {variance}"
            );
        }
    }

    /// Two lags that are identical in the data, so that only a vague prior tells
    /// them apart, and a long series whose rounding errors could add up.
    #[test]
    fn collinear_lags_and_long_series_keep_the_conjugate_posterior_exact() {
        let diagonal = |values: &[f64]| {
            let row = |i| (0..values.len()).map(move |j| if i == j { values[i] } else { 0.0 });
            let precision = (0..values.len()).map(|i| row(i).collect()).collect();
            NormalInverseGammaPrior::new(vec![0.0; values.len()], precision, 2.0, 1.5).unwrap()
        };
        let level = 57e9;
        let posterior = conjugate_posterior(
            &[level, level, level, level + 10.0],
            2,
            &diagonal(&[1.0, 1e-12, 1e-12]),
        )
        .unwrap();
        let error = posterior_error(
            &posterior,
            &[0.5000000000438597, 0.5000000000438597, 5.0],
            26.50000000000025,
            &[
                5e11,
                -5e11,
                5e11,
                4.3859649122807014e-12,
                4.3859649122807014e-12,
                0.5,
            ],
        );
        assert!(error < 1e-11, "{error:e}");

        let y: Vec<f64> = (0..20_001)
            .map(|t| 1e11 + if t % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let posterior = conjugate_posterior(&y, 1, &diagonal(&[1e-22, 1.0])).unwrap();
        let error = posterior_error(
            &posterior,
            &[-0.9998500149985001, -1.9998500149985012],
            3.9997750224977504,
            &[
                4.999500049995001e-05,
                4.999500049995003e-05,
                9.999500049995005e-05,
            ],
        );
        assert!(error < 1e-10, "{error:e}");
    }

    #[test]
    fn posterior_draws_match_conjugate_variance_and_coefficient_scale() {
        let observations = simulate_ar2(400, 30);
        let mut sampling_config = config(2, 31);
        sampling_config.num_chains = 4;
        sampling_config.num_draws = 2_000;
        let posterior = fit_bayesian_ar(&observations, &sampling_config).unwrap();

        let draws: Vec<&BayesianArPosteriorDraw> = posterior.chains.iter().flatten().collect();
        let variance_mean = draws
            .iter()
            .map(|draw| draw.innovation_variance)
            .sum::<f64>()
            / draws.len() as f64;
        assert!((variance_mean - 0.16).abs() < 0.035, "{variance_mean}");

        let lag_one_mean =
            draws.iter().map(|draw| draw.coefficients[1]).sum::<f64>() / draws.len() as f64;
        assert!((lag_one_mean - 0.65).abs() < 0.12, "{lag_one_mean}");
    }

    #[test]
    fn rejects_invalid_orders_data_counts_priors_and_sampling_counts() {
        let observations = [1.0, 2.0, 3.0];
        assert!(NormalInverseGammaPrior::new(
            vec![0.0, 0.0],
            vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            2.0,
            1.0,
        )
        .is_ok());
        assert!(NormalInverseGammaPrior::new(vec![0.0], vec![vec![1.0]], 2.0, 1.0).is_err());
        let mut invalid = config(1, 1);
        invalid.order = 0;
        assert!(fit_bayesian_ar(&observations, &invalid).is_err());
        assert!(fit_bayesian_ar(&[1.0], &config(1, 1)).is_err());
        assert!(fit_bayesian_ar(&[1.0, f64::NAN], &config(1, 1)).is_err());
        assert!(fit_bayesian_ar(&[1.0, f64::INFINITY], &config(1, 1)).is_err());

        let mut invalid = config(1, 1);
        invalid.prior.coefficient_mean.pop();
        assert!(fit_bayesian_ar(&observations, &invalid).is_err());
        let mut invalid = config(1, 1);
        invalid.prior.coefficient_precision = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
        assert!(fit_bayesian_ar(&observations, &invalid).is_err());
        let mut invalid = config(1, 1);
        invalid.prior.coefficient_precision[0][1] = 0.1;
        assert!(fit_bayesian_ar(&observations, &invalid).is_err());
        let mut invalid = config(1, 1);
        invalid.prior.variance_scale = 0.0;
        assert!(fit_bayesian_ar(&observations, &invalid).is_err());
        let mut invalid = config(1, 1);
        invalid.num_chains = 0;
        assert!(fit_bayesian_ar(&observations, &invalid).is_err());
        let mut invalid = config(1, 1);
        invalid.num_draws = 0;
        assert!(fit_bayesian_ar(&observations, &invalid).is_err());
    }

    #[test]
    fn unconstrained_explosive_draws_are_not_silently_changed() {
        let posterior = BayesianArPosterior {
            order: 1,
            terminal_observations: vec![2.0],
            chains: vec![vec![BayesianArPosteriorDraw {
                coefficients: vec![0.0, 1.5],
                innovation_variance: 1e-30,
            }]],
        };
        let forecast = posterior.forecast(3, 40).unwrap();
        let means = &forecast.conditional_mean_paths[0][0];
        assert!(means[0] > 2.9 && means[1] > means[0] && means[2] > means[1]);
    }

    #[test]
    fn an_overflowing_explosive_draw_is_named_rather_than_dropped() {
        let stable = BayesianArPosteriorDraw {
            coefficients: vec![0.0, 0.5],
            innovation_variance: 1.0,
        };
        let explosive = BayesianArPosteriorDraw {
            coefficients: vec![0.0, 1e10],
            innovation_variance: 1.0,
        };
        let posterior = BayesianArPosterior {
            order: 1,
            terminal_observations: vec![2.0],
            chains: vec![vec![stable.clone(); 3], vec![stable, explosive]],
        };
        let message = posterior.forecast(40, 41).unwrap_err().to_string();
        assert!(message.contains("chain 1, draw 1"), "{message}");
        assert!(message.contains("step 31 of 40"), "{message}");
        assert!(message.contains("stationary"), "{message}");
        // A horizon it survives is returned unchanged, explosive draw included.
        let forecast = posterior.forecast(5, 41).unwrap();
        assert!(forecast.conditional_mean_paths[1][1][4] > 1e40);
    }
}
