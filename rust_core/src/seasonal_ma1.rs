//! The Kalman filter of the seasonal local level with MA(1) observation noise.
//!
//! The model is the seasonal local level of [`crate::bayesian_seasonal`] with
//! its independent errors replaced by
//!
//! ```text
//! e[t] = eps[t] + coefficient * eps[t - 1],   eps[t] ~ Normal(0, innovation_variance)
//! ```
//!
//! for `t = 0, 1, ...`, with the pre-sample `eps[-1]` drawn from the same
//! distribution, so the noise is the stationary MA(1) process and every `e[t]`
//! has variance `innovation_variance (1 + coefficient^2)`.
//!
//! The filter carries the augmented state `[x[t], eps[t]]`: the level, the
//! `period - 1` seasonal states, and the noise innovation. Predicting the next
//! observation needs `x[t + 1]` and `eps[t]`, which the transition gives
//! exactly, plus `eps[t + 1]`, which is new and independent of everything
//! before it; after the update the old innovation is dropped and the new one
//! kept. The prediction-error variance is therefore at least
//! `innovation_variance`, so the filter never divides by zero, and the
//! likelihood is exact: the tests compare it with a dense multivariate normal
//! density built from the covariance of the whole series.
//!
//! The filter works on a square root of the covariance, updated by plane
//! rotations, so that a variance many orders of magnitude below the largest
//! one keeps its precision and stays positive. The transition is applied as an
//! operator rather than a matrix: the level and the innovation carry over, the
//! new seasonal state is minus the sum of the previous `period - 1`, and the
//! rest shift by one. A step costs `O(period^2)` rather than the
//! `O(period^3)` of a dense product and a fresh triangular factor, which
//! matters because the sampler evaluates the likelihood a few dozen times per
//! sweep.

use crate::bayesian_seasonal::next_seasonal_mean;
use crate::forecast_common::{in_open_unit_interval, numerical, BayesianForecastError};
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

const LOG_2_PI: f64 = 1.837_877_066_409_345_5;

/// The four parameters the filter depends on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Ma1Parameters {
    pub level_variance: f64,
    pub seasonal_variance: f64,
    /// The variance of `eps[t]`, the model's `observation_variance`.
    pub innovation_variance: f64,
    pub coefficient: f64,
}

/// The prior of the initial seasonal state `x[-1]` and the filter's buffers.
///
/// The filter keeps a lower-triangular square root `L` of the covariance,
/// `P = L L'`, never `P` itself, so every covariance it implies is positive
/// semidefinite however small its eigenvalues are next to its largest, and a
/// variance is a sum of squares rather than a difference.
///
/// Internally the state is ordered level, then seasonal states oldest first,
/// then the innovation, so that the seasonal transition moves each row of `L`
/// up by one and a sweep of plane rotations restores the triangle in
/// `O(period^2)`. A row and column after the innovation hold the previous
/// innovation while an observation is conditioned on. Every entry above the
/// diagonal is exactly zero after each step, and every reader of the factor
/// reads only the lower triangle.
///
/// The level is filtered relative to the initial level, `origin`: the filter
/// subtracts it from each observation and adds it back to the terminal level,
/// so a series far from zero loses no more precision than its distance from
/// the initial level costs.
#[derive(Debug, Clone)]
pub(crate) struct SeasonalMa1Filter {
    period: usize,
    /// The initial level, which the filtered level is measured from.
    origin: f64,
    /// Mean of `x[-1]` in the internal order, the level relative to `origin`.
    initial_mean: Vec<f64>,
    initial_level_variance: f64,
    initial_seasonal_variance: f64,
    /// Mean of `[x[t], eps[t], scratch]` in the internal order.
    mean: Vec<f64>,
    /// Row-major lower-triangular square root of the covariance of
    /// `[x[t], eps[t], scratch]`, `period + 2` columns wide.
    factor: Vec<f64>,
    /// The covariance of the state with the observation over the square
    /// root of the observation's variance, then a rank-one update's vector.
    column: Vec<f64>,
    /// The observation's coefficients times the factor.
    row: Vec<f64>,
}

/// What can stop the filter: the parameters, or a prediction-error variance
/// that is not finite and positive.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FilterFailure(String);

impl SeasonalMa1Filter {
    /// `initial_seasonal_effects` is one cycle in forecast order, as in
    /// [`crate::bayesian_seasonal::BayesianSeasonalLocalLevelConfig`]. In
    /// the model's own order, seasonal state `k` (newest first) takes effect
    /// `period - k`; internally that state sits at index `period - k`, so
    /// internal index `j` takes effect `j`.
    pub(crate) fn new(
        period: usize,
        initial_level: f64,
        initial_seasonal_effects: &[f64],
        initial_level_variance: f64,
        initial_seasonal_variance: f64,
    ) -> Self {
        assert!(period >= 2 && initial_seasonal_effects.len() == period);
        let mut initial_mean = initial_seasonal_effects.to_vec();
        initial_mean[0] = 0.0;
        let width = period + 2;
        Self {
            period,
            origin: initial_level,
            initial_mean,
            initial_level_variance,
            initial_seasonal_variance,
            mean: vec![0.0; width],
            factor: vec![0.0; width * width],
            column: vec![0.0; width],
            row: vec![0.0; width],
        }
    }

    /// The internal index of model state `state`: the level stays first,
    /// seasonal state `k` (newest first) moves to `period - k`, and the
    /// innovation stays last.
    fn internal(&self, state: usize) -> usize {
        if state == 0 || state == self.period {
            state
        } else {
            self.period - state
        }
    }

    /// Log density of `observations` given `parameters`, with every state and
    /// innovation integrated out; `NaN` observations add nothing. `-inf`
    /// where the filter breaks down or a parameter is out of range, which the
    /// slice sampler treats as zero density.
    pub(crate) fn log_likelihood(
        &mut self,
        observations: &[f64],
        parameters: Ma1Parameters,
    ) -> f64 {
        match self.run(observations, parameters) {
            Ok(value) if value.is_finite() => value,
            _ => f64::NEG_INFINITY,
        }
    }

    /// Draw `[x[T - 1], eps[T - 1]]` from its distribution given
    /// `parameters` and every observation, the filter's last filtered
    /// distribution: the terminal state in the model's order, then the
    /// terminal innovation. The draw is the mean plus the square root times
    /// `period + 1` standard normals, so no covariance is factored.
    pub(crate) fn sample_terminal<R: Rng + ?Sized>(
        &mut self,
        observations: &[f64],
        parameters: Ma1Parameters,
        rng: &mut R,
    ) -> Result<(Vec<f64>, f64), BayesianForecastError> {
        self.run(observations, parameters)
            .map_err(|FilterFailure(message)| numerical(message))?;
        let d = self.period + 1;
        let width = self.period + 2;
        let standard: Vec<f64> = (0..d).map(|_| StandardNormal.sample(rng)).collect();
        let mut draw = vec![0.0; d];
        for (state, value) in draw.iter_mut().enumerate() {
            let row = self.internal(state);
            *value = self.mean[row]
                + (0..=row)
                    .map(|column| self.factor[row * width + column] * standard[column])
                    .sum::<f64>();
        }
        if draw.iter().any(|value| !value.is_finite()) {
            return Err(numerical("seasonal MA(1) terminal draw is not finite"));
        }
        draw[0] += self.origin;
        if !draw[0].is_finite() {
            return Err(numerical("seasonal MA(1) terminal draw is not finite"));
        }
        let innovation = draw.pop().expect("the state holds the innovation");
        Ok((draw, innovation))
    }

    /// Filter to the end of `observations`, leaving the last filtered moments
    /// in `mean` and `factor`, and return the log likelihood.
    fn run(
        &mut self,
        observations: &[f64],
        parameters: Ma1Parameters,
    ) -> Result<f64, FilterFailure> {
        let Ma1Parameters {
            level_variance,
            seasonal_variance,
            innovation_variance,
            coefficient,
        } = parameters;
        for (name, variance) in [
            ("level", level_variance),
            ("seasonal", seasonal_variance),
            ("innovation", innovation_variance),
        ] {
            if !variance.is_finite() || variance <= 0.0 {
                return Err(FilterFailure(format!(
                    "{name} variance must be finite and strictly positive"
                )));
            }
        }
        if !in_open_unit_interval(coefficient) {
            return Err(FilterFailure(
                "MA(1) coefficient must lie strictly between -1 and 1".into(),
            ));
        }
        let p = self.period;
        let width = p + 2;
        let newest = p - 1;
        let sigma = innovation_variance.sqrt();
        let level_sd = level_variance.sqrt();
        let seasonal_sd = seasonal_variance.sqrt();
        // x[-1] from its prior, and the pre-sample eps[-1] independent of it.
        self.mean[..p].copy_from_slice(&self.initial_mean);
        self.mean[p] = 0.0;
        self.mean[p + 1] = 0.0;
        self.factor.iter_mut().for_each(|value| *value = 0.0);
        self.factor[0] = self.initial_level_variance.sqrt();
        for state in 1..p {
            self.factor[state * width + state] = self.initial_seasonal_variance.sqrt();
        }
        self.factor[p * width + p] = sigma;

        let mut log_likelihood = 0.0;
        for &observation in observations {
            // Predict [x[t], eps[t - 1]] from the filtered [x[t - 1], eps[t - 1]].
            self.transition();
            self.add_variance(0, level_sd);
            self.add_variance(newest, seasonal_sd);

            if observation.is_nan() {
                // Nothing to condition on: eps[t] keeps its prior and the old
                // innovation, last in the order, is dropped.
                self.mean[p] = 0.0;
                self.factor[p * width..p * width + p].fill(0.0);
                self.factor[p * width + p] = sigma;
                continue;
            }

            // Order [x[t], eps[t], eps[t - 1]]: eps[t - 1] moves to the
            // scratch row and eps[t] takes its place, independent of the rest.
            for column in 0..p {
                self.factor[(p + 1) * width + column] = self.factor[p * width + column];
                self.factor[p * width + column] = 0.0;
            }
            self.factor[(p + 1) * width + p + 1] = self.factor[p * width + p];
            self.factor[(p + 1) * width + p] = 0.0;
            self.factor[p * width + p] = sigma;
            self.mean[p + 1] = self.mean[p];
            self.mean[p] = 0.0;

            // y[t] = level + newest seasonal + eps[t] + coefficient eps[t - 1].
            // Row `state` of the factor ends at its diagonal.
            let weights = [(0, 1.0), (newest, 1.0), (p, 1.0), (p + 1, coefficient)];
            self.row.fill(0.0);
            for &(state, weight) in &weights {
                for column in 0..=state {
                    self.row[column] += weight * self.factor[state * width + column];
                }
            }
            let predicted = weights
                .iter()
                .map(|&(state, weight)| weight * self.mean[state])
                .sum::<f64>();
            let innovation = (observation - self.origin) - predicted;

            // Rotate the observation's row into one column, right to left,
            // so the factor stays lower triangular. Afterwards `scale` is the
            // square root of the prediction-error variance, `column` the
            // covariance of each state with the observation divided by it,
            // and `factor` the square root of the conditional covariance.
            let mut scale = 0.0_f64;
            self.column.fill(0.0);
            for pivot in (0..width).rev() {
                let entry = self.row[pivot];
                if entry == 0.0 {
                    continue;
                }
                let radius = radius(scale, entry);
                let (cosine, sine) = (scale / radius, entry / radius);
                for state in pivot..width {
                    let carried = self.column[state];
                    let own = self.factor[state * width + pivot];
                    self.column[state] = cosine * carried + sine * own;
                    self.factor[state * width + pivot] = cosine * own - sine * carried;
                }
                scale = radius;
            }
            if !(scale.is_finite() && scale > 0.0) || !innovation.is_finite() {
                return Err(FilterFailure(
                    "seasonal MA(1) prediction error is not finite".into(),
                ));
            }
            let standardized = innovation / scale;
            // z^2 / 2 is formed as (z / sqrt(2))^2, so it overflows only when
            // the term itself does, not already when z^2 would.
            let halved = standardized * std::f64::consts::FRAC_1_SQRT_2;
            log_likelihood -= 0.5 * LOG_2_PI + scale.ln() + halved * halved;
            for state in 0..=p {
                self.mean[state] += self.column[state] * standardized;
            }
            // Drop eps[t - 1], last in the order, so its row and column go.
            self.mean[p + 1] = 0.0;
            self.factor[(p + 1) * width..].fill(0.0);
        }
        Ok(log_likelihood)
    }

    /// Apply the seasonal transition to the mean and to every column of the
    /// square root, then rotate the square root back to lower triangular.
    /// The level and the innovation carry over; in the internal order the
    /// seasonal states `1..period - 1` shift up by one and the newest is
    /// minus the sum of the previous `period - 1`.
    fn transition(&mut self) {
        let p = self.period;
        let width = p + 2;
        let newest = p - 1;
        // Newest first, as the forecast adds them.
        let new_mean = next_seasonal_mean(self.mean[1..p].iter().rev());
        self.mean.copy_within(2..p, 1);
        self.mean[newest] = new_mean;
        // Seasonal rows have entries in columns below `period` only; the new
        // row is built in `row`, free until the next observation.
        self.row.fill(0.0);
        for state in (1..p).rev() {
            for (sum, value) in self.row[..p]
                .iter_mut()
                .zip(&self.factor[state * width..state * width + p])
            {
                *sum -= value;
            }
        }
        for state in 1..newest {
            self.factor
                .copy_within((state + 1) * width..(state + 1) * width + p, state * width);
        }
        self.factor[newest * width..newest * width + p].copy_from_slice(&self.row[..p]);
        // Row `j` now reaches column `j + 1`; zero that entry with a rotation
        // of columns `j` and `j + 1`, top to bottom. The rotation leaves a
        // rounding residue there, which is set to exactly zero.
        for pivot in 1..newest {
            let (a, b) = (
                self.factor[pivot * width + pivot],
                self.factor[pivot * width + pivot + 1],
            );
            if b == 0.0 {
                continue;
            }
            let radius = radius(a, b);
            let (cosine, sine) = (a / radius, b / radius);
            for state in pivot..=p {
                let left = self.factor[state * width + pivot];
                let right = self.factor[state * width + pivot + 1];
                self.factor[state * width + pivot] = cosine * left + sine * right;
                self.factor[state * width + pivot + 1] = cosine * right - sine * left;
            }
            self.factor[pivot * width + pivot + 1] = 0.0;
        }
    }

    /// Add `sd^2` to the variance of internal state `index`: a rank-one
    /// update of the square root by plane rotations.
    fn add_variance(&mut self, index: usize, sd: f64) {
        let p = self.period;
        let width = p + 2;
        self.column.fill(0.0);
        self.column[index] = sd;
        for pivot in index..=p {
            let entry = self.column[pivot];
            if entry == 0.0 {
                continue;
            }
            let diagonal = self.factor[pivot * width + pivot];
            let radius = radius(diagonal, entry);
            let (cosine, sine) = (diagonal / radius, entry / radius);
            for state in pivot..=p {
                let own = self.factor[state * width + pivot];
                let carried = self.column[state];
                self.factor[state * width + pivot] = cosine * own + sine * carried;
                self.column[state] = cosine * carried - sine * own;
            }
        }
    }

    /// The last filtered mean and covariance of `[x[T - 1], eps[T - 1]]` in
    /// the model's order.
    #[cfg(test)]
    fn moments(&self) -> (Vec<f64>, Vec<f64>) {
        let d = self.period + 1;
        let width = self.period + 2;
        let mut mean: Vec<f64> = (0..d)
            .map(|state| self.mean[self.internal(state)])
            .collect();
        mean[0] += self.origin;
        let mut covariance = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                let (a, b) = (self.internal(i), self.internal(j));
                covariance[i * d + j] = (0..=a.min(b))
                    .map(|k| self.factor[a * width + k] * self.factor[b * width + k])
                    .sum();
            }
        }
        (mean, covariance)
    }
}

/// `sqrt(a^2 + b^2)`, the length a plane rotation keeps. The plain formula
/// when the sum of squares is a normal number, where it is within a few units
/// in the last place and much faster than `hypot`; `hypot` when a square would
/// overflow or fall below the normal range, which tiny variances reach.
pub(crate) fn radius(a: f64, b: f64) -> f64 {
    let squares = a * a + b * b;
    if squares.is_normal() {
        squares.sqrt()
    } else {
        a.hypot(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state_space::LinearGaussianStateSpace;

    const EFFECTS: [f64; 4] = [1.0, -0.5, -0.25, -0.25];

    fn filter() -> SeasonalMa1Filter {
        SeasonalMa1Filter::new(4, 5.0, &EFFECTS, 4.0, 2.0)
    }

    fn series() -> Vec<f64> {
        vec![
            6.1,
            4.4,
            4.9,
            4.6,
            f64::NAN,
            4.3,
            5.0,
            4.7,
            6.3,
            f64::NAN,
            f64::NAN,
            4.8,
        ]
    }

    /// The observed values' log density under the model, and the mean and
    /// covariance of `[x[T - 1], eps[T - 1]]` given them.
    struct Dense {
        log_likelihood: f64,
        mean: Vec<f64>,
        covariance: Vec<f64>,
    }

    /// [`Dense`] from the model's definition: every state and error is
    /// written as a combination of the independent initial states, state
    /// innovations and noise innovations, the joint covariance is formed from
    /// those combinations, and the normal density and conditioning go through
    /// a Cholesky factor of the observations' covariance. No transition
    /// operator, filter or Kalman gain is involved.
    fn dense(
        period: usize,
        initial_level: f64,
        effects: &[f64],
        initial_variances: (f64, f64),
        parameters: Ma1Parameters,
        y: &[f64],
    ) -> Dense {
        let steps = y.len();
        // Terms: level[-1], the period - 1 initial effects, then per step a
        // level innovation and a seasonal innovation, then eps[-1..steps).
        let terms = period + 2 * steps + steps + 1;
        let mut variances = vec![initial_variances.0];
        variances.extend((1..period).map(|_| initial_variances.1));
        variances.extend((0..steps).map(|_| parameters.level_variance));
        variances.extend((0..steps).map(|_| parameters.seasonal_variance));
        variances.extend((0..=steps).map(|_| parameters.innovation_variance));
        let unit = |index: usize| {
            let mut row = vec![0.0; terms];
            row[index] = 1.0;
            row
        };
        let add = |a: &[f64], factor: f64, b: &[f64]| -> Vec<f64> {
            a.iter().zip(b).map(|(x, z)| x + factor * z).collect()
        };
        let covariance_of =
            |a: &[f64], b: &[f64]| -> f64 { (0..terms).map(|k| a[k] * b[k] * variances[k]).sum() };
        let mut level = unit(0);
        // Newest first; the effect `lag` steps before the first observation
        // is effect `period - lag` of the cycle.
        let mut seasonal = (1..period).map(unit).collect::<Vec<_>>();
        let mut seasonal_means = (1..period)
            .map(|lag| effects[period - lag])
            .collect::<Vec<_>>();
        // eps[t - 1].
        let eps = |t: usize| unit(period + 2 * steps + t);
        let mut rows = Vec::new();
        let mut residuals = Vec::new();
        for (t, &value) in y.iter().enumerate() {
            level = add(&level, 1.0, &unit(period + t));
            let mut effect = unit(period + steps + t);
            let mut effect_mean = 0.0;
            for (previous, previous_mean) in seasonal.iter().zip(&seasonal_means) {
                effect = add(&effect, -1.0, previous);
                effect_mean -= previous_mean;
            }
            seasonal.insert(0, effect);
            seasonal.pop();
            seasonal_means.insert(0, effect_mean);
            seasonal_means.pop();
            if value.is_nan() {
                continue;
            }
            let error = add(&eps(t + 1), parameters.coefficient, &eps(t));
            rows.push(add(&add(&level, 1.0, &seasonal[0]), 1.0, &error));
            residuals.push(value - initial_level - seasonal_means[0]);
        }
        let n = rows.len();
        let mut covariance = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                covariance[i * n + j] = covariance_of(&rows[i], &rows[j]);
            }
        }
        let lower = crate::forecast_common::cholesky(&covariance, n).unwrap();
        let whitened = crate::forecast_common::solve_lower(&lower, n, &residuals);
        let log_likelihood = -0.5 * n as f64 * LOG_2_PI
            - (0..n).map(|i| lower[i * n + i].ln()).sum::<f64>()
            - 0.5 * whitened.iter().map(|z| z * z).sum::<f64>();

        let mut latents = vec![level];
        latents.extend(seasonal);
        latents.push(eps(steps));
        let mut prior_means = vec![initial_level];
        prior_means.extend(seasonal_means);
        prior_means.push(0.0);
        let cross = latents
            .iter()
            .map(|latent| {
                let row = rows
                    .iter()
                    .map(|observed| covariance_of(latent, observed))
                    .collect::<Vec<_>>();
                crate::forecast_common::solve_lower(&lower, n, &row)
            })
            .collect::<Vec<_>>();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, z)| x * z).sum::<f64>();
        let k = latents.len();
        Dense {
            log_likelihood,
            mean: (0..k)
                .map(|i| prior_means[i] + dot(&cross[i], &whitened))
                .collect(),
            covariance: (0..k * k)
                .map(|ij| {
                    let (i, j) = (ij / k, ij % k);
                    covariance_of(&latents[i], &latents[j]) - dot(&cross[i], &cross[j])
                })
                .collect(),
        }
    }

    fn dense_log_likelihood(
        period: usize,
        initial_level: f64,
        effects: &[f64],
        initial_variances: (f64, f64),
        parameters: Ma1Parameters,
        y: &[f64],
    ) -> f64 {
        dense(
            period,
            initial_level,
            effects,
            initial_variances,
            parameters,
            y,
        )
        .log_likelihood
    }

    /// The filter's last filtered moments, which the sampler's terminal draws
    /// come from, are the dense conditional moments of the terminal state and
    /// innovation.
    #[test]
    fn the_terminal_moments_match_dense_conditioning() {
        let y = series();
        for coefficient in [-0.7, 0.0, 0.85] {
            let parameters = Ma1Parameters {
                level_variance: 0.05,
                seasonal_variance: 0.01,
                innovation_variance: 0.2,
                coefficient,
            };
            // Ending on an observed value, and on a missing one.
            for length in [y.len(), 10] {
                let exact = dense(4, 5.0, &EFFECTS, (4.0, 2.0), parameters, &y[..length]);
                let mut filter = filter();
                filter.run(&y[..length], parameters).unwrap();
                let (mean, covariance) = filter.moments();
                for (filtered, exact) in mean.iter().zip(&exact.mean) {
                    assert!((filtered - exact).abs() < 1e-10, "{filtered} {exact}");
                }
                for (filtered, exact) in covariance.iter().zip(&exact.covariance) {
                    assert!((filtered - exact).abs() < 1e-10, "{filtered} {exact}");
                }
            }
        }
    }

    #[test]
    fn the_likelihood_matches_a_dense_multivariate_normal_density() {
        let y = series();
        for coefficient in [-0.95, -0.6, 0.0, 0.4, 0.8, 0.99] {
            for (level_variance, seasonal_variance, innovation_variance) in
                [(0.04, 0.02, 0.09), (0.5, 0.001, 0.3), (1e-4, 0.3, 2.0)]
            {
                let parameters = Ma1Parameters {
                    level_variance,
                    seasonal_variance,
                    innovation_variance,
                    coefficient,
                };
                for length in [1, 2, 5, y.len()] {
                    let exact = dense_log_likelihood(
                        4,
                        5.0,
                        &EFFECTS,
                        (4.0, 2.0),
                        parameters,
                        &y[..length],
                    );
                    let filtered = filter().log_likelihood(&y[..length], parameters);
                    assert!(
                        (filtered - exact).abs() < 1e-10 * exact.abs().max(1.0),
                        "{parameters:?} at length {length}: filter {filtered}, dense {exact}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_likelihood_matches_the_dense_density_at_other_periods() {
        let y = [2.0, -1.0, 0.5, 3.1, f64::NAN, 1.2, -0.7, 2.2, 0.1];
        for period in [2, 3, 7] {
            let effects = (0..period)
                .map(|i| i as f64 - (period - 1) as f64 / 2.0)
                .collect::<Vec<_>>();
            let parameters = Ma1Parameters {
                level_variance: 0.3,
                seasonal_variance: 0.1,
                innovation_variance: 0.5,
                coefficient: 0.7,
            };
            let exact = dense_log_likelihood(period, 0.5, &effects, (3.0, 1.5), parameters, &y);
            let filtered = SeasonalMa1Filter::new(period, 0.5, &effects, 3.0, 1.5)
                .log_likelihood(&y, parameters);
            assert!((filtered - exact).abs() < 1e-10 * exact.abs(), "{period}");
        }
    }

    /// Variances many orders of magnitude below the initial ones: the review's
    /// two cases, period 4 with variances of order 1e-13 under initial
    /// variances of 100 and 10, and period 12 with variances of 0.05 under
    /// initial variances of 1e7. The covariance-form filter this replaced
    /// lost positive semidefiniteness on both and could not draw the terminal
    /// state. At a zero coefficient the likelihood and the terminal moments
    /// must match the general square-root filter's, an independent
    /// implementation, and every coefficient must give a finite draw.
    #[test]
    fn small_variances_under_large_initial_ones_keep_a_valid_terminal_distribution() {
        use rand::SeedableRng;
        let cases = [
            (4, vec![0.0; 4], (100.0, 10.0), [3e-13, 2e-13, 4e-13]),
            (
                12,
                (0..12).map(|i| 0.01 * i as f64).collect::<Vec<_>>(),
                (1e7, 1e7),
                [0.05, 0.05, 0.05],
            ),
        ];
        for (period, y, (initial_level, initial_seasonal), [level, seasonal, innovation]) in cases {
            let effects = vec![0.0; period];
            let general = LinearGaussianStateSpace::seasonal_local_level(
                period,
                level,
                seasonal,
                innovation,
                0.0,
                effects.clone(),
                initial_level,
                initial_seasonal,
            )
            .unwrap()
            .filter(&y)
            .unwrap();
            let parameters = Ma1Parameters {
                level_variance: level,
                seasonal_variance: seasonal,
                innovation_variance: innovation,
                coefficient: 0.0,
            };
            let mut filter =
                SeasonalMa1Filter::new(period, 0.0, &effects, initial_level, initial_seasonal);
            let log_likelihood = filter.run(&y, parameters).unwrap();
            assert!(
                (log_likelihood - general.log_likelihood).abs()
                    < 1e-12 * general.log_likelihood.abs(),
                "period {period}: {log_likelihood} against {}",
                general.log_likelihood
            );
            let (_, covariance) = filter.moments();
            let expected = general.filtered_covariances.last().unwrap();
            let d = period + 1;
            for i in 0..period {
                for j in 0..period {
                    let scale = (expected[i * period + i] * expected[j * period + j]).sqrt();
                    let (got, want) = (covariance[i * d + j], expected[i * period + j]);
                    assert!(
                        (got - want).abs() < 1e-12 * scale,
                        "period {period}, ({i}, {j}): {got:e} against {want:e}"
                    );
                }
            }
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
            for coefficient in [0.0, 0.5, -0.8] {
                let (state, noise) = filter
                    .sample_terminal(
                        &y,
                        Ma1Parameters {
                            coefficient,
                            ..parameters
                        },
                        &mut rng,
                    )
                    .unwrap();
                assert!(state.iter().all(|value| value.is_finite()) && noise.is_finite());
            }
        }
    }

    /// A tiny innovation variance under huge state variances, the review's
    /// case: the observation holding the last innovation has variance of
    /// order 1e30, so the innovation's conditional variance is its prior
    /// variance to within a relative 1e-300 or so. The covariance-form filter
    /// formed it through the ratio 1e-300 / 1e30, which underflowed to zero,
    /// so every terminal innovation it drew was exactly zero.
    #[test]
    fn a_tiny_innovation_variance_keeps_its_terminal_variance() {
        use rand::SeedableRng;
        let y = [0.0, 0.1, -0.1];
        let parameters = Ma1Parameters {
            level_variance: 1e30,
            seasonal_variance: 1e30,
            innovation_variance: 1e-300,
            coefficient: 0.5,
        };
        let mut filter = SeasonalMa1Filter::new(4, 0.0, &[0.0; 4], 100.0, 10.0);
        filter.run(&y, parameters).unwrap();
        let (_, covariance) = filter.moments();
        let variance = covariance[5 * 5 - 1];
        assert!((variance / 1e-300 - 1.0).abs() < 1e-12, "{variance:e}");
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        for _ in 0..100 {
            let (_, noise) = filter.sample_terminal(&y, parameters, &mut rng).unwrap();
            assert!(noise != 0.0 && noise.abs() < 1e-148, "{noise:e}");
        }
    }

    /// The review's case: period 7, initial variances of 1e20, variances of
    /// 1e-13 and two observed phases. The transition's rotation left a
    /// residue of 4.8e-7 above the diagonal, larger than the innovation's
    /// standard deviation, which the observation row read and the terminal
    /// draw ignored. After every step the factor must be lower triangular
    /// exactly.
    #[test]
    fn the_factor_has_nothing_above_its_diagonal() {
        let period = 7;
        let mut y = Vec::new();
        for _ in 0..3 {
            y.extend([0.0, 0.0]);
            y.extend([f64::NAN; 5]);
        }
        let parameters = Ma1Parameters {
            level_variance: 1e-13,
            seasonal_variance: 1e-13,
            innovation_variance: 1e-13,
            coefficient: 0.5,
        };
        let mut filter = SeasonalMa1Filter::new(period, 0.0, &[0.0; 7], 1e20, 1e20);
        let width = period + 2;
        for length in 1..=y.len() {
            filter.run(&y[..length], parameters).unwrap();
            for row in 0..width {
                for column in row + 1..width {
                    let entry = filter.factor[row * width + column];
                    assert!(entry == 0.0, "step {length}, ({row}, {column}): {entry:e}");
                }
            }
        }
    }

    /// The filter and the forecast form the next seasonal mean in the same
    /// order. Newest first, the history `[1, -1e16, 1e16]` sums to 0; oldest
    /// first, the order the filter used before, it sums to 1.
    #[test]
    fn the_filter_and_the_forecast_predict_the_same_seasonal_mean() {
        let newest_first = [1.0, -1e16, 1e16];
        // Internal index j takes effect j, oldest first.
        let effects = [0.0, 1e16, -1e16, 1.0];
        let mut filter = SeasonalMa1Filter::new(4, 0.0, &effects, 1.0, 1.0);
        let parameters = Ma1Parameters {
            level_variance: 1.0,
            seasonal_variance: 1.0,
            innovation_variance: 1.0,
            coefficient: 0.0,
        };
        filter.run(&[f64::NAN], parameters).unwrap();
        let (mean, _) = filter.moments();
        let forecast = next_seasonal_mean(newest_first.iter());
        assert_eq!(
            mean[1].to_bits(),
            forecast.to_bits(),
            "{} {forecast}",
            mean[1]
        );
    }

    /// The review's case: period 2, initial effects `[0.25, -0.25]` and
    /// observations equal to the initial level. At an initial level of 2^52
    /// the uncentered filter's prediction rounded the 0.25 away. Measured
    /// from the initial level, the filter gives the same likelihood at any
    /// origin whose observations are exact.
    #[test]
    fn the_likelihood_does_not_depend_on_the_level_origin() {
        let parameters = Ma1Parameters {
            level_variance: 1e-4,
            seasonal_variance: 1e-4,
            innovation_variance: 1e-4,
            coefficient: 0.3,
        };
        let at = |origin: f64| {
            SeasonalMa1Filter::new(2, origin, &[0.25, -0.25], 1e-4, 1e-4)
                .log_likelihood(&[origin; 12], parameters)
        };
        let (zero, far) = (at(0.0), at(2f64.powi(52)));
        assert!(zero.is_finite());
        assert_eq!(zero.to_bits(), far.to_bits(), "{zero} {far}");
        let mut filter = SeasonalMa1Filter::new(2, 2f64.powi(52), &[0.25, -0.25], 1e-4, 1e-4);
        filter.run(&[2f64.powi(52); 12], parameters).unwrap();
        let (mean, _) = filter.moments();
        assert!((mean[0] - 2f64.powi(52)).abs() <= 1.0, "{}", mean[0]);
    }

    /// The review's case: the first prediction-error variance is one and its
    /// residual 1.5e154, whose square overflows although the log likelihood,
    /// about -1.125e308, is a double.
    #[test]
    fn a_representable_log_likelihood_is_finite() {
        let parameters = Ma1Parameters {
            level_variance: 0.2,
            seasonal_variance: 0.2,
            innovation_variance: 0.2,
            coefficient: 0.0,
        };
        let value = SeasonalMa1Filter::new(2, 0.0, &[0.0, 0.0], 0.2, 0.2)
            .log_likelihood(&[1.5e154, 0.0, 1.2e154], parameters);
        assert!(value.is_finite(), "{value}");
        assert!((value / -1.125e308 - 1.0).abs() < 0.01, "{value:e}");
    }

    /// With a zero coefficient the noise is independent, so the likelihood is
    /// the general square-root filter's on the seasonal local level, an
    /// independent implementation, here on a longer series with a diffuse
    /// initial level.
    #[test]
    fn a_zero_coefficient_gives_the_independent_noise_likelihood() {
        let mut y = Vec::new();
        let mut value: f64 = 3.0;
        for t in 0..200 {
            value += 0.1 * ((t * 7919) % 13) as f64 / 13.0 - 0.05;
            y.push(if t % 37 == 5 {
                f64::NAN
            } else {
                value + EFFECTS[t % 4] + 0.2 * ((t * 104_729) % 17) as f64 / 17.0
            });
        }
        // Diffuse initial states, up to variances of 1e15, keep the general
        // filter's likelihood to a relative 1e-12.
        for (initial_level_variance, initial_seasonal_variance) in [
            (4.0, 2.0),
            (1e6, 2.0),
            (1e10, 2.0),
            (1e10, 1e10),
            (1e15, 1e15),
        ] {
            let general = LinearGaussianStateSpace::seasonal_local_level(
                4,
                0.03,
                0.002,
                0.05,
                5.0,
                EFFECTS.to_vec(),
                initial_level_variance,
                initial_seasonal_variance,
            )
            .unwrap()
            .filter(&y)
            .unwrap()
            .log_likelihood;
            let parameters = Ma1Parameters {
                level_variance: 0.03,
                seasonal_variance: 0.002,
                innovation_variance: 0.05,
                coefficient: 0.0,
            };
            let ma1 = SeasonalMa1Filter::new(
                4,
                5.0,
                &EFFECTS,
                initial_level_variance,
                initial_seasonal_variance,
            )
            .log_likelihood(&y, parameters);
            assert!(
                (ma1 - general).abs() < 1e-12 * general.abs(),
                "initial level variance {initial_level_variance}: {ma1} against {general}"
            );
        }
    }

    /// Rescaling the series by `c` and every variance by `c^2` rescales the
    /// terminal moments to match and shifts the log likelihood by
    /// `-n log c`, down to variances of order 1e-200, where multiplying two
    /// variances before dividing would underflow to zero.
    #[test]
    fn the_filter_does_not_depend_on_units_down_to_tiny_variances() {
        let y = series();
        let scale: f64 = 1e-100;
        let squared = scale * scale;
        let parameters = Ma1Parameters {
            level_variance: 0.05,
            seasonal_variance: 0.01,
            innovation_variance: 0.2,
            coefficient: 0.5,
        };
        let tiny = Ma1Parameters {
            level_variance: 0.05 * squared,
            seasonal_variance: 0.01 * squared,
            innovation_variance: 0.2 * squared,
            coefficient: 0.5,
        };
        let mut unit = filter();
        let unit_log_likelihood = unit.run(&y, parameters).unwrap();
        let effects = EFFECTS.map(|effect| effect * scale);
        let mut small =
            SeasonalMa1Filter::new(4, 5.0 * scale, &effects, 4.0 * squared, 2.0 * squared);
        let scaled = y.iter().map(|value| value * scale).collect::<Vec<_>>();
        let small_log_likelihood = small.run(&scaled, tiny).unwrap();
        let observed = y.iter().filter(|value| !value.is_nan()).count() as f64;
        let expected = unit_log_likelihood - observed * scale.ln();
        assert!(
            (small_log_likelihood - expected).abs() < 1e-12 * expected.abs(),
            "{small_log_likelihood} against {expected}"
        );
        let (small_mean, small_covariance) = small.moments();
        let (unit_mean, unit_covariance) = unit.moments();
        for (small, unit) in small_mean.iter().zip(&unit_mean) {
            assert!((small / scale - unit).abs() < 1e-10, "{small} {unit}");
        }
        for (small, unit) in small_covariance.iter().zip(&unit_covariance) {
            assert!(*unit == 0.0 || *small != 0.0, "{unit} underflowed");
            assert!((small / squared - unit).abs() < 1e-10, "{small} {unit}");
        }
    }

    #[test]
    fn parameters_out_of_range_have_zero_likelihood() {
        let y = series();
        let good = Ma1Parameters {
            level_variance: 0.1,
            seasonal_variance: 0.1,
            innovation_variance: 0.1,
            coefficient: 0.3,
        };
        assert!(filter().log_likelihood(&y, good).is_finite());
        for bad in [
            Ma1Parameters {
                coefficient: 1.0,
                ..good
            },
            Ma1Parameters {
                coefficient: f64::NAN,
                ..good
            },
            Ma1Parameters {
                innovation_variance: 0.0,
                ..good
            },
            Ma1Parameters {
                level_variance: f64::INFINITY,
                ..good
            },
        ] {
            assert_eq!(filter().log_likelihood(&y, bad), f64::NEG_INFINITY);
        }
    }
}
