//! The likelihood of a linear Gaussian state-space model with its states
//! integrated out, and the Gibbs sweep over variances built on it.
//!
//! Drawing a variance given a sampled state path mixes slowly: the path nearly
//! determines the variance and the variance nearly determines the next path.
//! The forecasting samplers instead update each variance by one slice step on
//! its conditional given the other variances and the data, with every state
//! integrated out by a Kalman filter. A sweep evaluates that likelihood a few
//! dozen times, so [`MarginalFilter`] allocates only when it is built.
//!
//! The filter carries a triangular square root of the state covariance and
//! updates it by plane rotations, so every covariance it implies is positive
//! semidefinite and a small variance next to a large one keeps its precision.
//! States are held in reverse order. Every transition the crate builds (trends,
//! dummy and trigonometric seasonals, autoregressions, static and random-walk
//! coefficients) then has at most one nonzero diagonal above the main one, so
//! restoring the triangle after a transition costs `O(d^2)` rather than
//! `O(d^3)`. Any other transition is handled too, at a higher cost.

use crate::forecast_common::{
    cholesky, dot, slice_sample_positive, slice_step, BayesianForecastError, InverseGammaPrior,
};
use crate::seasonal_ma1::radius;
use crate::state_space::{process_root, LinearGaussianStateSpace, StateSpaceError};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};

const HALF_LOG_2_PI: f64 = 0.918_938_533_204_672_8;

/// Largest log ratio of two variances that [`slice_split`] works with; the
/// exponential overflows at 709.
const MAX_LOG_RATIO: f64 = 700.0;

/// An inverse-gamma prior on a variance, truncated above at `upper`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VariancePrior {
    pub prior: InverseGammaPrior,
    /// `f64::INFINITY` for no truncation.
    pub upper: f64,
}

impl From<InverseGammaPrior> for VariancePrior {
    fn from(prior: InverseGammaPrior) -> Self {
        Self {
            prior,
            upper: f64::INFINITY,
        }
    }
}

impl VariancePrior {
    /// Log density up to a constant, `-inf` above the truncation point.
    ///
    /// The slice step holds the log of a variance, so the truncation point
    /// itself comes back as `exp(ln(upper))`, which can round to just above
    /// it. That is the bound here; [`slice_sweep`] undoes the rounding.
    fn log_density(&self, variance: f64) -> f64 {
        if variance > self.upper.max(self.upper.ln().exp()) {
            f64::NEG_INFINITY
        } else {
            self.prior.log_density(variance)
        }
    }
}

/// A square-root Kalman filter for one model and one set of inferred
/// innovation variances, with its working storage.
#[derive(Debug, Clone)]
pub(crate) struct MarginalFilter {
    dimension: usize,
    /// The coordinates whose innovation variance is passed to each run.
    inferred: Vec<usize>,
    /// Nonzero transition entries `(row, column, value)`, by column.
    transition: Vec<(usize, usize, f64)>,
    /// Index in `transition` of the first entry at or after each column.
    column_start: Vec<usize>,
    /// Largest `column - row` over the transition's entries.
    upper_bandwidth: usize,
    identity_transition: bool,
    /// Columns of a square root of the innovation covariance that is not
    /// inferred, each with the index of its first nonzero entry.
    fixed_noise: Vec<(usize, Vec<f64>)>,
    /// One observation row, or one per time when `varying_rows`.
    rows: Vec<f64>,
    varying_rows: bool,
    initial_mean: Vec<f64>,
    initial_factor: Vec<f64>,
    mean: Vec<f64>,
    /// Column-major lower-triangular square root of the state covariance.
    factor: Vec<f64>,
    column: Vec<f64>,
    loading: Vec<f64>,
}

impl MarginalFilter {
    /// A filter for `model` whose innovation variances at `inferred` are
    /// supplied to each run, in that order. Those coordinates' innovations
    /// must be uncorrelated with every other one's; the rest of the innovation
    /// covariance is taken from `model`.
    pub(crate) fn new(
        model: &LinearGaussianStateSpace,
        inferred: &[usize],
    ) -> Result<Self, StateSpaceError> {
        let failure = |what: &str| {
            StateSpaceError::NumericalFailure(format!("{what} has no usable square root"))
        };
        let d = model.dimension();
        let last = d - 1;
        let reverse = |row: &[f64]| row.iter().rev().copied().collect::<Vec<f64>>();

        let mut transition = Vec::new();
        let mut column_start = Vec::with_capacity(d);
        for column in 0..d {
            column_start.push(transition.len());
            for row in 0..d {
                let value = model.transition()[(last - row) * d + last - column];
                if value != 0.0 {
                    transition.push((row, column, value));
                }
            }
        }
        let upper_bandwidth = transition
            .iter()
            .map(|&(row, column, _)| column.saturating_sub(row))
            .max()
            .unwrap_or(0);
        let identity_transition = transition.len() == d
            && transition
                .iter()
                .all(|&(row, column, value)| row == column && value == 1.0);

        let mut fixed = model.process_covariance().to_vec();
        for &index in inferred {
            for other in 0..d {
                fixed[index * d + other] = 0.0;
                fixed[other * d + index] = 0.0;
            }
        }
        let root = process_root(&fixed, d).map_err(|_| failure("innovation covariance"))?;
        let fixed_noise = (0..d)
            .filter_map(|column| {
                let values: Vec<f64> = (0..d).map(|row| root[(last - row) * d + column]).collect();
                let first = values.iter().position(|value| *value != 0.0)?;
                Some((first, values))
            })
            .collect();

        // Factored in the model's own order, as the state sampler does, so that
        // both accept the same covariances and read the same triangle.
        let lower = cholesky(model.initial_covariance(), d)
            .map_err(|_| failure("initial state covariance"))?;
        let mut initial_factor = vec![0.0; d * d];
        for row in 0..d {
            for column in 0..=row {
                initial_factor[column * d + last - row] = lower[row * d + column];
            }
        }
        restore_triangle(&mut initial_factor, d, last);
        let (rows, varying_rows) = match model.observation_rows() {
            Some(rows) => (rows.iter().flat_map(|row| reverse(row)).collect(), true),
            None => (reverse(model.observation()), false),
        };
        Ok(Self {
            dimension: d,
            inferred: inferred.iter().map(|&index| last - index).collect(),
            transition,
            column_start,
            upper_bandwidth,
            identity_transition,
            fixed_noise,
            rows,
            varying_rows,
            initial_mean: reverse(model.initial_mean()),
            initial_factor,
            mean: vec![0.0; d],
            factor: vec![0.0; d * d],
            column: vec![0.0; d],
            loading: vec![0.0; d],
        })
    }

    /// Log density of `observations` given the inferred innovation variances
    /// and the observation variance, with every state integrated out. `NaN`
    /// observations add nothing. When `precisions` is given, the observation
    /// at time `t` has variance `noise / precisions[t]`. `-inf` where the
    /// filter breaks down, which a slice sampler treats as zero density.
    ///
    /// The filter is left holding the last filtered distribution.
    pub(crate) fn log_likelihood(
        &mut self,
        observations: &[f64],
        variances: &[f64],
        noise: f64,
        precisions: Option<&[f64]>,
    ) -> f64 {
        debug_assert_eq!(variances.len(), self.inferred.len());
        debug_assert!(!self.varying_rows || self.rows.len() == observations.len() * self.dimension);
        let d = self.dimension;
        self.mean.copy_from_slice(&self.initial_mean);
        self.factor.copy_from_slice(&self.initial_factor);
        let noise_sd = noise.sqrt();
        let mut log_likelihood = 0.0;
        for (time, &observation) in observations.iter().enumerate() {
            self.predict(variances);
            if observation.is_nan() {
                continue;
            }
            let start = if self.varying_rows { time * d } else { 0 };
            let sd = match precisions {
                Some(precisions) => (noise / precisions[time]).sqrt(),
                None => noise_sd,
            };
            let (standardized, scale) = self.condition(observation, start, sd);
            // z^2 / 2 as (z / sqrt(2))^2 overflows only when the term does.
            let halved = standardized * std::f64::consts::FRAC_1_SQRT_2;
            log_likelihood -= HALF_LOG_2_PI + scale.ln() + halved * halved;
        }
        if log_likelihood.is_finite() && self.mean.iter().all(|value| value.is_finite()) {
            log_likelihood
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Draw the terminal state, in the model's own order, from its
    /// distribution given every observation: the filtered distribution the
    /// last [`log_likelihood`](Self::log_likelihood) call ended on.
    pub(crate) fn sample_terminal<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
    ) -> Result<Vec<f64>, StateSpaceError> {
        let d = self.dimension;
        let mut draw = self.mean.clone();
        for column in 0..d {
            let z: f64 = StandardNormal.sample(rng);
            let root = &self.factor[column * d + column..(column + 1) * d];
            for (value, root) in draw[column..].iter_mut().zip(root) {
                *value += root * z;
            }
        }
        if draw.iter().any(|value| !value.is_finite()) {
            return Err(StateSpaceError::NumericalFailure(
                "terminal state draw is not finite".into(),
            ));
        }
        draw.reverse();
        Ok(draw)
    }

    /// Move the filtered distribution one transition ahead.
    fn predict(&mut self, variances: &[f64]) {
        let d = self.dimension;
        if !self.identity_transition {
            self.column.fill(0.0);
            for &(row, column, value) in &self.transition {
                self.column[row] += value * self.mean[column];
            }
            self.mean.copy_from_slice(&self.column);
            for column in 0..d {
                self.column.fill(0.0);
                let values = &mut self.factor[column * d..(column + 1) * d];
                for &(row, inner, value) in &self.transition[self.column_start[column]..] {
                    self.column[row] += value * values[inner];
                }
                values.copy_from_slice(&self.column);
            }
            restore_triangle(&mut self.factor, d, self.upper_bandwidth);
        }
        for index in 0..self.fixed_noise.len() {
            let (first, values) = &self.fixed_noise[index];
            self.column.copy_from_slice(values);
            let first = *first;
            self.add_noise(first);
        }
        for (index, &variance) in variances.iter().enumerate() {
            let state = self.inferred[index];
            self.column.fill(0.0);
            self.column[state] = variance.sqrt();
            self.add_noise(state);
        }
    }

    /// Add the covariance `column column'`, whose first nonzero entry is at
    /// `first`, by folding `column` into the square root.
    fn add_noise(&mut self, first: usize) {
        let d = self.dimension;
        for pivot in first..d {
            let entry = self.column[pivot];
            if entry == 0.0 {
                continue;
            }
            let diagonal = self.factor[pivot * d + pivot];
            let length = radius(diagonal, entry);
            rotate(
                &mut self.factor[pivot * d + pivot..(pivot + 1) * d],
                &mut self.column[pivot..],
                diagonal / length,
                entry / length,
            );
        }
    }

    /// Condition on one observation with the row starting at `start` and noise
    /// standard deviation `sd`; return its standardized prediction error and
    /// its predictive standard deviation. `column` is left holding the
    /// covariance of each state with the observation over the latter.
    fn condition(&mut self, observation: f64, start: usize, sd: f64) -> (f64, f64) {
        let d = self.dimension;
        let row = &self.rows[start..start + d];
        for (column, loading) in self.loading.iter_mut().enumerate() {
            let root = &self.factor[column * d + column..(column + 1) * d];
            let (mut sum, mut size) = (0.0, 0.0);
            for (a, b) in row[column..].iter().zip(root) {
                let term = a * b;
                sum += term;
                size += term.abs();
            }
            // A direction the row does not measure loads on it by a rounding
            // error, which small enough noise would turn into a measurement.
            let rounding = 4.0 * d as f64 * f64::EPSILON * size;
            *loading = if sum.abs() > rounding { sum } else { 0.0 };
        }
        let innovation = observation - dot(row, &self.mean);
        // Rotate the observation's loadings into one column, right to left so
        // that the factor stays lower triangular. Afterwards `scale` is the
        // predictive standard deviation, `column` the covariance of each state
        // with the observation over `scale`, and `factor` the square root of
        // the conditional covariance.
        let mut scale = sd;
        self.column.fill(0.0);
        for pivot in (0..d).rev() {
            let entry = self.loading[pivot];
            if entry == 0.0 {
                continue;
            }
            let length = radius(scale, entry);
            rotate(
                &mut self.column[pivot..],
                &mut self.factor[pivot * d + pivot..(pivot + 1) * d],
                scale / length,
                entry / length,
            );
            scale = length;
        }
        let standardized = innovation / scale;
        for (mean, column) in self.mean.iter_mut().zip(&self.column) {
            *mean += column * standardized;
        }
        (standardized, scale)
    }
}

/// A filter that carries the initial state `x[-1]` along with the current one,
/// for what the observations say about its mean.
pub(crate) struct InitialStateFilter {
    /// Over `u` and then `x[t]`, each in reverse order, where `u` has unit
    /// variances and `x[-1]` is its prior mean plus `root u`.
    joint: MarginalFilter,
    /// The lower triangular root of the covariance of `x[-1]`, by column.
    root: Vec<f64>,
}

impl InitialStateFilter {
    /// The arguments are those of [`MarginalFilter::new`].
    pub(crate) fn new(
        model: &LinearGaussianStateSpace,
        inferred: &[usize],
    ) -> Result<Self, StateSpaceError> {
        let one = MarginalFilter::new(model, inferred)?;
        let d = one.dimension;
        let after_zeros = |values: &[f64]| [&vec![0.0; d], values].concat();
        let moved = one
            .transition
            .iter()
            .map(|&(row, column, value)| (row + d, column + d, value));
        let starts = one.column_start.iter().map(|start| start + d);
        // `u` and `x[-1]` have one source of noise, so they share columns.
        let mut initial_factor = vec![0.0; 4 * d * d];
        let columns = one.initial_factor.chunks(d);
        for (k, (root, both)) in columns.zip(initial_factor.chunks_mut(2 * d)).enumerate() {
            both[k] = 1.0;
            both[d..].copy_from_slice(root);
        }
        let noise = one.fixed_noise.iter();
        let joint = MarginalFilter {
            dimension: 2 * d,
            inferred: one.inferred.iter().map(|state| state + d).collect(),
            transition: (0..d).map(|i| (i, i, 1.0)).chain(moved).collect(),
            column_start: (0..d).chain(starts).collect(),
            upper_bandwidth: one.upper_bandwidth,
            identity_transition: one.identity_transition,
            fixed_noise: noise
                .map(|(first, root)| (first + d, after_zeros(root)))
                .collect(),
            rows: one.rows.chunks(d).flat_map(after_zeros).collect(),
            varying_rows: one.varying_rows,
            initial_mean: after_zeros(&one.initial_mean),
            initial_factor,
            mean: vec![0.0; 2 * d],
            factor: vec![0.0; 4 * d * d],
            column: vec![0.0; 2 * d],
            loading: vec![0.0; 2 * d],
        };
        let root = one.initial_factor;
        Ok(Self { joint, root })
    }

    /// For the mean of each coordinate of `x[-1]`, in the model's own order,
    /// the derivative of the log likelihood and the square root of minus the
    /// second derivative. Their ratio is a standard normal over series the
    /// model generates. The first over the square of the second is how far the
    /// mean that fits best, with the others as they are, is from the model's.
    /// The arguments are those of [`MarginalFilter::log_likelihood`], with
    /// `precision(t)` for `precisions[t]`.
    ///
    /// The standardized prediction errors `z[t]` are independent standard
    /// normals, and a unit more of the mean takes `g[t]` off each, where
    /// `root' g[t] = Cov(u, z[t])`. The derivatives are the sums of
    /// `g[t] z[t]` and `-g[t]^2`.
    pub(crate) fn mean_scores(
        &mut self,
        observations: &[f64],
        variances: &[f64],
        noise: f64,
        precision: impl Fn(usize) -> f64,
    ) -> Vec<(f64, f64)> {
        let (root, filter) = (&self.root, &mut self.joint);
        let d = filter.dimension / 2;
        filter.mean.copy_from_slice(&filter.initial_mean);
        filter.factor.copy_from_slice(&filter.initial_factor);
        let mut scores = vec![(0.0, 0.0_f64); d];
        for (time, &observation) in observations.iter().enumerate() {
            filter.predict(variances);
            if observation.is_nan() {
                continue;
            }
            let start = if filter.varying_rows { time * 2 * d } else { 0 };
            let sd = (noise / precision(time)).sqrt();
            let (standardized, _) = filter.condition(observation, start, sd);
            let effect = &mut filter.column[..d];
            for j in (0..d).rev() {
                let column = &root[j * d..(j + 1) * d];
                let (mut left, mut size) = (effect[j], effect[j].abs());
                for (a, b) in column[j + 1..].iter().zip(&effect[j + 1..]) {
                    left -= a * b;
                    size += (a * b).abs();
                }
                // As in `condition`, a rounding error is not a small effect.
                let rounding = 4.0 * d as f64 * f64::EPSILON * size;
                effect[j] = if left.abs() > rounding {
                    left / column[j]
                } else {
                    0.0
                };
            }
            for ((score, information), effect) in scores.iter_mut().zip(effect) {
                *score += *effect * standardized;
                *information = information.hypot(*effect);
            }
        }
        scores.reverse();
        scores
    }
}

/// Rotate pairs of columns of a column-major square root until every entry above
/// the diagonal, none of them more than `bandwidth` columns from it, is zero.
fn restore_triangle(factor: &mut [f64], d: usize, bandwidth: usize) {
    for pivot in 0..d {
        for other in pivot + 1..d.min(pivot + bandwidth + 1) {
            let entry = factor[other * d + pivot];
            if entry == 0.0 {
                continue;
            }
            let diagonal = factor[pivot * d + pivot];
            let length = radius(diagonal, entry);
            let (left, right) = factor.split_at_mut(other * d);
            rotate(
                &mut left[pivot * d + pivot..(pivot + 1) * d],
                &mut right[pivot..d],
                diagonal / length,
                entry / length,
            );
            // Zero up to rounding; every reader relies on exactly zero.
            right[pivot] = 0.0;
        }
    }
}

/// Rotate the pair of columns `(x, y)`: `x` gains `sine y` and `y` loses
/// `sine x`, both scaled by `cosine`.
fn rotate(x: &mut [f64], y: &mut [f64], cosine: f64, sine: f64) {
    for (x, y) in x.iter_mut().zip(y) {
        let (a, b) = (*x, *y);
        *x = cosine * a + sine * b;
        *y = cosine * b - sine * a;
    }
}

/// Update each variance in turn by one slice step on its conditional given the
/// others, `prior(q) * exp(log_likelihood(variances))`.
///
/// `variances` holds the innovation variances and then the observation
/// variance; an entry whose prior is `None` is fixed and left alone.
/// `log_likelihood` must integrate the states out: conditioning on them is
/// what makes a variance update slow to mix.
pub(crate) fn slice_sweep<R, F>(
    variances: &mut [f64],
    priors: &[Option<VariancePrior>],
    mut log_likelihood: F,
    rng: &mut R,
) -> Result<(), BayesianForecastError>
where
    R: Rng + ?Sized,
    F: FnMut(&[f64]) -> f64,
{
    debug_assert_eq!(variances.len(), priors.len());
    for (index, prior) in priors.iter().enumerate() {
        let Some(prior) = prior else { continue };
        let current = variances[index];
        variances[index] = slice_sample_positive(
            current,
            |candidate| {
                let log_prior = prior.log_density(candidate);
                if log_prior == f64::NEG_INFINITY {
                    return log_prior;
                }
                variances[index] = candidate;
                log_prior + log_likelihood(variances)
            },
            rng,
        )?
        .min(prior.upper);
    }
    Ok(())
}

/// Update how the sum of two variances splits between them, by one slice step
/// on the log of their ratio with the sum held fixed.
///
/// The data can determine two variances' sum well and their split hardly at
/// all, as they do for the two coordinates of a rotating harmonic, whose
/// innovations reach the observations a quarter turn apart. The split's
/// posterior then has a mode at each end, and [`slice_sweep`], which holds one
/// variance while it moves the other, crosses between them slowly.
pub(crate) fn slice_split<R, F>(
    variances: &mut [f64],
    (first, second): (usize, usize),
    priors: (InverseGammaPrior, InverseGammaPrior),
    mut log_likelihood: F,
    rng: &mut R,
) -> Result<(), BayesianForecastError>
where
    R: Rng + ?Sized,
    F: FnMut(&[f64]) -> f64,
{
    let sum = variances[first] + variances[second];
    let start = variances[first].ln() - variances[second].ln();
    // Past this a share underflows, and the step has zero density: it can
    // neither start there nor arrive there, so leaving such a pair to the
    // sweep keeps the posterior.
    if !sum.is_finite() || start.abs() > MAX_LOG_RATIO {
        return Ok(());
    }
    // The share of the first variance is 1 / (1 + exp(-ratio)), which has
    // derivative share * (1 - share) in the ratio.
    let shares = |ratio: f64| (1.0 / (1.0 + (-ratio).exp()), 1.0 / (1.0 + ratio.exp()));
    let ratio = slice_step(
        start,
        |ratio| {
            let (share, rest) = shares(ratio);
            if ratio.abs() > MAX_LOG_RATIO {
                return f64::NEG_INFINITY;
            }
            variances[first] = sum * share;
            variances[second] = sum * rest;
            priors.0.log_density(variances[first])
                + priors.1.log_density(variances[second])
                + share.ln()
                + rest.ln()
                + log_likelihood(variances)
        },
        rng,
    )?;
    let (share, rest) = shares(ratio);
    variances[first] = sum * share;
    variances[second] = sum * rest;
    Ok(())
}

/// A stream for the states of one sweep, forked from the chain's own. Taking
/// one value whether or not the sweep is retained keeps the variances the same
/// whatever is drawn from the fork, so thinning a fit or storing its states
/// does not change them.
pub(crate) fn state_stream<R: Rng + ?Sized>(rng: &mut R) -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(rng.gen())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forecast_common::{sample_inverse_gamma, solve_lower, standard_normal};

    /// Log density of the observed values, and the mean and covariance of the
    /// terminal state given them, by dense Gaussian conditioning on the joint
    /// covariance of every state. No filter, square root or rotation is
    /// involved beyond one Cholesky factor of the observations' covariance.
    struct Dense {
        log_likelihood: f64,
        mean: Vec<f64>,
        covariance: Vec<f64>,
    }

    struct Model {
        d: usize,
        transition: Vec<f64>,
        process: Vec<f64>,
        rows: Vec<Vec<f64>>,
        noise: Vec<f64>,
        initial_mean: Vec<f64>,
        initial_covariance: Vec<f64>,
    }

    fn product(a: &[f64], b: &[f64], d: usize, transpose_b: bool) -> Vec<f64> {
        let mut out = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                out[i * d + j] = (0..d)
                    .map(|k| {
                        a[i * d + k]
                            * if transpose_b {
                                b[j * d + k]
                            } else {
                                b[k * d + j]
                            }
                    })
                    .sum();
            }
        }
        out
    }

    fn apply(a: &[f64], x: &[f64], d: usize) -> Vec<f64> {
        (0..d).map(|i| dot(&a[i * d..(i + 1) * d], x)).collect()
    }

    fn dense(model: &Model, y: &[f64]) -> Dense {
        let d = model.d;
        let (mut mean, mut covariance) =
            (model.initial_mean.clone(), model.initial_covariance.clone());
        // Marginal moments at each time, then Cov(x[t], x[s]) = T^(t-s) P[s].
        let mut moments = Vec::new();
        for _ in y {
            mean = apply(&model.transition, &mean, d);
            covariance = product(
                &product(&model.transition, &covariance, d, false),
                &model.transition,
                d,
                true,
            );
            for (value, q) in covariance.iter_mut().zip(&model.process) {
                *value += q;
            }
            moments.push((mean.clone(), covariance.clone()));
        }
        let cross = |t: usize, s: usize| {
            let mut value = moments[s].1.clone();
            for _ in s..t {
                value = product(&model.transition, &value, d, false);
            }
            value
        };
        let observed: Vec<usize> = (0..y.len()).filter(|&t| !y[t].is_nan()).collect();
        let n = observed.len();
        let mut joint = vec![0.0; n * n];
        for (i, &t) in observed.iter().enumerate() {
            for (j, &s) in observed.iter().enumerate().take(i + 1) {
                let value = dot(&model.rows[t], &apply(&cross(t, s), &model.rows[s], d))
                    + if i == j { model.noise[t] } else { 0.0 };
                joint[i * n + j] = value;
                joint[j * n + i] = value;
            }
        }
        let lower = cholesky(&joint, n).unwrap();
        let residual: Vec<f64> = observed
            .iter()
            .map(|&t| y[t] - dot(&model.rows[t], &moments[t].0))
            .collect();
        let whitened = solve_lower(&lower, n, &residual);
        let last = y.len() - 1;
        let loadings: Vec<Vec<f64>> = (0..d)
            .map(|state| {
                let row: Vec<f64> = observed
                    .iter()
                    .map(|&t| dot(&cross(last, t)[state * d..(state + 1) * d], &model.rows[t]))
                    .collect();
                solve_lower(&lower, n, &row)
            })
            .collect();
        Dense {
            log_likelihood: -(n as f64) * HALF_LOG_2_PI
                - (0..n).map(|i| lower[i * n + i].ln()).sum::<f64>()
                - 0.5 * dot(&whitened, &whitened),
            mean: (0..d)
                .map(|i| moments[last].0[i] + dot(&loadings[i], &whitened))
                .collect(),
            covariance: (0..d * d)
                .map(|ij| moments[last].1[ij] - dot(&loadings[ij / d], &loadings[ij % d]))
                .collect(),
        }
    }

    /// The terminal moments in the model's own order.
    fn terminal(filter: &MarginalFilter) -> (Vec<f64>, Vec<f64>) {
        let d = filter.dimension;
        let mean = filter.mean.iter().rev().copied().collect();
        let covariance = (0..d * d)
            .map(|ij| {
                let (i, j) = (d - 1 - ij / d, d - 1 - ij % d);
                (0..d)
                    .map(|k| filter.factor[k * d + i] * filter.factor[k * d + j])
                    .sum()
            })
            .collect();
        (mean, covariance)
    }

    fn check(name: &str, model: &Model, y: &[f64], inferred: &[usize], base_noise: f64) {
        let d = model.d;
        // The inferred variances are wrong in the state-space model the filter
        // is built from, so it must use the ones it is passed.
        let mut process = model.process.clone();
        for &i in inferred {
            process[i * d + i] = 123.0;
        }
        let space = LinearGaussianStateSpace::new(
            d,
            model.transition.clone(),
            vec![0.0; d],
            process,
            1.0,
            model.initial_mean.clone(),
            model.initial_covariance.clone(),
        )
        .unwrap()
        .with_observation_rows(model.rows.clone())
        .unwrap();
        let mut filter = MarginalFilter::new(&space, inferred).unwrap();
        let variances: Vec<f64> = inferred.iter().map(|&i| model.process[i * d + i]).collect();
        let precisions: Vec<f64> = model.noise.iter().map(|v| base_noise / v).collect();
        let exact = dense(model, y);
        // Twice, since a run must not depend on what the last one left behind.
        for _ in 0..2 {
            let value = filter.log_likelihood(y, &variances, base_noise, Some(&precisions));
            assert!(
                (value - exact.log_likelihood).abs() < 1e-9 * exact.log_likelihood.abs().max(1.0),
                "{name}: {value} against {}",
                exact.log_likelihood
            );
            let (mean, covariance) = terminal(&filter);
            for (a, b) in mean
                .iter()
                .zip(&exact.mean)
                .chain(covariance.iter().zip(&exact.covariance))
            {
                assert!((a - b).abs() < 1e-8, "{name}: {a} against {b}");
            }
            for column in 1..d {
                for row in 0..column {
                    assert_eq!(
                        filter.factor[column * d + row],
                        0.0,
                        "{name}: not triangular"
                    );
                }
            }
        }
    }

    fn diagonal(values: &[f64]) -> Vec<f64> {
        let d = values.len();
        let mut out = vec![0.0; d * d];
        for (i, value) in values.iter().enumerate() {
            out[i * d + i] = *value;
        }
        out
    }

    #[test]
    fn the_likelihood_and_terminal_moments_match_dense_conditioning() {
        let mut rng = ChaCha8Rng::seed_from_u64(20_261_228);
        let steps = 9;
        let mut y: Vec<f64> = (0..steps)
            .map(|_| 2.0 * standard_normal(&mut rng))
            .collect();
        y[3] = f64::NAN;
        let constant = |row: &[f64]| vec![row.to_vec(); steps];
        let (s, c) = (std::f64::consts::TAU / 7.0).sin_cos();
        let mut dense_transition: Vec<f64> =
            (0..16).map(|_| 0.4 * standard_normal(&mut rng)).collect();
        dense_transition[3] = 0.9;
        let varying: Vec<Vec<f64>> = (0..steps)
            .map(|_| (0..4).map(|_| standard_normal(&mut rng)).collect())
            .collect();
        // (name, transition, process covariance, rows, inferred)
        let cases = [
            (
                "damped trend",
                vec![1.0, 0.9, 0.0, 0.9],
                diagonal(&[0.3, 0.02]),
                constant(&[1.0, 0.0]),
                vec![0, 1],
            ),
            (
                "dummy seasonal, period 4",
                vec![
                    1.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                    0.0,
                ],
                diagonal(&[0.1, 0.05, 0.0, 0.0]),
                constant(&[1.0, 1.0, 0.0, 0.0]),
                vec![1, 0],
            ),
            (
                "harmonic with a fixed variance",
                vec![c, s, -s, c],
                diagonal(&[0.2, 0.01]),
                constant(&[1.0, 0.0]),
                vec![1],
            ),
            (
                "autoregression",
                vec![0.5, -0.2, 0.1, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                diagonal(&[0.4, 0.0, 0.0]),
                constant(&[1.0, 0.0, 0.0]),
                vec![0],
            ),
            (
                "static and random-walk coefficients",
                diagonal(&[1.0; 4]),
                diagonal(&[0.0, 0.2, 0.0, 0.03]),
                varying.clone(),
                vec![1, 3],
            ),
            (
                "dense transition with correlated fixed noise",
                dense_transition,
                vec![
                    0.5, 0.2, 0.0, 0.1, 0.2, 0.4, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.1, 0.0, 0.0, 0.2,
                ],
                varying,
                vec![2],
            ),
        ];
        for (name, transition, process, rows, inferred) in cases {
            let d = rows[0].len();
            let model = Model {
                d,
                transition,
                process,
                rows,
                noise: (0..steps).map(|t| 0.3 + 0.1 * t as f64).collect(),
                initial_mean: (0..d).map(|i| 0.5 - i as f64).collect(),
                initial_covariance: (0..d * d)
                    .map(|ij| if ij / d == ij % d { 2.0 } else { 0.3 })
                    .collect(),
            };
            check(name, &model, &y, &inferred, 0.7);
        }
    }

    /// A diffuse start many orders of magnitude above the variances, where a
    /// covariance-form filter loses the small part.
    #[test]
    fn small_variances_under_a_diffuse_start_match_the_general_square_root_filter() {
        let y: Vec<f64> = (0..60)
            .map(|t| 1e3 + (t as f64 * 0.7).sin() * 1e-3)
            .collect();
        let space =
            LinearGaussianStateSpace::local_linear_trend(1e-9, 1e-11, 1e-8, 0.0, 0.0, 1e8, 1e6)
                .unwrap();
        let general = space.filter(&y).unwrap();
        let mut filter = MarginalFilter::new(&space, &[0, 1]).unwrap();
        let value = filter.log_likelihood(&y, &[1e-9, 1e-11], 1e-8, None);
        assert!(
            (value - general.log_likelihood).abs() < 1e-6 * general.log_likelihood.abs(),
            "{value} against {}",
            general.log_likelihood
        );
        assert!(filter
            .sample_terminal(&mut ChaCha8Rng::seed_from_u64(1))
            .is_ok());
    }

    /// Seeing the same row twice adds nothing about the direction it does not
    /// measure, however small the noise: the row's loading on that direction
    /// is a rounding error, and must not pass for a measurement.
    #[test]
    fn repeated_rows_with_tiny_noise_leave_the_unmeasured_direction_alone() {
        for noise in [1e-6, 1e-20, 1e-30, 1e-40] {
            let space = LinearGaussianStateSpace::new(
                2,
                vec![1.0, 0.0, 0.0, 1.0],
                vec![5.0, 6.0],
                vec![0.0; 4],
                noise,
                vec![0.0; 2],
                vec![1.0, 0.0, 0.0, 1.0],
            )
            .unwrap();
            let mut filter = MarginalFilter::new(&space, &[]).unwrap();
            for steps in [1, 2, 50] {
                filter.log_likelihood(&vec![0.0; steps], &[], noise, None);
                let mut rng = ChaCha8Rng::seed_from_u64(3);
                let draws = 4000;
                let square: f64 = (0..draws)
                    .map(|_| filter.sample_terminal(&mut rng).unwrap()[1].powi(2))
                    .sum();
                // The exact variance is 25/61 up to the noise.
                let variance = square / draws as f64;
                assert!(
                    (variance - 25.0 / 61.0).abs() < 0.04,
                    "noise {noise:e}, {steps} steps: {variance}"
                );
            }
        }
    }

    /// Both this filter and the state sampler read the initial covariance
    /// through the same factorization, so any model one accepts the other does,
    /// even when it is singular to rounding.
    #[test]
    fn a_nearly_singular_initial_covariance_is_accepted_as_the_state_sampler_accepts_it() {
        let c = 1.732_050_807_568_877_2;
        let space = LinearGaussianStateSpace::new(
            2,
            vec![1.0, 1.0, 0.0, 1.0],
            vec![1.0, 0.0],
            vec![0.1, 0.0, 0.0, 0.1],
            1.0,
            vec![0.0; 2],
            vec![1.0, c, c, 3.0],
        )
        .unwrap();
        let y = [0.5, 1.5, -0.3];
        space
            .sample_states_ffbs(&y, &mut ChaCha8Rng::seed_from_u64(1))
            .unwrap();
        let general = space.filter(&y).unwrap().log_likelihood;
        let mut filter = MarginalFilter::new(&space, &[0, 1]).unwrap();
        let value = filter.log_likelihood(&y, &[0.1, 0.1], 1.0, None);
        assert!((value - general).abs() < 1e-12, "{value} against {general}");
    }

    /// One split of variances drawn from their priors must return draws from
    /// the same priors, whose shapes and scales differ, and must move them: a
    /// step that did nothing would pass the first check alone.
    #[test]
    fn a_split_keeps_the_sum_moves_and_leaves_the_priors_invariant() {
        let mut rng = ChaCha8Rng::seed_from_u64(12);
        let priors =
            [(4.0, 3.0), (6.0, 1.0)].map(|(shape, scale)| InverseGammaPrior { shape, scale });
        let draws = 200_000;
        let mut sums = [0.0; 5];
        for _ in 0..draws {
            let first = sample_inverse_gamma(priors[0].shape, priors[0].scale, &mut rng).unwrap();
            let second = sample_inverse_gamma(priors[1].shape, priors[1].scale, &mut rng).unwrap();
            let mut variances = [first, 5.0, second];
            let split = |variances: &mut [f64], rng: &mut ChaCha8Rng| {
                slice_split(variances, (0, 2), (priors[0], priors[1]), |_| 0.0, rng).unwrap()
            };
            split(&mut variances, &mut rng);
            let sum = first + second;
            assert!((variances[0] + variances[2] - sum).abs() < 1e-12 * sum);
            assert_eq!(variances[1], 5.0);
            sums[0] += variances[0];
            sums[1] += variances[2];
            sums[2] += variances[0].ln();
            sums[3] += variances[0] * variances[2];
            sums[4] += (variances[0] / first).ln().abs();
        }
        let means = sums.map(|sum| sum / draws as f64);
        // E[V] = scale / (shape - 1), E[ln V] = ln(scale) - digamma(shape),
        // and digamma(4) = 11/6 - gamma. The product's mean is the means'.
        let digamma4 = 11.0 / 6.0 - 0.577_215_664_901_532_9;
        for (actual, (expected, tolerance)) in means.iter().zip([
            (1.0, 0.01),
            (0.2, 0.001),
            (3.0_f64.ln() - digamma4, 0.006),
            (0.2, 0.003),
        ]) {
            assert!(
                (actual - expected).abs() < tolerance,
                "{actual} against {expected}"
            );
        }
        assert!(means[4] > 0.05, "the split barely moves: {}", means[4]);
    }

    /// A ratio past the range of a double leaves no split to compute; the
    /// sweep moves such a pair instead.
    #[test]
    fn a_split_leaves_an_unrepresentable_ratio_alone() {
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let prior = InverseGammaPrior {
            shape: 3.0,
            scale: 1.0,
        };
        for start in [[1e200, 1e-200], [1e308, 1e308]] {
            let mut variances = start;
            slice_split(&mut variances, (0, 1), (prior, prior), |_| 0.0, &mut rng).unwrap();
            assert_eq!(variances, start);
        }
    }

    /// The slice step works on the log scale, and `exp(ln(cap))` can round to
    /// just above the cap.
    #[test]
    fn a_sweep_can_start_exactly_at_a_truncation_point() {
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        for upper in [1e-300_f64, 1e-9, 0.1, 0.3, 0.5, 1.0, 4.0, 7.3e11, 1e300] {
            let prior = InverseGammaPrior {
                shape: 2.0,
                scale: upper,
            };
            for _ in 0..200 {
                let mut variances = [upper];
                slice_sweep(
                    &mut variances,
                    &[Some(VariancePrior { prior, upper })],
                    |_| 0.0,
                    &mut rng,
                )
                .unwrap();
                assert!(variances[0] <= upper, "{} above {upper}", variances[0]);
            }
        }
    }

    #[test]
    fn a_sweep_leaves_fixed_variances_alone_and_respects_truncation() {
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let prior = InverseGammaPrior {
            shape: 3.0,
            scale: 1.0,
        };
        let priors = [
            Some(VariancePrior { prior, upper: 0.4 }),
            None,
            Some(prior.into()),
        ];
        let mut variances = [0.3, 7.0, 0.5];
        let (mut truncated, mut at_cap, mut total) = (0.0, 0, 0.0);
        for _ in 0..20_000 {
            slice_sweep(&mut variances, &priors, |_| 0.0, &mut rng).unwrap();
            assert_eq!(variances[1], 7.0);
            assert!(variances[0] <= 0.4);
            truncated += variances[0];
            at_cap += usize::from(variances[0] == 0.4);
            total += variances[2];
        }
        // P(V < u) = Q(3, 1/u) and E[V; V < u] = Q(2, 1/u) / 2, with
        // Q(3, x) = e^-x (1 + x + x^2/2) and Q(2, x) = e^-x (1 + x). At x = 2.5
        // the mean is (3.5 / 2) / 6.625. Clipping instead would give 0.326.
        let mean = truncated / 20_000.0;
        assert!((mean - 1.75 / 6.625).abs() < 0.003, "{mean}");
        assert!(at_cap < 5, "{at_cap} draws sit exactly on the cap");
        // With a flat likelihood the draws follow the prior, whose mean is 1/2.
        assert!(
            (total / 20_000.0 - 0.5).abs() < 0.03,
            "{}",
            total / 20_000.0
        );
    }
}
