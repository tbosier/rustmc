//! Pieces shared by the conjugate Gaussian forecasting samplers.
//!
//! The local-level, local-linear-trend, seasonal, regression, structural,
//! hurdle and hierarchical fits are all seeded Gibbs samplers that run one
//! independent chain per Rayon task, and they and the AR model all forecast by
//! pairing every retained draw with one simulated path. This module holds what
//! they have in common: the size guard in front of every large allocation, the
//! inverse-gamma conditional, a slice-sampling step for a positive parameter
//! or one in (-1, 1) with no conjugate conditional, the chain driver with its warmup/thinning
//! schedule and overdispersed starting points, the per-chain forecast loop,
//! the empirical path summaries, and the error, prior and forecast types they
//! share. [`crate::bayesian_forecast`] re-exports those types under their
//! original paths.

use crate::seeding::{chain_seed, key_draws, posterior_seed};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Exp1, Gamma, StandardNormal};
use rayon::prelude::*;
use std::error::Error;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BayesianForecastError {
    InvalidConfiguration(String),
    InvalidObservations(String),
    NumericalFailure(String),
}

impl fmt::Display for BayesianForecastError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration(message) => write!(f, "invalid configuration: {message}"),
            Self::InvalidObservations(message) => write!(f, "invalid observations: {message}"),
            Self::NumericalFailure(message) => write!(f, "numerical failure: {message}"),
        }
    }
}

impl Error for BayesianForecastError {}

/// A [`BayesianForecastError::InvalidConfiguration`] with this message.
pub(crate) fn invalid_config(message: impl Into<String>) -> BayesianForecastError {
    BayesianForecastError::InvalidConfiguration(message.into())
}

/// A [`BayesianForecastError::NumericalFailure`] with this message.
pub(crate) fn numerical(message: impl Into<String>) -> BayesianForecastError {
    BayesianForecastError::NumericalFailure(message.into())
}

/// Reject a variance that is not finite and strictly positive, naming it.
pub(crate) fn validate_positive_variance(
    name: &str,
    variance: f64,
) -> Result<(), BayesianForecastError> {
    if !variance.is_finite() || variance <= 0.0 {
        return Err(numerical(format!(
            "{name} variance must be finite and strictly positive"
        )));
    }
    Ok(())
}

/// Whether `value` lies strictly between -1 and 1; `NaN` does not.
pub(crate) fn in_open_unit_interval(value: f64) -> bool {
    value > -1.0 && value < 1.0
}

/// One standard normal draw.
pub(crate) fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    StandardNormal.sample(rng)
}

/// The inner product of two equal-length slices, summed in index order.
pub(crate) fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

/// Inverse-gamma prior parameterized by shape and scale.
///
/// Its density is proportional to `x^(-shape - 1) * exp(-scale / x)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InverseGammaPrior {
    pub shape: f64,
    pub scale: f64,
}

impl InverseGammaPrior {
    pub fn new(shape: f64, scale: f64) -> Result<Self, BayesianForecastError> {
        let prior = Self { shape, scale };
        prior.validate("inverse-gamma")?;
        Ok(prior)
    }

    pub(crate) fn validate(&self, name: &str) -> Result<(), BayesianForecastError> {
        if !self.shape.is_finite() || self.shape <= 0.0 {
            return Err(BayesianForecastError::InvalidConfiguration(format!(
                "{name} shape must be finite and strictly positive"
            )));
        }
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(BayesianForecastError::InvalidConfiguration(format!(
                "{name} scale must be finite and strictly positive"
            )));
        }
        Ok(())
    }

    pub(crate) fn mode(self) -> f64 {
        self.scale / (self.shape + 1.0)
    }

    /// Log density at `variance`, without its normalising constant.
    pub(crate) fn log_density(self, variance: f64) -> f64 {
        -(self.shape + 1.0) * variance.ln() - self.scale / variance
    }
}

/// A Beta(`alpha`, `beta`) prior stretched from (0, 1) onto (-1, 1): the
/// coefficient is `2 B - 1` with `B ~ Beta(alpha, beta)`.
///
/// Its density is proportional to `(1 + r)^(alpha - 1) (1 - r)^(beta - 1)`,
/// its mean is `(alpha - beta) / (alpha + beta)`, and with both parameters
/// above 1 it is zero at both ends of the interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShiftedBetaPrior {
    pub alpha: f64,
    pub beta: f64,
}

impl ShiftedBetaPrior {
    /// The default prior on an MA(1) noise coefficient, Beta(2, 2) on
    /// (-1, 1): density proportional to `1 - r^2`, mean 0, standard deviation
    /// `sqrt(0.2)`, about 0.45, and a central 90% interval of about
    /// (-0.73, 0.73). It is centered on independent noise and is zero at the
    /// non-invertible ends, where the likelihood of a short series is flat.
    pub const MA_COEFFICIENT_DEFAULT: Self = Self {
        alpha: 2.0,
        beta: 2.0,
    };

    pub fn new(alpha: f64, beta: f64) -> Result<Self, BayesianForecastError> {
        let prior = Self { alpha, beta };
        prior.validate("shifted beta")?;
        Ok(prior)
    }

    /// Both shapes must lie in `[1, MAX_SHAPE]`. The sampler cannot hold
    /// prior mass within about `2^-52` of -1 or 1, where a coefficient rounds
    /// onto the end. A shape below 1 puts unbounded density there, and a
    /// huge shape against a small one piles the mass there: Beta(1e20, 1)
    /// has almost all of it within 1e-19 of 1. With both shapes in range the
    /// mass that close to the ends is at most about 1.1e-10, the value at
    /// shapes 1 and 1e6 (scipy's `betainc` over a grid of shapes).
    pub(crate) fn validate(&self, name: &str) -> Result<(), BayesianForecastError> {
        for (parameter, value) in [("alpha", self.alpha), ("beta", self.beta)] {
            if !value.is_finite() || !(1.0..=Self::MAX_SHAPE).contains(&value) {
                return Err(BayesianForecastError::InvalidConfiguration(format!(
                    "{name} {parameter} must be finite, at least 1 and at most 1e6"
                )));
            }
        }
        Ok(())
    }

    /// The largest shape [`Self::validate`] accepts.
    pub const MAX_SHAPE: f64 = 1e6;

    pub(crate) fn mean(self) -> f64 {
        (self.alpha - self.beta) / (self.alpha + self.beta)
    }

    /// Log density at `value`, without its normalizing constant; `-inf`
    /// outside (-1, 1).
    pub(crate) fn log_density(self, value: f64) -> f64 {
        if !in_open_unit_interval(value) {
            return f64::NEG_INFINITY;
        }
        (self.alpha - 1.0) * value.ln_1p() + (self.beta - 1.0) * (-value).ln_1p()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ForecastQuantile {
    pub probability: f64,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PosteriorPredictiveForecast {
    /// Coherent latent-level paths indexed as `[chain][draw][forecast_step]`.
    pub state_paths: Vec<Vec<Vec<f64>>>,
    /// Coherent observation paths indexed as `[chain][draw][forecast_step]`.
    pub observation_paths: Vec<Vec<Vec<f64>>>,
}

impl PosteriorPredictiveForecast {
    pub fn horizon(&self) -> usize {
        self.observation_paths
            .first()
            .and_then(|chain| chain.first())
            .map_or(0, Vec::len)
    }

    pub fn state_means(&self) -> Result<Vec<f64>, BayesianForecastError> {
        path_means(&self.state_paths)
    }

    pub fn observation_means(&self) -> Result<Vec<f64>, BayesianForecastError> {
        path_means(&self.observation_paths)
    }

    /// Compute empirical latent-state quantiles at every horizon.
    pub fn state_quantiles(
        &self,
        probabilities: &[f64],
    ) -> Result<Vec<ForecastQuantile>, BayesianForecastError> {
        path_quantiles(&self.state_paths, probabilities)
    }

    /// Compute empirical posterior-predictive observation quantiles.
    pub fn observation_quantiles(
        &self,
        probabilities: &[f64],
    ) -> Result<Vec<ForecastQuantile>, BayesianForecastError> {
        path_quantiles(&self.observation_paths, probabilities)
    }
}

/// Largest number of `f64` values one checked request may materialize: a
/// forecast's paths, a fit's retained draws, or one chain's FFBS working
/// state. At eight bytes each this is 200 MB before any Python copy. It is a
/// guard against requests that would abort the process, not a bound on peak
/// memory: chains run concurrently, so a fit can hold one working state per
/// running chain, and the hierarchical model allows its retained draws twice
/// this.
pub const MAX_MATERIALIZED_VALUES: usize = 25_000_000;

/// A request whose size overflows or exceeds its safety limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocationLimitError {
    /// What the values were for, e.g. `"local-level forecast"`.
    pub what: &'static str,
    /// The number of values requested, or `None` when the count overflows.
    pub requested: Option<usize>,
    pub limit: usize,
}

impl fmt::Display for AllocationLimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let limit = if self.limit.is_multiple_of(1_000_000) {
            format!("{} million", self.limit / 1_000_000)
        } else {
            self.limit.to_string()
        };
        match self.requested {
            Some(count) => write!(
                f,
                "{} would materialize {count} values, above the safety limit of {limit}; \
                 reduce whichever of its dimensions is large (chains, draws, series \
                 length, forecast horizon, or the model's state, component or group size)",
                self.what
            ),
            None => write!(
                f,
                "{} size overflows and exceeds the safety limit of {limit} values; \
                 reduce whichever of its dimensions is large (chains, draws, series \
                 length, forecast horizon, or the model's state, component or group size)",
                self.what
            ),
        }
    }
}

impl Error for AllocationLimitError {}

impl From<AllocationLimitError> for BayesianForecastError {
    fn from(error: AllocationLimitError) -> Self {
        Self::InvalidConfiguration(error.to_string())
    }
}

/// Multiply `factors` and refuse a product above `limit`.
///
/// Call this before reserving storage whose size a caller controls: a Rust
/// allocation that fails aborts the process rather than returning an error,
/// so an oversized `draws` or forecast horizon would otherwise take the
/// Python interpreter down with it.
pub fn checked_value_count(
    what: &'static str,
    factors: &[usize],
    limit: usize,
) -> Result<usize, AllocationLimitError> {
    let requested = factors
        .iter()
        .try_fold(1usize, |product, &factor| product.checked_mul(factor));
    match requested {
        Some(count) if count <= limit => Ok(count),
        _ => Err(AllocationLimitError {
            what,
            requested,
            limit,
        }),
    }
}

/// Refuse a schedule of more than [`MAX_MATERIALIZED_VALUES`] iterations over
/// all chains, counting warmup and thinned iterations.
///
/// `SamplerConfig::validate` puts the same limit on a graph fit, which keeps a
/// record of every iteration. These samplers keep nothing for a warmup or
/// thinned iteration, so no allocation limit covers them: without this check
/// `warmup=2**63` is accepted and never returns.
pub(crate) fn check_iterations(chains: usize, per_chain: usize) -> Result<(), String> {
    match chains.checked_mul(per_chain) {
        Some(total) if total <= MAX_MATERIALIZED_VALUES => Ok(()),
        _ => Err(format!(
            "{chains} chain(s) of {per_chain} iterations, counting warmup and thinning, exceed \
             the safety limit of {} million iterations in all; run fewer or shorter chains",
            MAX_MATERIALIZED_VALUES / 1_000_000
        )),
    }
}

/// Guard a forecast that stores `arrays` values per step for every retained
/// draw of possibly ragged `chains`.
pub(crate) fn check_forecast_size<D>(
    what: &'static str,
    chains: &[Vec<D>],
    horizon: usize,
    arrays: usize,
) -> Result<usize, AllocationLimitError> {
    let draws = chains
        .iter()
        .try_fold(0usize, |total, chain| total.checked_add(chain.len()));
    match draws {
        Some(draws) => {
            checked_value_count(what, &[draws, horizon, arrays], MAX_MATERIALIZED_VALUES)
        }
        None => Err(AllocationLimitError {
            what,
            requested: None,
            limit: MAX_MATERIALIZED_VALUES,
        }),
    }
}

/// Reject infinite observations, then require enough finite observations to
/// inform every inferred variance.
///
/// `NaN` marks a missing observation and keeps its time position; an infinity
/// is an error. Both are reported as
/// [`BayesianForecastError::InvalidObservations`], which the regression and
/// structural fits convert to `StateSpaceError::InvalidParameter` with the
/// same message.
///
/// With proper inverse-gamma priors the posterior exists whatever the data,
/// so this is not a condition for the maths to be defined. It is the point
/// below which the likelihood cannot separate the variances it is asked to
/// estimate, so the "fit" would largely hand the priors back; rejecting it
/// catches an all-missing or truncated series instead of returning a
/// posterior that looks informed and is not. At least one finite observation
/// is always required. Returns the finite count.
///
/// The local-level, trend, seasonal, regression and structural fits use this.
/// The hurdle model keeps its own rule - one observed amount, zero or not -
/// because with no positive amounts it deliberately returns severity prior
/// draws; the hierarchical model requires a finite observation per program,
/// and the AR model more observations than its order.
pub(crate) fn require_finite_observations(
    observations: &[f64],
    inferred_variances: usize,
    model: &str,
) -> Result<usize, BayesianForecastError> {
    if observations.iter().any(|value| value.is_infinite()) {
        return Err(BayesianForecastError::InvalidObservations(
            "observations may be finite or NaN, but not infinite".into(),
        ));
    }
    let finite = observations
        .iter()
        .filter(|value| value.is_finite())
        .count();
    let required = inferred_variances.max(1);
    if finite < required {
        let reason = if inferred_variances > 1 {
            format!(", one per inferred variance ({inferred_variances})")
        } else {
            String::new()
        };
        return Err(BayesianForecastError::InvalidObservations(format!(
            "a {model} fit needs at least {required} finite observation{}{reason}; got {finite}",
            if required == 1 { "" } else { "s" }
        )));
    }
    Ok(finite)
}

/// The inverse-gamma full conditional `InverseGamma(shape, scale)`, as the
/// gamma distribution of its reciprocal.
pub(crate) fn inverse_gamma_conditional(
    shape: f64,
    scale: f64,
) -> Result<Gamma<f64>, BayesianForecastError> {
    if !shape.is_finite() || shape <= 0.0 || !scale.is_finite() || scale <= 0.0 {
        return Err(BayesianForecastError::NumericalFailure(format!(
            "invalid inverse-gamma conditional (shape={shape}, scale={scale})"
        )));
    }
    // A subnormal scale has no representable reciprocal.
    let rate = 1.0 / scale;
    if !rate.is_finite() {
        return Err(BayesianForecastError::NumericalFailure(
            "inverse-gamma reciprocal scale is unrepresentable".into(),
        ));
    }
    Gamma::new(shape, rate).map_err(|error| {
        BayesianForecastError::NumericalFailure(format!(
            "could not construct gamma distribution: {error}"
        ))
    })
}

/// One draw of `InverseGamma(shape, scale)`, rejecting an overflow or
/// underflow rather than passing a zero or infinite variance on.
pub(crate) fn sample_inverse_gamma<R: Rng + ?Sized>(
    shape: f64,
    scale: f64,
    rng: &mut R,
) -> Result<f64, BayesianForecastError> {
    let variance = 1.0 / inverse_gamma_conditional(shape, scale)?.sample(rng);
    if !variance.is_finite() || variance <= 0.0 {
        return Err(BayesianForecastError::NumericalFailure(
            "sampled variance must be finite and strictly positive".into(),
        ));
    }
    Ok(variance)
}

/// Width of the slice sampler's first bracket on its unbounded coordinate:
/// `log q` for a positive parameter, `atanh r` for one in (-1, 1).
const SLICE_WIDTH: f64 = 1.0;

/// Most brackets the slice sampler may step out across, over both sides
/// together: 32 log-units, a factor of about 10^14 in the parameter.
const SLICE_MAX_STEPS: usize = 32;

/// Most shrinkage proposals before the slice sampler gives up. The bracket
/// shrinks towards the current point, which is always inside the slice, and
/// halves in width on average with each rejection, so 200 rejections take it
/// far below the spacing of floating-point numbers near any start.
const SLICE_MAX_SHRINKS: usize = 200;

/// Take one slice-sampling step (Neal 2003, stepping out and shrinkage) on
/// `log q` for a positive parameter `q` whose log density, up to a constant,
/// is `log_density(q)`.
///
/// The step leaves that density exactly invariant: it works on `log q` and
/// adds the Jacobian `log q` itself, and its bracket width is fixed rather
/// than tuned from earlier draws. `log_density` may return `-inf` or `NaN`
/// where the density is zero or cannot be computed, which puts that point
/// outside the slice; it must be finite at `current`.
pub(crate) fn slice_sample_positive<R, F>(
    current: f64,
    mut log_density: F,
    rng: &mut R,
) -> Result<f64, BayesianForecastError>
where
    R: Rng + ?Sized,
    F: FnMut(f64) -> f64,
{
    // A point whose parameter overflows or underflows lands outside every slice.
    let log_target = |log_value: f64| {
        let value = log_value.exp();
        if !value.is_finite() || value <= 0.0 {
            return f64::NEG_INFINITY;
        }
        log_density(value) + log_value
    };
    slice_step(current.ln(), log_target, rng).map(f64::exp)
}

/// Take one slice-sampling step, as [`slice_sample_positive`] does, for a
/// parameter `r` strictly between -1 and 1 whose log density, up to a
/// constant, is `log_density(r)`.
///
/// The step works on `atanh r` and adds its Jacobian `log(1 - r^2)`. A point
/// whose `tanh` rounds to -1 or 1 lies outside every slice.
pub(crate) fn slice_sample_unit_interval<R, F>(
    current: f64,
    mut log_density: F,
    rng: &mut R,
) -> Result<f64, BayesianForecastError>
where
    R: Rng + ?Sized,
    F: FnMut(f64) -> f64,
{
    if !in_open_unit_interval(current) {
        return Err(BayesianForecastError::NumericalFailure(
            "slice sampler started outside (-1, 1)".into(),
        ));
    }
    let log_target = |unbounded: f64| {
        let value = unbounded.tanh();
        if !in_open_unit_interval(value) {
            return f64::NEG_INFINITY;
        }
        log_density(value) + value.ln_1p() + (-value).ln_1p()
    };
    slice_step(current.atanh(), log_target, rng).map(f64::tanh)
}

/// One slice-sampling step from `start` on an unbounded coordinate whose log
/// density, up to a constant, is `log_target`. A `NaN` from `log_target`
/// counts as `-inf`. Returns the new coordinate.
pub(crate) fn slice_step<R, F>(
    start: f64,
    mut log_target: F,
    rng: &mut R,
) -> Result<f64, BayesianForecastError>
where
    R: Rng + ?Sized,
    F: FnMut(f64) -> f64,
{
    let numerical = |message: &str| BayesianForecastError::NumericalFailure(message.into());
    let mut log_target = |point: f64| {
        let density = log_target(point);
        if density.is_nan() {
            f64::NEG_INFINITY
        } else {
            density
        }
    };
    let height = log_target(start);
    if !height.is_finite() {
        return Err(numerical(
            "slice sampler started where its density is not finite",
        ));
    }
    let exponential: f64 = Exp1.sample(rng);
    // The slice is every point at or above `level`. When the log density is
    // large, `height - exponential` can round back to `height`; including the
    // boundary keeps the current point inside the slice even then, and costs
    // nothing otherwise, since the density takes any one value on a set of
    // measure zero.
    let level = height - exponential;

    let mut left = start - SLICE_WIDTH * rng.gen::<f64>();
    let mut right = left + SLICE_WIDTH;
    let mut left_steps = rng.gen_range(0..SLICE_MAX_STEPS);
    let mut right_steps = SLICE_MAX_STEPS - 1 - left_steps;
    while left_steps > 0 && log_target(left) >= level {
        left -= SLICE_WIDTH;
        left_steps -= 1;
    }
    while right_steps > 0 && log_target(right) >= level {
        right += SLICE_WIDTH;
        right_steps -= 1;
    }
    for _ in 0..SLICE_MAX_SHRINKS {
        let proposal = left + rng.gen::<f64>() * (right - left);
        if log_target(proposal) >= level {
            return Ok(proposal);
        }
        if proposal < start {
            left = proposal;
        } else {
            right = proposal;
        }
    }
    Err(numerical(
        "slice sampler did not find a point inside its slice",
    ))
}

/// Half-width, on the log scale for a positive parameter and in units of a
/// scale for a location, of the window chain starting points are drawn from.
/// `exp(2)` is about 7.4, so a positive start lies anywhere from about a
/// seventh to seven times its reference value.
const START_HALF_WIDTH: f64 = 2.0;

// Seed domains of the forecasting samplers, one per sampling stage, keyed
// through `crate::seeding::chain_seed`. They live together so that one test
// can check them, with the HMC/NUTS domains in `seeding`, for collisions: two
// stages sharing a domain would draw correlated streams from one caller seed.
// The values are fixed; changing one changes every seeded draw of its stage.

/// Separates a chain's starting-point stream from its sampling stream.
const START_SEED_DOMAIN: u64 = 0x5354_4152_545F_5054;
pub(crate) const LOCAL_LEVEL_FIT_SEED_DOMAIN: u64 = 0x4649_545F_4C4F_434C;
pub(crate) const LOCAL_LEVEL_FORECAST_SEED_DOMAIN: u64 = 0x4652_4353_545F_4C4C;
pub(crate) const TREND_FIT_SEED_DOMAIN: u64 = 0x4649_545F_5452_454E;
pub(crate) const TREND_FORECAST_SEED_DOMAIN: u64 = 0x4652_4353_545F_5452;
pub(crate) const SEASONAL_FIT_SEED_DOMAIN: u64 = 0x5345_4153_5F46_4954;
pub(crate) const SEASONAL_FORECAST_SEED_DOMAIN: u64 = 0x5345_4153_5F46_4353;
pub(crate) const AR_FIT_SEED_DOMAIN: u64 = 0x4649_545F_4152_5F50;
pub(crate) const AR_FORECAST_SEED_DOMAIN: u64 = 0x4652_4353_545F_4152;
/// `"\0REG_FIT"`.
pub(crate) const REGRESSION_FIT_SEED_DOMAIN: u64 = 0x0052_4547_5F46_4954;
/// `"REG_PRED"`.
pub(crate) const REGRESSION_FORECAST_SEED_DOMAIN: u64 = 0x5245_475F_5052_4544;
pub(crate) const STRUCTURAL_FIT_SEED_DOMAIN: u64 = 0x4649_545F_5354_5243;
pub(crate) const STRUCTURAL_FORECAST_SEED_DOMAIN: u64 = 0x4652_4353_545F_5354;
pub(crate) const STRUCTURAL_PRIOR_SEED_DOMAIN: u64 = 0x5052_494F_525F_5354;
/// `"HURDFIT"` followed by a version byte.
pub(crate) const HURDLE_FIT_SEED_DOMAIN: u64 = 0x4855_5244_4649_5401;
/// `"HURDPRE"` followed by a version byte.
pub(crate) const HURDLE_FORECAST_SEED_DOMAIN: u64 = 0x4855_5244_5052_4501;
pub(crate) const HIERARCHICAL_FIT_SEED_DOMAIN: u64 = 0x4649_545F_4849_4552;
pub(crate) const HIERARCHICAL_FORECAST_SEED_DOMAIN: u64 = 0x4652_4353_5F48_4945;
/// `"FIT_DGLM"`.
pub(crate) const DYNAMIC_GLM_FIT_SEED_DOMAIN: u64 = 0x4649_545F_4447_4C4D;
/// `"FCSTDGLM"`.
pub(crate) const DYNAMIC_GLM_FORECAST_SEED_DOMAIN: u64 = 0x4643_5354_4447_4C4D;
/// `"PRIRDGLM"`.
pub(crate) const DYNAMIC_GLM_PRIOR_SEED_DOMAIN: u64 = 0x5052_4952_4447_4C4D;
/// `"PPFCDGLM"`.
pub(crate) const DYNAMIC_GLM_PRIOR_FORECAST_SEED_DOMAIN: u64 = 0x5050_4643_4447_4C4D;
/// `"RUNOFF_F"`.
pub(crate) const RUNOFF_FIT_SEED_DOMAIN: u64 = 0x5255_4E4F_4646_5F46;

/// `"PRIORCHK"`.
pub(crate) const PRIOR_CONFLICT_CHECK_SEED_DOMAIN: u64 = 0x5052_494F_5243_484B;

/// An overdispersed starting value for a positive parameter: `reference`
/// scaled by `exp(U(-2, 2))`.
///
/// Every chain starting from the same point - the prior mode - leaves the
/// between-chain half of split R-hat blind to a sampler that has not left the
/// neighbourhood of its start. A bounded log-uniform factor is used rather than
/// a draw from the prior itself, because an inverse-gamma prior with shape at
/// most 2 has no variance and can put a chain's start many orders of magnitude
/// from anything the data support.
pub(crate) fn overdispersed_positive<R: Rng + ?Sized>(reference: f64, rng: &mut R) -> f64 {
    let start = reference * rng.gen_range(-START_HALF_WIDTH..START_HALF_WIDTH).exp();
    // A prior mode within a factor of e^2 of the representable range would
    // otherwise start the chain at infinity or zero; start at the mode itself.
    if start.is_finite() && start > 0.0 {
        start
    } else {
        reference
    }
}

/// An overdispersed starting value for a parameter in (-1, 1):
/// `tanh(atanh(center) + U(-1, 1))`, so a start about a center of 0 lies
/// anywhere from about -0.76 to 0.76. A center at or beyond the ends of the
/// interval, which no valid prior has, is moved just inside them.
pub(crate) fn overdispersed_unit_interval<R: Rng + ?Sized>(center: f64, rng: &mut R) -> f64 {
    let bound = 1.0 - f64::EPSILON;
    let center = if center.is_nan() {
        0.0
    } else {
        center.clamp(-bound, bound)
    };
    let start = (center.atanh() + rng.gen_range(-1.0..1.0)).tanh();
    start.clamp(-bound, bound)
}

/// An overdispersed starting value for a location: `center + scale U(-2, 2)`.
pub(crate) fn overdispersed_location<R: Rng + ?Sized>(center: f64, scale: f64, rng: &mut R) -> f64 {
    center + scale * rng.gen_range(-START_HALF_WIDTH..START_HALF_WIDTH)
}

/// Warmup, retention and thinning for one Gibbs fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GibbsSchedule {
    pub(crate) chains: usize,
    pub(crate) warmup: usize,
    pub(crate) draws: usize,
    pub(crate) thinning: usize,
    iterations: usize,
}

impl GibbsSchedule {
    pub(crate) fn new(
        chains: usize,
        warmup: usize,
        draws: usize,
        thinning: usize,
    ) -> Result<Self, BayesianForecastError> {
        let invalid = |message: &str| BayesianForecastError::InvalidConfiguration(message.into());
        if chains == 0 {
            return Err(invalid("number of chains must be positive"));
        }
        if draws == 0 {
            return Err(invalid("number of posterior draws must be positive"));
        }
        if thinning == 0 {
            return Err(invalid("thinning must be positive"));
        }
        let iterations = draws
            .checked_mul(thinning)
            .and_then(|retained| warmup.checked_add(retained))
            .ok_or_else(|| invalid("warmup, draws, and thinning imply too many iterations"))?;
        Ok(Self {
            chains,
            warmup,
            draws,
            thinning,
            iterations,
        })
    }

    /// Guard a fit's retained draws, `values_per_draw` multiplied together per
    /// draw, and one chain's working state, `working_per_chain`
    /// multiplied together, before either is allocated. The working state is
    /// limited per chain: the retained-draw limit already bounds the chain
    /// count, and a cap on the total would refuse, say, a period-52 seasonal
    /// fit to a few years of weekly data.
    pub(crate) fn check_fit_size(
        &self,
        what: &'static str,
        values_per_draw: &[usize],
        working_per_chain: &[usize],
    ) -> Result<(), AllocationLimitError> {
        let retained: Vec<usize> = [self.chains, self.draws]
            .into_iter()
            .chain(values_per_draw.iter().copied())
            .collect();
        checked_value_count(what, &retained, MAX_MATERIALIZED_VALUES)?;
        checked_value_count(what, working_per_chain, MAX_MATERIALIZED_VALUES)?;
        Ok(())
    }

    /// Whether the state after `iteration` (zero-based) is retained.
    fn retains(&self, iteration: usize) -> bool {
        retains(self.warmup, self.thinning, iteration)
    }
}

/// Whether the state after `iteration` (zero-based) is retained under
/// `warmup` and `thinning`: every `thinning`-th iteration after warmup,
/// ending on the last one. Shared by [`GibbsSchedule`] and the samplers that
/// keep their own schedule.
pub(crate) fn retains(warmup: usize, thinning: usize, iteration: usize) -> bool {
    iteration >= warmup && (iteration + 1 - warmup).is_multiple_of(thinning)
}

/// Run `chains` independent chains on the active Rayon pool, each with its
/// own ChaCha stream keyed by `(seed, chain, domain)`, and collect them in
/// chain order so the result does not depend on the pool size.
///
/// `chain` receives the chain index, its key and its stream, and returns that
/// chain's result. When several chains fail, the error of the first failing
/// chain in chain order is returned, whatever order the pool ran them in: the
/// results are gathered into a `Vec` before the first error is picked, because
/// collecting a parallel iterator straight into a `Result` keeps whichever
/// error a worker records first.
pub(crate) fn run_chains<T, E, F>(
    chains: usize,
    seed: u64,
    domain: u64,
    chain: F,
) -> Result<Vec<T>, E>
where
    T: Send,
    E: Send,
    F: Fn(usize, u64, &mut ChaCha8Rng) -> Result<T, E> + Sync,
{
    (0..chains)
        .into_par_iter()
        .map(|index| {
            let key = chain_seed(seed, index, domain);
            let mut rng = ChaCha8Rng::seed_from_u64(key);
            chain(index, key, &mut rng)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .collect()
}

/// Run a seeded Gibbs sampler under `schedule`.
///
/// `start` builds a chain's initial state from a stream of its own, keyed by
/// the chain's sampling key, so every chain - chain 0 included - starts from
/// its own overdispersed point, deterministically given the seed and
/// independently of the Rayon pool.
/// `step` performs one full sweep and, when its `retain` argument is true,
/// returns the draw to keep.
///
/// The schedule's length is limited here and not in [`GibbsSchedule::new`]:
/// a fit that is sampled exactly has a schedule too, and never runs it.
pub(crate) fn run_gibbs_chains<S, T, E, Start, Step>(
    schedule: &GibbsSchedule,
    seed: u64,
    fit_domain: u64,
    start: Start,
    step: Step,
) -> Result<Vec<Vec<T>>, E>
where
    T: Send,
    E: Send + From<BayesianForecastError>,
    Start: Fn(&mut ChaCha8Rng) -> Result<S, E> + Sync,
    Step: Fn(&mut S, &mut ChaCha8Rng, bool) -> Result<Option<T>, E> + Sync,
{
    check_iterations(schedule.chains, schedule.iterations)
        .map_err(BayesianForecastError::InvalidConfiguration)?;
    run_chains(schedule.chains, seed, fit_domain, |_, key, rng| {
        let mut start_rng = ChaCha8Rng::seed_from_u64(chain_seed(key, 0, START_SEED_DOMAIN));
        let mut state = start(&mut start_rng)?;
        let mut draws = Vec::with_capacity(schedule.draws);
        for iteration in 0..schedule.iterations {
            if let Some(draw) = step(&mut state, rng, schedule.retains(iteration))? {
                draws.push(draw);
            }
        }
        debug_assert_eq!(draws.len(), schedule.draws);
        Ok(draws)
    })
}

/// A posterior draw as the numbers that identify it, for [`posterior_seed`].
pub(crate) trait DrawValues {
    fn values(&self) -> Vec<f64>;
}

/// `seed` keyed to the posterior `chains` hold.
pub(crate) fn forecast_seed<D: DrawValues>(seed: u64, chains: &[Vec<D>]) -> u64 {
    let draws = chains
        .first()
        .into_iter()
        .flat_map(|chain| key_draws(chain));
    posterior_seed(seed, draws.flat_map(DrawValues::values))
}

/// Pair every posterior draw with one simulated result, one ChaCha stream per
/// chain keyed by `(seed, posterior, chain, domain)` through [`forecast_seed`],
/// preserving `[chain][draw]` order. As in [`run_chains`], an error is that of
/// the first failing chain in chain order.
pub(crate) fn simulate_draws<D, P, E, F>(
    chains: &[Vec<D>],
    seed: u64,
    domain: u64,
    simulate: F,
) -> Result<Vec<Vec<P>>, E>
where
    D: Sync + DrawValues,
    P: Send,
    E: Send,
    F: Fn(usize, usize, &D, &mut ChaCha8Rng) -> Result<P, E> + Sync,
{
    simulate_draws_from(chains, forecast_seed(seed, chains), domain, simulate)
}

/// [`simulate_draws`] with a seed that is not keyed to the draws. Prior simulations
/// use it: they have no data to be keyed to, and two priors compared at one seed
/// should share their noise.
pub(crate) fn simulate_draws_from<D, P, E, F>(
    chains: &[Vec<D>],
    seed: u64,
    domain: u64,
    simulate: F,
) -> Result<Vec<Vec<P>>, E>
where
    D: Sync,
    P: Send,
    E: Send,
    F: Fn(usize, usize, &D, &mut ChaCha8Rng) -> Result<P, E> + Sync,
{
    chains
        .par_iter()
        .enumerate()
        .map(|(chain_index, chain)| {
            let mut rng = ChaCha8Rng::seed_from_u64(chain_seed(seed, chain_index, domain));
            chain
                .iter()
                .enumerate()
                .map(|(draw_index, draw)| simulate(chain_index, draw_index, draw, &mut rng))
                .collect()
        })
        .collect::<Vec<_>>()
        .into_iter()
        .collect()
}

/// Paths indexed `[chain][draw][step]`.
pub type Paths = Vec<Vec<Vec<f64>>>;

/// Turn per-draw groups of `K` paths into `K` separate `[chain][draw][step]`
/// arrays.
pub(crate) fn split_paths<const K: usize>(per_draw: Vec<Vec<[Vec<f64>; K]>>) -> [Paths; K] {
    let mut split: [Paths; K] = std::array::from_fn(|_| Vec::with_capacity(per_draw.len()));
    for chain in per_draw {
        let mut chain_split: [Vec<Vec<f64>>; K] =
            std::array::from_fn(|_| Vec::with_capacity(chain.len()));
        for draw in chain {
            for (target, path) in chain_split.iter_mut().zip(draw) {
                target.push(path);
            }
        }
        for (target, chain_paths) in split.iter_mut().zip(chain_split) {
            target.push(chain_paths);
        }
    }
    split
}

/// Posterior-predictive mean at each horizon, from the scale-aware
/// implementation the sampler's `mean()` accessors already use.
///
/// Accumulating the paths and dividing by their count at the end overflows on
/// input that is entirely finite: two paths holding `1e308` sum to infinity,
/// and the infinity survives the division. See
/// [`crate::diagnostics::scaled_moments`], which centres the draws at one
/// horizon on the first of them and divides by the largest deviation from it
/// before summing, so no partial sum can leave the representable range.
///
/// `validate_paths` has already rejected an empty, ragged or non-finite
/// forecast, so the `NaN` that `scaled_moments` reports for those cases cannot
/// reach a caller from here.
pub fn path_means(paths: &[Vec<Vec<f64>>]) -> Result<Vec<f64>, BayesianForecastError> {
    let horizon = validate_paths(paths)?;
    Ok((0..horizon)
        .map(|step| {
            crate::diagnostics::scaled_moments(|| paths.iter().flatten().map(|path| path[step])).0
        })
        .collect())
}

/// Empirical quantiles at each horizon, by [`sorted_quantile`].
pub fn path_quantiles(
    paths: &[Vec<Vec<f64>>],
    probabilities: &[f64],
) -> Result<Vec<ForecastQuantile>, BayesianForecastError> {
    let horizon = validate_paths(paths)?;
    if probabilities
        .iter()
        .any(|probability| !probability.is_finite() || !(0.0..=1.0).contains(probability))
    {
        return Err(BayesianForecastError::InvalidConfiguration(
            "quantile probabilities must be finite and between zero and one".into(),
        ));
    }
    let ordered_by_step: Vec<Vec<f64>> = (0..horizon)
        .map(|step| {
            let mut values: Vec<f64> = paths.iter().flatten().map(|path| path[step]).collect();
            values.sort_by(f64::total_cmp);
            values
        })
        .collect();
    Ok(probabilities
        .iter()
        .map(|&probability| ForecastQuantile {
            probability,
            values: ordered_by_step
                .iter()
                .map(|ordered| sorted_quantile(ordered, probability))
                .collect(),
        })
        .collect())
}

/// The common horizon of a non-empty, rectangular, finite forecast.
pub fn validate_paths(paths: &[Vec<Vec<f64>>]) -> Result<usize, BayesianForecastError> {
    let horizon = paths
        .first()
        .and_then(|chain| chain.first())
        .map_or(0, Vec::len);
    if paths.is_empty() || paths.iter().any(Vec::is_empty) || horizon == 0 {
        return Err(BayesianForecastError::InvalidConfiguration(
            "forecast must contain at least one non-empty path per chain".into(),
        ));
    }
    if paths.iter().flatten().any(|path| path.len() != horizon) {
        return Err(BayesianForecastError::InvalidConfiguration(
            "forecast paths must all have the same horizon".into(),
        ));
    }
    if paths
        .iter()
        .flatten()
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err(BayesianForecastError::NumericalFailure(
            "forecast contains a non-finite value".into(),
        ));
    }
    Ok(horizon)
}

/// The `probability` quantile of the ascending `ordered`, interpolated
/// linearly between the order statistics either side of position
/// `(n - 1) * probability`.
///
/// The function is total: an empty `ordered`, or a `probability` that is not
/// finite or lies outside `[0, 1]`, has no quantile and returns `NaN` rather
/// than panicking or extrapolating. Callers that report these cases as errors
/// check them first.
///
/// This is the one empirical-quantile rule behind every forecast interval
/// and quantile, native or in `rustmc.evaluation`. On finite draws it
/// reproduces NumPy's default `linear` method bit for bit (up to the sign of
/// a zero, as NumPy's partition leaves `-0.0` and `0.0` unordered), including
/// its interpolation `_lerp`: the step is taken from the nearer neighbour, `lower + span * w`
/// below the midpoint and `upper - span * (1 - w)` from it on, so each end
/// of a gap is reproduced exactly and a small value between large draws is
/// not rounded against the far one. A whole-number position or two equal
/// neighbours therefore return an order statistic exactly: the interval of
/// a constant forecast is that constant.
///
/// The one departure is a gap too wide to represent, between draws of
/// opposite sign near the top of the range, where NumPy returns an infinity
/// or NaN. The convex form `lower * (1 - w) + upper * w` cannot overflow and
/// is used instead.
pub fn sorted_quantile(ordered: &[f64], probability: f64) -> f64 {
    if ordered.is_empty() || !(0.0..=1.0).contains(&probability) {
        return f64::NAN;
    }
    let last = ordered.len() - 1;
    let index = last as f64 * probability;
    if index >= last as f64 {
        return ordered[last];
    }
    let lower = index.floor() as usize;
    let weight = index - lower as f64;
    let (below, above) = (ordered[lower], ordered[lower + 1]);
    let span = above - below;
    if !span.is_finite() {
        below * (1.0 - weight) + above * weight
    } else if weight >= 0.5 {
        above - span * (1.0 - weight)
    } else {
        below + span * weight
    }
}

/// Running totals along every path: step `h` holds the sum of steps `0..=h`
/// of the same draw, so the dependence between horizons is kept.
pub fn cumulative_paths(paths: &[Vec<Vec<f64>>]) -> Result<Paths, BayesianForecastError> {
    paths
        .iter()
        .map(|chain| {
            chain
                .iter()
                .map(|path| {
                    let mut total = 0.0;
                    path.iter()
                        .map(|&value| {
                            total += value;
                            if total.is_finite() {
                                Ok(total)
                            } else {
                                Err(BayesianForecastError::NumericalFailure(
                                    "a cumulative forecast total is not finite".into(),
                                ))
                            }
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

/// Lower Cholesky factor of a row-major `d x d` matrix, written into `factor`
/// (which must hold `d * d` values and start zeroed above the diagonal).
///
/// Fails on a non-positive or non-finite pivot. Stack-allocated callers such
/// as the two-state trend filter use this directly to stay allocation-free.
pub(crate) fn cholesky_into(matrix: &[f64], d: usize, factor: &mut [f64]) -> Result<(), ()> {
    for i in 0..d {
        for j in 0..=i {
            let mut value = matrix[i * d + j];
            for k in 0..j {
                value -= factor[i * d + k] * factor[j * d + k];
            }
            if i == j {
                if !value.is_finite() || value <= 0.0 {
                    return Err(());
                }
                factor[i * d + j] = value.sqrt();
            } else {
                factor[i * d + j] = value / factor[j * d + j];
            }
        }
    }
    Ok(())
}

/// Lower Cholesky factor of a row-major `d x d` matrix.
pub(crate) fn cholesky(matrix: &[f64], d: usize) -> Result<Vec<f64>, ()> {
    let mut factor = vec![0.0; d * d];
    cholesky_into(matrix, d, &mut factor)?;
    Ok(factor)
}

/// Solve `L x = b` for a row-major lower-triangular `L`.
pub(crate) fn solve_lower(lower: &[f64], d: usize, right_hand_side: &[f64]) -> Vec<f64> {
    let mut solution = vec![0.0; d];
    for row in 0..d {
        let mut value = right_hand_side[row];
        for column in 0..row {
            value -= lower[row * d + column] * solution[column];
        }
        solution[row] = value / lower[row * d + row];
    }
    solution
}

/// Solve `L' x = b` for a row-major lower-triangular `L`.
pub(crate) fn solve_lower_transpose(lower: &[f64], d: usize, right_hand_side: &[f64]) -> Vec<f64> {
    let mut solution = vec![0.0; d];
    for row in (0..d).rev() {
        let mut value = right_hand_side[row];
        for column in row + 1..d {
            value -= lower[column * d + row] * solution[column];
        }
        solution[row] = value / lower[row * d + row];
    }
    solution
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_count_rejects_overflow_and_the_limit_with_a_typed_error() {
        assert_eq!(checked_value_count("x", &[4, 5], 20), Ok(20));
        let error = checked_value_count("local-level forecast", &[4, 6], 20).unwrap_err();
        assert_eq!(error.requested, Some(24));
        assert!(error.to_string().contains("local-level forecast"));
        let overflow = checked_value_count("x", &[usize::MAX, 2], 20).unwrap_err();
        assert_eq!(overflow.requested, None);
        let converted: BayesianForecastError = overflow.into();
        assert!(matches!(
            converted,
            BayesianForecastError::InvalidConfiguration(_)
        ));
        let ragged = vec![vec![0u8; 3], vec![0u8; 2]];
        assert_eq!(check_forecast_size("f", &ragged, 4, 2), Ok(40));
    }

    #[test]
    fn schedule_retains_the_last_iteration_of_every_thinning_block() {
        let schedule = GibbsSchedule::new(1, 3, 4, 2).unwrap();
        let retained: Vec<usize> = (0..schedule.iterations)
            .filter(|&iteration| schedule.retains(iteration))
            .collect();
        assert_eq!(retained, vec![4, 6, 8, 10]);
        assert_eq!(schedule.iterations, 11);
        assert!(GibbsSchedule::new(0, 1, 1, 1).is_err());
        assert!(GibbsSchedule::new(1, 1, 0, 1).is_err());
        assert!(GibbsSchedule::new(1, 1, 1, 0).is_err());
        assert!(GibbsSchedule::new(1, 1, usize::MAX, 2).is_err());
    }

    #[test]
    fn schedules_are_limited_by_iterations_over_all_chains() {
        let limit = MAX_MATERIALIZED_VALUES;
        assert!(check_iterations(5, limit / 5).is_ok());
        assert!(check_iterations(1, limit).is_ok());
        for (chains, warmup, draws, thinning) in [
            (5, limit / 5 - 3, 2, 2),
            (1, 0, 1, limit + 1),
            (1, usize::MAX - 1, 1, 1),
            (usize::MAX, 1, 1, 1),
        ] {
            let schedule = GibbsSchedule::new(chains, warmup, draws, thinning).unwrap();
            let error = run_gibbs_chains(
                &schedule,
                1,
                0x1234,
                |_| Ok::<_, BayesianForecastError>(()),
                |_, _, _| -> Result<Option<()>, _> { panic!("a chain ran") },
            )
            .unwrap_err();
            assert!(error.to_string().contains("safety limit"), "{error}");
        }
    }

    #[test]
    fn overdispersed_starts_stay_inside_their_window_and_use_it() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let starts: Vec<f64> = (0..2000)
            .map(|_| overdispersed_positive(0.5, &mut rng))
            .collect();
        let (lowest, highest) = starts
            .iter()
            .fold((f64::MAX, 0.0f64), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        assert!(lowest >= 0.5 * (-2.0f64).exp() && highest <= 0.5 * 2.0f64.exp());
        assert!(lowest < 0.1 && highest > 2.5, "{lowest} {highest}");
        for extreme in [f64::MAX / 2.0, f64::from_bits(1)] {
            for _ in 0..100 {
                let start = overdispersed_positive(extreme, &mut rng);
                assert!(start.is_finite() && start > 0.0, "{extreme} -> {start}");
            }
        }
        let locations: Vec<f64> = (0..2000)
            .map(|_| overdispersed_location(10.0, 0.5, &mut rng))
            .collect();
        assert!(locations.iter().all(|x| (9.0..=11.0).contains(x)));
        assert!(locations.iter().any(|x| *x < 9.2) && locations.iter().any(|x| *x > 10.8));
    }

    #[test]
    fn every_chain_starts_from_its_own_seeded_point() {
        let schedule = GibbsSchedule::new(4, 0, 1, 1).unwrap();
        let starts = |seed: u64, threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    run_gibbs_chains(
                        &schedule,
                        seed,
                        0x1234,
                        |rng| Ok::<_, BayesianForecastError>(overdispersed_positive(1.0, rng)),
                        |start: &mut f64, _, retain| Ok(retain.then_some(*start)),
                    )
                    .unwrap()
                })
        };
        let first: Vec<f64> = starts(7, 1).into_iter().flatten().collect();
        assert_eq!(first.len(), 4);
        for (i, a) in first.iter().enumerate() {
            for b in &first[i + 1..] {
                assert_ne!(a, b, "two chains share a starting point");
            }
        }
        let again: Vec<f64> = starts(7, 3).into_iter().flatten().collect();
        assert_eq!(first, again, "starts must depend only on the seed");
        let other: Vec<f64> = starts(8, 1).into_iter().flatten().collect();
        assert_ne!(first[0], other[0], "chain 0's start must follow the seed");
    }

    /// Every seed domain in the crate: each stage that keys a stream from a
    /// caller's seed passes one of these to `chain_seed` (or `stream_seed`).
    fn every_seed_domain() -> Vec<u64> {
        use crate::forecast_evaluation::PIT_SEED_DOMAIN;
        use crate::seeding::{
            DEFAULT_FORECAST_SEED_DOMAIN, POSTERIOR_PREDICT_SEED_DOMAIN, PRIOR_PREDICT_SEED_DOMAIN,
            SAMPLER_FIT_SEED_DOMAIN, SAMPLER_INIT_SEED_DOMAIN,
        };
        vec![
            SAMPLER_FIT_SEED_DOMAIN,
            SAMPLER_INIT_SEED_DOMAIN,
            POSTERIOR_PREDICT_SEED_DOMAIN,
            PRIOR_PREDICT_SEED_DOMAIN,
            DEFAULT_FORECAST_SEED_DOMAIN,
            START_SEED_DOMAIN,
            LOCAL_LEVEL_FIT_SEED_DOMAIN,
            LOCAL_LEVEL_FORECAST_SEED_DOMAIN,
            TREND_FIT_SEED_DOMAIN,
            TREND_FORECAST_SEED_DOMAIN,
            SEASONAL_FIT_SEED_DOMAIN,
            SEASONAL_FORECAST_SEED_DOMAIN,
            AR_FIT_SEED_DOMAIN,
            AR_FORECAST_SEED_DOMAIN,
            REGRESSION_FIT_SEED_DOMAIN,
            REGRESSION_FORECAST_SEED_DOMAIN,
            STRUCTURAL_FIT_SEED_DOMAIN,
            STRUCTURAL_FORECAST_SEED_DOMAIN,
            STRUCTURAL_PRIOR_SEED_DOMAIN,
            HURDLE_FIT_SEED_DOMAIN,
            HURDLE_FORECAST_SEED_DOMAIN,
            HIERARCHICAL_FIT_SEED_DOMAIN,
            HIERARCHICAL_FORECAST_SEED_DOMAIN,
            DYNAMIC_GLM_FIT_SEED_DOMAIN,
            DYNAMIC_GLM_FORECAST_SEED_DOMAIN,
            DYNAMIC_GLM_PRIOR_SEED_DOMAIN,
            DYNAMIC_GLM_PRIOR_FORECAST_SEED_DOMAIN,
            RUNOFF_FIT_SEED_DOMAIN,
            PRIOR_CONFLICT_CHECK_SEED_DOMAIN,
            PIT_SEED_DOMAIN,
        ]
    }

    #[test]
    fn every_seed_domain_in_the_crate_is_distinct() {
        // `chain_seed` is a bijection in the domain for a fixed seed and
        // chain, so distinct domains give every stage its own stream for any
        // caller seed and chain index.
        let domains = every_seed_domain();
        let unique: std::collections::HashSet<u64> = domains.iter().copied().collect();
        assert_eq!(
            unique.len(),
            domains.len(),
            "two stages share a seed domain"
        );
        for chain in 0..4 {
            let keys: std::collections::HashSet<u64> = domains
                .iter()
                .map(|&domain| chain_seed(42, chain, domain))
                .collect();
            assert_eq!(keys.len(), domains.len(), "chain {chain}");
        }
    }

    #[test]
    fn default_forecasts_avoid_the_streams_their_fits_sampled_from() {
        // A forecast made without a seed keys chain `c` of the model's forecast
        // stage from `default_forecast_seed(fit_seed)`. None of those keys may
        // be a key that any stage derives from the fit seed itself: every
        // domain's chain keys (fits, forecasts and prior predictive with
        // `seed=fit_seed`, the HMC/NUTS sampler and its starts, graph posterior
        // and prior prediction, randomized PIT), the start key a Gibbs chain
        // derives from its chain key, and the forecast keys a structural prior
        // prediction nests under its prior key.
        use crate::seeding::default_forecast_seed;
        let forecast_stages = [
            LOCAL_LEVEL_FORECAST_SEED_DOMAIN,
            TREND_FORECAST_SEED_DOMAIN,
            SEASONAL_FORECAST_SEED_DOMAIN,
            AR_FORECAST_SEED_DOMAIN,
            REGRESSION_FORECAST_SEED_DOMAIN,
            STRUCTURAL_FORECAST_SEED_DOMAIN,
            HURDLE_FORECAST_SEED_DOMAIN,
            HIERARCHICAL_FORECAST_SEED_DOMAIN,
            DYNAMIC_GLM_FORECAST_SEED_DOMAIN,
        ];
        // The default's own domain is the derivation itself; no stage seeds a
        // generator from it directly.
        let domains: Vec<u64> = every_seed_domain()
            .into_iter()
            .filter(|&domain| domain != crate::seeding::DEFAULT_FORECAST_SEED_DOMAIN)
            .collect();
        for fit_seed in [0u64, 1, 42, 43, 1 << 40, u64::MAX] {
            let mut taken = std::collections::HashSet::new();
            for chain in 0..8 {
                for &domain in &domains {
                    let key = chain_seed(fit_seed, chain, domain);
                    taken.insert(key);
                    taken.insert(chain_seed(key, 0, START_SEED_DOMAIN));
                }
                let prior = chain_seed(fit_seed, 0, STRUCTURAL_PRIOR_SEED_DOMAIN);
                taken.insert(chain_seed(prior, chain, STRUCTURAL_FORECAST_SEED_DOMAIN));
            }
            let default = default_forecast_seed(fit_seed);
            assert!(!taken.contains(&default), "seed {fit_seed}");
            for chain in 0..8 {
                for &domain in &forecast_stages {
                    let key = chain_seed(default, chain, domain);
                    assert!(!taken.contains(&key), "seed {fit_seed} chain {chain}");
                }
            }
        }
    }

    #[derive(Clone)]
    struct NoValues;

    impl DrawValues for NoValues {
        fn values(&self) -> Vec<f64> {
            vec![]
        }
    }

    #[test]
    fn the_first_failing_chain_in_chain_order_is_reported_whatever_the_pool() {
        // Every chain fails with its own index; chain 0 fails last in wall
        // time, so a driver that kept the first error a worker recorded would
        // report another chain's on a multi-thread pool.
        let failing = |index: usize| {
            if index == 0 {
                std::thread::sleep(std::time::Duration::from_millis(30));
            }
            Err::<(), usize>(index)
        };
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let fitted = pool.install(|| run_chains(8, 1, 0x1234, |index, _, _| failing(index)));
            assert_eq!(fitted, Err(0), "{threads} threads");
            let draws = vec![vec![NoValues]; 8];
            let simulated = pool.install(|| {
                simulate_draws(&draws, 1, 0x1234, |chain, _, _, _| {
                    failing(chain).map(|()| 0u8)
                })
            });
            assert_eq!(simulated, Err(0), "{threads} threads");
        }
    }

    #[test]
    fn finite_observation_requirement_names_the_model_and_the_shortfall() {
        assert_eq!(
            require_finite_observations(&[1.0, f64::NAN, 2.0], 2, "local-level"),
            Ok(2)
        );
        let error = require_finite_observations(&[1.0, f64::NAN], 2, "local-level").unwrap_err();
        assert!(error.to_string().contains("at least 2 finite observations"));
        assert!(require_finite_observations(&[f64::NAN], 0, "structural").is_err());
        assert_eq!(require_finite_observations(&[0.0], 0, "structural"), Ok(1));
        for infinity in [f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                require_finite_observations(&[1.0, 2.0, infinity], 0, "structural"),
                Err(BayesianForecastError::InvalidObservations(
                    "observations may be finite or NaN, but not infinite".into()
                ))
            );
        }
    }

    #[test]
    fn sorted_quantile_is_exact_on_ties_and_order_statistics() {
        // The convex form 0.1 * (1 - w) + 0.1 * w is not 0.1 for this weight.
        let constant = vec![0.1; 41];
        assert_eq!(sorted_quantile(&constant, 0.025), 0.1);
        assert_eq!(sorted_quantile(&constant, 0.975), 0.1);
        let ordered = [1.0, 2.0, 4.0, 8.0, 16.0];
        assert_eq!(sorted_quantile(&ordered, 0.0), 1.0);
        assert_eq!(sorted_quantile(&ordered, 0.5), 4.0);
        assert_eq!(sorted_quantile(&ordered, 1.0), 16.0);
        assert_eq!(sorted_quantile(&ordered, 0.125), 1.5);
        assert_eq!(sorted_quantile(&ordered, 0.875), 12.0);
        assert_eq!(sorted_quantile(&[3.0], 0.3), 3.0);
        // Total: no quantile is NaN, never a panic or an extrapolation.
        assert!(sorted_quantile(&[], 0.5).is_nan());
        for probability in [-0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                sorted_quantile(&ordered, probability).is_nan(),
                "{probability}"
            );
        }
        // A span wider than f64::MAX interpolates without overflowing.
        let extremes = [-f64::MAX, f64::MAX];
        assert_eq!(sorted_quantile(&extremes, 0.5), 0.0);
        assert!(sorted_quantile(&extremes, 0.25).is_finite());
    }

    #[test]
    fn sorted_quantile_reproduces_numpy_linear_interpolation() {
        // Expected values are np.quantile(x, p) (method="linear") from
        // NumPy 2.4.2, printed with repr.
        // From the midpoint on NumPy steps back from the upper draw, so a
        // value near zero between large draws keeps its low bits.
        assert_eq!(sorted_quantile(&[-1e16, 1e16 + 2.0], 0.5), 2.0);
        assert_eq!(sorted_quantile(&[-1e16, 1e16 + 2.0], 0.25), -5e15);
        let ordered = [-3.0, -1.0 / 3.0, 0.1, 0.7, 2.5];
        for (probability, expected) in [
            (0.125, -1.6666666666666665),
            (0.13, -1.613333333333333),
            (0.69, 0.5559999999999998),
            (0.3, -0.24666666666666665),
            (0.99, 2.428),
        ] {
            assert_eq!(
                sorted_quantile(&ordered, probability),
                expected,
                "{probability}"
            );
        }
        // Monotone in the probability, including across the midpoint switch.
        let draws = [-1e16, -0.1, 1e-300, 3.0, 1e16 + 2.0];
        let mut previous = f64::NEG_INFINITY;
        for step in 0..=4000 {
            let value = sorted_quantile(&draws, step as f64 / 4000.0);
            assert!(value >= previous, "{step}: {value} < {previous}");
            previous = value;
        }
    }

    #[test]
    fn cumulative_paths_keep_draws_aligned_and_refuse_overflow() {
        let paths = vec![vec![vec![1.0, 2.0, 3.0], vec![-1.0, 0.5, 0.5]]];
        assert_eq!(
            cumulative_paths(&paths).unwrap(),
            vec![vec![vec![1.0, 3.0, 6.0], vec![-1.0, -0.5, 0.0]]]
        );
        let overflowing = vec![vec![vec![f64::MAX, f64::MAX]]];
        assert!(matches!(
            cumulative_paths(&overflowing),
            Err(BayesianForecastError::NumericalFailure(_))
        ));
    }

    #[test]
    fn slice_steps_leave_a_known_density_invariant() {
        // InverseGamma(4, 3) has mean 1 and variance 0.5; chained slice steps
        // started far out must reproduce both.
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let log_density = |q: f64| -5.0 * q.ln() - 3.0 / q;
        let mut value = 50.0;
        let draws = 40_000;
        let (mut sum, mut sum_sq) = (0.0, 0.0);
        for _ in 0..draws {
            value = slice_sample_positive(value, log_density, &mut rng).unwrap();
            sum += value;
            sum_sq += value * value;
        }
        let mean = sum / draws as f64;
        let variance = sum_sq / draws as f64 - mean * mean;
        assert!((mean - 1.0).abs() < 0.02, "{mean}");
        assert!((variance - 0.5).abs() < 0.06, "{variance}");

        // A start with no finite density is refused, and a density that is
        // -inf or NaN away from the start is treated as outside the slice.
        assert!(slice_sample_positive(1.0, |_| f64::NAN, &mut rng).is_err());
        let bounded = |q: f64| if q < 2.0 { 0.0 } else { f64::NAN };
        for _ in 0..200 {
            value = slice_sample_positive(1.0, bounded, &mut rng).unwrap();
            assert!(value > 0.0 && value < 2.0);
        }

        // InverseGamma(1e17, 1e17) sits at 1 with a standard deviation of
        // 3e-9, and its log density there is about -1e17, where floating-point
        // numbers are 16 apart: subtracting an exponential draw rounds to
        // nothing, and the density is flat to rounding near its peak. A strict
        // slice was then empty at the current point and the step failed.
        let concentrated = |q: f64| -(1e17 + 1.0) * q.ln() - 1e17 / q;
        let mut value = 1.0;
        for _ in 0..200 {
            value = slice_sample_positive(value, concentrated, &mut rng).unwrap();
            assert!((value - 1.0).abs() < 1e-5, "{value}");
        }
    }

    /// Chained unit-interval slice steps on the shifted-beta density reproduce
    /// the moments of `2 B - 1` with `B ~ Beta(3, 1.5)`, from the beta
    /// distribution's closed forms: mean `(a - b) / (a + b)` = 1/3, so
    /// `alpha` pulls toward 1, and variance `4 a b / ((a + b)^2 (a + b + 1))`.
    /// That checks the density's orientation and the step's `atanh` Jacobian.
    #[test]
    fn unit_interval_slice_steps_reproduce_the_shifted_beta_moments() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let prior = ShiftedBetaPrior::new(3.0, 1.5).unwrap();
        let (a, b) = (3.0, 1.5);
        let exact_mean = (a - b) / (a + b);
        let exact_variance = 4.0 * a * b / ((a + b) * (a + b) * (a + b + 1.0));
        let mut value = -0.9;
        let draws = 40_000;
        let (mut sum, mut sum_sq) = (0.0, 0.0);
        for _ in 0..draws {
            value = slice_sample_unit_interval(value, |r| prior.log_density(r), &mut rng).unwrap();
            assert!(in_open_unit_interval(value));
            sum += value;
            sum_sq += value * value;
        }
        let mean = sum / draws as f64;
        let variance = sum_sq / draws as f64 - mean * mean;
        assert!(
            (mean - exact_mean).abs() < 0.02,
            "{mean} against {exact_mean}"
        );
        assert!(
            (variance - exact_variance).abs() < 0.02,
            "{variance} against {exact_variance}"
        );
        assert!((prior.mean() - exact_mean).abs() < 1e-15);

        for (alpha, beta) in [
            (0.5, 2.0),
            (2.0, 0.99),
            (0.0, 1.0),
            (f64::NAN, 2.0),
            (1e20, 1.0),
            (1.0, 2e6),
            (f64::INFINITY, 1.0),
        ] {
            assert!(ShiftedBetaPrior::new(alpha, beta).is_err());
        }
        assert!(ShiftedBetaPrior::new(1.0, 1.0).is_ok());
        assert!(ShiftedBetaPrior::new(1.0, ShiftedBetaPrior::MAX_SHAPE).is_ok());
        assert!(slice_sample_unit_interval(1.0, |_| 0.0, &mut rng).is_err());
    }

    #[test]
    fn inverse_gamma_rejects_parameters_without_a_representable_rate() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        assert!(sample_inverse_gamma(2.0, f64::from_bits(1), &mut rng).is_err());
        assert!(sample_inverse_gamma(0.0, 1.0, &mut rng).is_err());
        assert!(sample_inverse_gamma(2.0, 1.0, &mut rng).unwrap() > 0.0);
    }
}
