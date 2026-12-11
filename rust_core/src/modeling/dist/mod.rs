//! Univariate distributions for log densities written over [`Real`].
//!
//! Each distribution is a unit struct with associated functions: `lpdf`
//! (continuous) or `lpmf` (discrete) for the log density, `lcdf` and `lccdf`
//! for the log distribution function and its complement where this module
//! has them, and `sample` for a seeded draw on `f64`. Every log density
//! includes its normalizing constants: there is no mode that drops terms,
//! so values can be compared across models and with other libraries.
//!
//! ```
//! use rustmc_core::ad::{self, Real};
//! use rustmc_core::modeling::dist::{Exponential, Normal};
//!
//! /// y ~ Normal(mu, sigma), mu ~ Normal(0, 10), sigma ~ Exponential(1),
//! /// at mu = theta[0] and sigma = exp(theta[1]) (with its log-Jacobian).
//! fn log_density<R: Real>(theta: &[R], y: &[f64]) -> R {
//!     let (mu, log_sigma) = (theta[0], theta[1]);
//!     let sigma = log_sigma.exp();
//!     Normal::lpdf(mu, 0.0, 10.0)
//!         + Exponential::lpdf(sigma, 1.0)
//!         + log_sigma
//!         + Normal::lpdf(y, mu, sigma)
//! }
//!
//! let y = [1.2, 0.4, 2.2, 1.9];
//! let value: f64 = log_density(&[1.0, 0.0], &y);
//! let (same, gradient) = ad::value_and_gradient(|t| log_density(t, &y), &[1.0, 0.0]);
//! assert_eq!(value, same);
//! assert_eq!(gradient.len(), 2);
//! ```
//!
//! # What is here
//!
//! | Distribution | Parameters | `lpdf` | `lcdf`, `lccdf` |
//! |---|---|---|---|
//! | [`Normal`] | mean `mu`, sd `sigma` | yes | yes |
//! | [`StudentT`] | `nu`, `mu`, `sigma` | yes | no |
//! | [`Cauchy`] | `mu`, `sigma` | yes | yes |
//! | [`Laplace`] | `mu`, scale `b` | yes | yes |
//! | [`Logistic`] | `mu`, scale `s` | yes | yes |
//! | [`Gumbel`] | `mu`, scale `beta` | yes | yes |
//! | [`SkewNormal`] | `xi`, `omega`, shape `alpha` | yes | no (needs Owen's T) |
//! | [`HalfNormal`] | `sigma` | yes | yes |
//! | [`HalfCauchy`] | `sigma` | yes | yes |
//! | [`HalfStudentT`] | `nu`, `sigma` | yes | no |
//! | [`Exponential`] | rate `lambda` | yes | yes |
//! | [`Gamma`] | shape `alpha`, rate `beta` | yes | no |
//! | [`InverseGamma`] | shape `alpha`, scale `beta` | yes | no |
//! | [`Weibull`] | shape `alpha`, scale `sigma` | yes | yes |
//! | [`LogNormal`] | `mu`, `sigma` of the log | yes | yes |
//! | [`Beta`] | shapes `alpha`, `beta` | yes | no |
//! | [`Uniform`] | `lower`, `upper` | yes | yes |
//!
//! | Discrete | Parameters | `lpmf` | `lcdf`, `lccdf` |
//! |---|---|---|---|
//! | [`Bernoulli`] | probability `p` | yes | yes |
//! | [`BernoulliLogit`] | log odds `eta` | yes | yes |
//! | [`Binomial`] | trials `n` (counts), `p` | yes | no |
//! | [`BinomialLogit`] | trials `n` (counts), `eta` | yes | no |
//! | [`Poisson`] | rate `lambda` | yes | no |
//! | [`PoissonLog`] | log rate `eta` | yes | no |
//! | [`NegativeBinomial`] | mean `mu`, size `phi` | yes | no |
//! | [`BetaBinomial`] | trials `n` (counts), `alpha`, `beta` | yes | no |
//! | [`Geometric`] | `p` (failures before a success) | yes | yes |
//!
//! Every one has `sample`. The distribution functions marked "no" need the
//! incomplete gamma or beta function, which the crate does not have yet.
//!
//! # Accuracy
//!
//! Values are checked against mpmath at 60 digits, at typical points and in
//! the tails (`ln Φ` at -40, Cauchy at ±1e200, gamma and beta shapes of
//! 1e6, scales of 1e-10 and 1e10). The log densities are within 1e-14 of it
//! (relative where the value exceeds 1 in magnitude, absolute below, which
//! is the relative error of the density itself), and most within 3e-16.
//! The log distribution functions are within 1e-14 relative. The exceptions
//! are inputs that are themselves ill-conditioned: LogNormal with
//! `sigma = 1e-3` carries the rounding of `ln x` divided by `sigma` (7e-14
//! in `lpdf`, 8e-14 in `lcdf`), Weibull with
//! shape 50 multiplies the rounding of `ln(x / sigma)` by 50 (6e-14), and
//! the Gumbel survival function far below the mode multiplies the rounding
//! of `exp(-z)` by `exp(-z)` (1.2e-14 at z = -6). The gamma, inverse-gamma
//! and beta densities use Loader's saddle-point form (as R does), so their
//! values at shapes of 1e6 stay within the bounds above.
//!
//! The discrete log masses are within 1e-14 too (binomial at a million
//! trials, Poisson at a million counts, negative binomial with size 1e12),
//! except the beta-binomial with trials and both shapes near 1e5, where the
//! value is within 2e-13.
//!
//! # Arguments and broadcasting
//!
//! Every argument of a log density can be one value or many: `R`, `f64`,
//! `&[R]`, `&[f64]`, `&Vec<_>`, `Vec<_>` or `&[_; N]` (see [`Arg`]); a
//! discrete distribution's counts can also be integers (see [`Counts`]). All
//! the arguments with more than one element must have the same length `n`,
//! and a single value (or a slice of length 1) is used for every element.
//! The result is the sum of the `n` elementwise log densities, recorded as
//! one tape node whose parents are the differentiable arguments, with the
//! partial derivatives computed analytically. `Normal::lpdf(&y, mu, sigma)`
//! over 10,000 observations is one node with two parents.
//!
//! Arguments whose lengths disagree (other than 1) are a programming error
//! and panic with the distribution's name and the lengths, as
//! [`crate::ad::dot`] does for slices of different lengths: a log density
//! returns a value, not a `Result`, and there is no sensible value to
//! return. An empty argument makes `n` zero and the result 0 when every
//! other argument is a single value; next to an argument with two or more
//! elements it is a length mismatch like any other and panics.
//!
//! # Values outside the support or the parameter space
//!
//! - A variate outside the support gives a log density of `-inf` (and
//!   `lcdf` and `lccdf` the limiting values `-inf` or `0`).
//! - A parameter outside its domain (a scale that is zero, negative or not
//!   finite; a probability outside `[0, 1]`) gives NaN.
//!
//! Both are rejected the same way by the sampler: a NaN or `-inf` log
//! density is a point outside the support (see [`crate::target`]). The
//! difference is for you, reading values: NaN means the parameters were
//! invalid. Where the value is not finite, the partial derivatives recorded
//! are 0.
//!
//! # Gradients
//!
//! Partials are recorded for every argument passed as `R` or `&[R]`,
//! including the variate (so a latent variable can be the variate, as in
//! `Normal::lpdf(theta, mu, tau)`). Arguments passed as `f64` record
//! nothing, and partials that only they would need are not computed.
//!
//! On the value-only path (`R = f64`) the partials are still computed and
//! then dropped, so a value costs about as much as a value and gradient.
//!
//! # Sampling
//!
//! `sample` takes `f64` parameters and any [`rand::Rng`] (the crate seeds
//! [`rand_chacha::ChaCha8Rng`]) and returns `Err` for invalid parameters.
//! With a portable generator such as `ChaCha8Rng`, a given seed gives the
//! same draws on every run and platform. `rand::rngs::SmallRng` is not
//! portable: it is a different generator on 32-bit and 64-bit targets.
//!
//! ```
//! use rand::SeedableRng;
//! use rand_chacha::ChaCha8Rng;
//! use rustmc_core::modeling::dist::Normal;
//!
//! let mut rng = ChaCha8Rng::seed_from_u64(7);
//! let draw = Normal::sample(1.0, 2.0, &mut rng).unwrap();
//! let again = Normal::sample(1.0, 2.0, &mut ChaCha8Rng::seed_from_u64(7)).unwrap();
//! assert_eq!(draw, again);
//! assert!(Normal::sample(1.0, -2.0, &mut rng).is_err());
//! ```

mod arg;
mod continuous;
mod discrete;
mod positive;
pub(crate) mod special;

pub use arg::{Arg, Const, Counts, Same};
pub use continuous::*;
pub use discrete::*;
pub use positive::*;

#[doc(hidden)]
pub use arg::Operand;

use crate::ad::Real;

/// `ln(2π) / 2`.
pub(crate) const HALF_LN_TAU: f64 = 0.918_938_533_204_672_8;

/// Whether `x` is a usable scale or shape: finite and positive.
#[inline]
pub(crate) fn positive(x: f64) -> bool {
    x > 0.0 && x.is_finite()
}

/// The elementwise result for invalid parameters.
#[inline]
pub(crate) fn invalid<const K: usize>() -> (f64, [f64; K]) {
    (f64::NAN, [0.0; K])
}

/// The elementwise result outside the support.
#[inline]
pub(crate) fn outside<const K: usize>() -> (f64, [f64; K]) {
    (f64::NEG_INFINITY, [0.0; K])
}

/// A result whose value is `value` and whose partials are all 0 (a limit
/// such as `lcdf` at `+inf`).
#[inline]
pub(crate) fn flat<const K: usize>(value: f64) -> (f64, [f64; K]) {
    (value, [0.0; K])
}

/// Where the partials of one argument go.
enum Slot<'a, R> {
    /// Constant: nothing recorded.
    None,
    /// One differentiable input broadcast to every element: its partial is
    /// the sum over elements.
    Scalar(R, f64),
    /// One differentiable input per element.
    Vector(&'a [R], Vec<f64>),
}

/// The common length of the arguments, panicking if two lengths other than
/// 1 disagree.
fn broadcast_length(name: &str, lengths: &[Option<usize>]) -> usize {
    let mut n: Option<usize> = None;
    for (j, len) in lengths.iter().enumerate() {
        match (*len, n) {
            (None | Some(1), _) => {}
            (Some(len), None) => n = Some(len),
            (Some(len), Some(m)) => assert!(
                len == m,
                "{name}: argument {j} has {len} elements, but an earlier argument has {m}; \
                 every argument must have the same length or a single element"
            ),
        }
    }
    n.unwrap_or(1)
}

/// The engine behind every log density here: sum `f` over the broadcast
/// elements and record the sum as one node.
///
/// `f` gets each element's counts and real arguments as `f64`, and which of
/// the real arguments are differentiable, and returns the element's value
/// and its partials with respect to each real argument (any value where the
/// argument is not differentiable). The partials of an element whose value
/// is not finite are not used.
pub(crate) fn reduce<R: Real, const K: usize, const C: usize>(
    name: &str,
    ops: [Operand<'_, R>; K],
    counts: [&dyn Counts; C],
    mut f: impl FnMut([f64; C], [f64; K], [bool; K]) -> (f64, [f64; K]),
) -> R {
    let mut lengths = [None; 8];
    assert!(K + C <= lengths.len());
    for (j, c) in counts.iter().enumerate() {
        lengths[j] = c.count_len();
    }
    for (j, op) in ops.iter().enumerate() {
        lengths[C + j] = op.len();
    }
    let n = broadcast_length(name, &lengths[..K + C]);

    // A slice of one element is a scalar.
    let ops: [Operand<'_, R>; K] = ops.map(|op| match op {
        Operand::Values(v) if v.len() == 1 => Operand::Scalar(v[0], None),
        Operand::Inputs(v) if v.len() == 1 => Operand::Scalar(v[0].value(), Some(v[0])),
        other => other,
    });
    let want: [bool; K] =
        std::array::from_fn(|j| matches!(ops[j], Operand::Scalar(_, Some(_)) | Operand::Inputs(_)));
    let mut slots: [Slot<'_, R>; K] = std::array::from_fn(|j| match ops[j] {
        Operand::Scalar(_, Some(input)) => Slot::Scalar(input, 0.0),
        Operand::Inputs(inputs) => Slot::Vector(inputs, vec![0.0; n]),
        _ => Slot::None,
    });
    let count_is_scalar: [bool; C] = std::array::from_fn(|j| counts[j].count_len() != Some(n));
    let scalar_counts: [f64; C] = std::array::from_fn(|j| {
        if count_is_scalar[j] {
            counts[j].count(0)
        } else {
            0.0
        }
    });

    let mut total = 0.0;
    for i in 0..n {
        let c: [f64; C] = std::array::from_fn(|j| {
            if count_is_scalar[j] {
                scalar_counts[j]
            } else {
                counts[j].count(i)
            }
        });
        let v: [f64; K] = std::array::from_fn(|j| match ops[j] {
            Operand::Scalar(value, _) => value,
            Operand::Values(values) => values[i],
            Operand::Inputs(inputs) => inputs[i].value(),
        });
        let (value, partials) = f(c, v, want);
        total += value;
        if value.is_finite() {
            for (slot, partial) in slots.iter_mut().zip(partials) {
                match slot {
                    Slot::None => {}
                    Slot::Scalar(_, sum) => *sum += partial,
                    Slot::Vector(_, each) => each[i] = partial,
                }
            }
        }
    }
    if !total.is_finite() {
        return R::from_f64(total);
    }
    R::from_parts_iter(
        total,
        slots.iter().flat_map(|slot| {
            let (scalar, vector) = match slot {
                Slot::None => (None, None),
                Slot::Scalar(input, partial) => (Some((*input, *partial)), None),
                Slot::Vector(inputs, partials) => (
                    None,
                    Some(inputs.iter().copied().zip(partials.iter().copied())),
                ),
            };
            scalar.into_iter().chain(vector.into_iter().flatten())
        }),
    )
}

/// Declares a vectorized log density: real arguments `name: Type / Marker`,
/// after any counts `name: Type`.
macro_rules! vectorized {
    (
        $(#[$meta:meta])*
        fn $fn_name:ident($($arg:ident: $T:ident / $M:ident),+) $body:block
    ) => {
        $(#[$meta])*
        pub fn $fn_name<R: Real, $($T: Arg<R, $M>, $M),+>($($arg: $T),+) -> R $body
    };
    (
        $(#[$meta:meta])*
        fn $fn_name:ident($($count:ident: $CT:ident),+; $($arg:ident: $T:ident / $M:ident),+) $body:block
    ) => {
        $(#[$meta])*
        pub fn $fn_name<R: Real, $($CT: Counts,)+ $($T: Arg<R, $M>, $M),+>(
            $($count: $CT,)+ $($arg: $T),+
        ) -> R $body
    };
}
pub(crate) use vectorized;

/// `Err` naming the sampler and the requirement when `ok` is false.
pub(crate) fn require(ok: bool, sampler: &str, requirement: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(format!("{sampler}: {requirement}"))
    }
}

#[cfg(test)]
mod tests;
