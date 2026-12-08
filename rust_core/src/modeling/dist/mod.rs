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
//! | [`StudentT`] | `nu`, `mu`, `sigma` | yes | yes |
//! | [`Cauchy`] | `mu`, `sigma` | yes | yes |
//! | [`Laplace`] | `mu`, scale `b` | yes | yes |
//! | [`Logistic`] | `mu`, scale `s` | yes | yes |
//! | [`Gumbel`] | `mu`, scale `beta` | yes | yes |
//! | [`SkewNormal`] | `xi`, `omega`, shape `alpha` | yes | no (needs Owen's T) |
//! | [`HalfNormal`] | `sigma` | yes | yes |
//! | [`HalfCauchy`] | `sigma` | yes | yes |
//! | [`HalfStudentT`] | `nu`, `sigma` | yes | yes |
//! | [`Exponential`] | rate `lambda` | yes | yes |
//! | [`Gamma`] | shape `alpha`, rate `beta` | yes | yes |
//! | [`InverseGamma`] | shape `alpha`, scale `beta` | yes | yes |
//! | [`Weibull`] | shape `alpha`, scale `sigma` | yes | yes |
//! | [`LogNormal`] | `mu`, `sigma` of the log | yes | yes |
//! | [`Beta`] | shapes `alpha`, `beta` | yes | yes |
//! | [`Uniform`] | `lower`, `upper` | yes | yes |
//!
//! | Discrete | Parameters | `lpmf` | `lcdf`, `lccdf` |
//! |---|---|---|---|
//! | [`Bernoulli`] | probability `p` | yes | yes |
//! | [`BernoulliLogit`] | log odds `eta` | yes | yes |
//! | [`Binomial`] | trials `n` (counts), `p` | yes | yes |
//! | [`BinomialLogit`] | trials `n` (counts), `eta` | yes | yes |
//! | [`Poisson`] | rate `lambda` | yes | yes |
//! | [`PoissonLog`] | log rate `eta` | yes | yes |
//! | [`NegativeBinomial`] | mean `mu`, size `phi` | yes | yes |
//! | [`BetaBinomial`] | trials `n` (counts), `alpha`, `beta` | yes | no (needs a 3F2 sum) |
//! | [`Geometric`] | `p` (failures before a success) | yes | yes |
//!
//! Every one has `sample`. The distribution functions of the Student's t,
//! gamma, inverse-gamma, beta, binomial, Poisson and negative binomial
//! distributions are regularized incomplete gamma or beta functions, with
//! partials with respect to every real parameter, shapes included (see
//! "Incomplete gamma and beta functions" below). The skew normal's needs
//! Owen's T function and the beta-binomial's a generalized hypergeometric
//! sum, which this module does not have.
//!
//! # Accuracy
//!
//! Values are checked against mpmath at 60 digits, at typical points and in
//! the tails (`ln Φ` at -40, Cauchy at ±1e200, gamma and beta shapes of
//! 1e6, scales of 1e-10 and 1e10). The log densities are within 1e-14 of it
//! (relative where the value exceeds 1 in magnitude, absolute below, which
//! is the relative error of the density itself), and most within 3e-16.
//! The log distribution functions are within 1e-14 relative, apart from
//! those built on incomplete gamma and beta functions (see below). The exceptions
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
//! # Incomplete gamma and beta functions
//!
//! The distribution functions of the Student's t, half Student's t,
//! gamma, inverse-gamma, beta, binomial, Poisson and negative binomial
//! distributions are regularized incomplete gamma functions `P(a, x)`,
//! `Q(a, x)` or incomplete beta functions `I_x(a, b)`:
//!
//! - Values: the series and continued fractions of Numerical Recipes
//!   (3rd ed., sections 6.2 and 6.4) in its regions, evaluated by the
//!   modified Lentz method, with the prefactors `x^a e^-x / Γ(a + 1)` and
//!   `x^a (1 - x)^b / B(a, b)` in Loader's saddle-point form (as R's
//!   `dpois_raw` and `dbinom_raw`), all on the log scale. The tail the
//!   expansion gives keeps its relative precision however small it is, and
//!   the other is `ln_1p` of minus it; outside small shapes (below) the
//!   direct tail is the smaller one.
//! - Shape derivatives: forward mode through the same series and continued
//!   fractions, after Boik and Robison-Cox, "Derivatives of the incomplete
//!   beta function", Journal of Statistical Software 3(1), 1998. The
//!   iteration stops only when the value and the derivatives have both
//!   converged. These are exact derivatives of the truncated expansions,
//!   not finite differences.
//! - Student's t beyond `t^2 = nu e^640`, where `nu / (nu + t^2)` underflows:
//!   the leading term of the tail, `(nu / t^2)^(nu/2) / ((nu/2) B(nu/2,
//!   1/2))`. The terms it drops change the logarithm by a relative amount
//!   of order `nu / t^2`, below `e^-640` there.
//!
//! Measured against mpmath at 60 digits (shape derivatives against
//! mpmath's numerical derivatives at 60 digits), the worst relative errors
//! of the log tails are:
//!
//! | Distribution | `lcdf` | `lccdf` |
//! |---|---|---|
//! | [`StudentT`] | 6.3e-11 (`nu = 1e6`) | 1.6e-11 (`nu = 1e6`) |
//! | [`HalfStudentT`] | 9.7e-15 | 1.3e-14 |
//! | [`Gamma`] | 1.3e-11 (`alpha = 1e-3`) | 1.7e-12 (`alpha = 1e-3`) |
//! | [`InverseGamma`] | 9.0e-14 | 1.1e-13 |
//! | [`Beta`] | 3.5e-13 (shapes 1e6) | 2.9e-13 (shapes 1e6) |
//! | [`Binomial`], [`BinomialLogit`] | 3.1e-14 | 3.1e-14 |
//! | [`Poisson`], [`PoissonLog`] | 4.6e-14 | 4.6e-14 |
//! | [`NegativeBinomial`] | 1.1e-12 (`phi = 1e-3`) | 2.1e-13 (`phi = 1e-3`) |
//!
//! The test points run from shapes of 1e-3 to 1e6 (sizes to 1e8, trials and
//! counts to 1e6) and into tails below 1e-300.
//!
//! The partials are compared by their effect on the value: the error of
//! each partial times the size of its argument (`max(|x|, 1)`), relative to
//! the largest such product at that point. They are within 1e-12 except at
//! the ends of the shape range: 1.3e-11 for the gamma `lccdf` at
//! `alpha = 1e-3`, 6.2e-11 for the Student's t at `nu = 1e6`, 1.8e-11 for
//! the half Student's t at `nu = 1e5` and 4.4e-10 for the negative binomial
//! at `phi = 1e8`. A partial that is tiny next to the others can be off by
//! more relative to itself: the Student's t `nu` partial at `nu = 1e6`
//! (1.4e-13) by 4.9e-5 of its value, the negative binomial `phi` partial
//! at `phi = 1e6` (4e-15) by 0.11.
//!
//! The precision is lower at the two ends of the shape range, and these
//! limits are known and not fixed here:
//!
//! - Shapes below 1: a shape this small puts nearly all the mass on one
//!   side, so the tail the series or continued fraction gives is near 1
//!   and the other tail, its complement, keeps only an absolute error of
//!   about 1e-14. The gamma `lcdf` at `a = 1e-3`, `x = 0.5` is within
//!   1.3e-11 (in the tables). Below that, measured separately against
//!   mpmath and against `I_x(a, 1) = x^a` (not in the test tables), the
//!   relative error of the log of the small tail grows as the shape
//!   shrinks: for `Q(a, 0.5)`, 2.8e-10 at `a = 1e-6`, 2.5e-8 at 1e-8,
//!   3.7e-6 at 1e-10 and 3e-4 at 1e-12, and at 1e-16 the value is off by
//!   a factor of about 70; for the upper tail of `I_0.2(a, 1)`, 1.8e-10 at
//!   `a = 1e-6`, 1.3e-6 at 1e-10 and 1.6e-4 at 1e-12. The shape partials
//!   degrade the same way. The negative binomial with a size this small
//!   and the Student's t with `nu` this small use the same functions.
//!   TOMS 708 (Didonato and Morris) has the special forms that avoid this.
//! - Shapes near 1e6 and above: the continued fractions take more steps
//!   (26 at a shape of 1e2, 526 at 1e6, 10,696 at 1e10 for the beta
//!   function at its mean) and their rounding accumulates, and with one
//!   shape much larger than the other and the variable near 1 the Lentz
//!   steps cancel, losing digits in proportion to the shape. The exact
//!   identity `I_{1/2}(a, a) = 1/2` holds to 1.3e-15 at `a = 1e2`, 3.6e-14
//!   up to 1e6, 6.9e-13 at 1e7 and 1.3e-11 from 1e8 to 1e10, and the Student's t `lcdf` at `nu = 1e6` is within
//!   6.3e-11. Temme's uniform asymptotic expansions are the usual remedy.
//! - The negative binomial size partial near the Poisson limit is a small
//!   difference of larger terms (the numbers above).
//!
//! Timings near the mean, measured while other work ran on the machine (so
//! contended, upper bounds): gamma 0.016 ms at a shape of 1e6, 0.14 ms at
//! 1e8 and 1.4 ms at 1e10; beta 0.006 ms, 0.027 ms and 0.12 ms at the same
//! shapes; the Student's t and negative binomial at `nu` and `phi` of 1e8
//! and 1e12 under 0.001 ms. Past a million steps (not reached in those
//! measurements) the result is NaN.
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
mod incomplete;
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
