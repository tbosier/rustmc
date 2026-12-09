//! The [`Real`] trait and its value-only implementation for `f64`.

use crate::numerics;
use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A scalar a log density can be written over: `f64` for plain values, or
/// [`Var`](super::Var) to record the computation on a [`Tape`](super::Tape)
/// and get its gradient.
///
/// Write a model once, generic over `R: Real`, and evaluate it either way:
///
/// ```
/// use rustmc_core::ad::Real;
///
/// fn log_density<R: Real>(theta: &[R]) -> R {
///     let (mu, log_sigma) = (theta[0], theta[1]);
///     let z = (mu - 1.0) / log_sigma.exp();
///     z * z * -0.5 - log_sigma
/// }
///
/// let value: f64 = log_density(&[1.5, 0.0]);
/// assert!((value + 0.125).abs() < 1e-15);
/// ```
///
/// Arithmetic works between two `R` values and between an `R` and an `f64`.
/// In code generic over `R`, put the `f64` on the right (`z * -0.5`, not
/// `-0.5 * z`): Rust cannot carry a bound such as `f64: Mul<R>` from this
/// trait to the functions that use it, so `-0.5 * z` does not compile there
/// without adding `where f64: Mul<R, Output = R>` to every such function.
/// With a concrete type (`f64` or `Var`) both orders work.
///
/// Comparisons (`<`, `==`, ...) compare values, against another `R` or an
/// `f64`, and are not recorded: a branch on a value picks which expression
/// is differentiated, as it would in hand-written code.
///
/// Every method is differentiable where the function is. At a kink (`abs` at
/// 0, `max` and `min` at a tie) the derivative is a choice: 0 for `abs` (a
/// subgradient, between the one-sided slopes -1 and 1), and for `Var` the
/// first argument's for `max` and `min`.
pub trait Real:
    Copy
    + Clone
    + Debug
    + PartialEq
    + PartialOrd
    + PartialEq<f64>
    + PartialOrd<f64>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + AddAssign<f64>
    + SubAssign<f64>
    + MulAssign<f64>
    + DivAssign<f64>
{
    /// A constant. On a tape it records nothing and has a zero gradient.
    fn from_f64(value: f64) -> Self;

    /// The value, without its derivative information.
    fn value(self) -> f64;

    /// A value computed outside the tape, with its partial derivatives.
    ///
    /// The result's value is `value`, and its derivative with respect to
    /// `inputs[i]` is `partials[i]`. This is how a whole vectorized term
    /// becomes one node: compute the value and the partials with plain `f64`
    /// arithmetic, then record a single node whose parents are the inputs.
    /// A normal likelihood over 10,000 observations with a scalar mean and
    /// scale is one node with two parents, not 10,000 nodes.
    ///
    /// The same input may appear more than once; its partials add. Constant
    /// inputs are skipped. For `f64` this returns `value` and reads nothing
    /// else.
    ///
    /// # Panics
    ///
    /// If `inputs` and `partials` differ in length, or (for `Var`) the
    /// inputs come from different tapes.
    fn from_parts(value: f64, inputs: &[Self], partials: &[f64]) -> Self;

    /// [`from_parts`](Self::from_parts) with the inputs and partials given as
    /// pairs from an iterator, so no buffer has to be built for them.
    ///
    /// For `f64` the iterator is dropped without being consumed, so partials
    /// computed lazily inside it (in a `map`) cost nothing on the value-only
    /// path. For `Var` it is consumed while the tape is borrowed, so the
    /// iterator must not itself record anything on the tape: computing a
    /// partial from `x.value()` is fine, calling `x.exp()` inside it panics.
    /// (The pairs up to and including the first one on a tape are read before
    /// the borrow, so recording while producing those happens to work; do
    /// not rely on it.)
    ///
    /// The provided implementation collects the pairs and calls
    /// [`from_parts`](Self::from_parts), so another `Real` type needs only
    /// that; `f64` and `Var` override it to avoid the buffers.
    fn from_parts_iter<I>(value: f64, parts: I) -> Self
    where
        I: IntoIterator<Item = (Self, f64)>,
    {
        let (inputs, partials): (Vec<Self>, Vec<f64>) = parts.into_iter().unzip();
        Self::from_parts(value, &inputs, &partials)
    }

    /// `e^x`.
    fn exp(self) -> Self;
    /// The natural logarithm. NaN below 0, `-inf` at 0.
    fn ln(self) -> Self;
    /// `ln(1 + x)`, accurate near 0.
    fn ln_1p(self) -> Self;
    /// `e^x - 1`, accurate near 0.
    fn exp_m1(self) -> Self;
    /// The square root. Its derivative is infinite at 0.
    fn sqrt(self) -> Self;
    /// `|x|`, with derivative 0 at 0.
    fn abs(self) -> Self;
    /// `x^y`, differentiable in both. A negative base has a derivative with
    /// respect to the exponent only where `ln(x)` exists, so raise a negative
    /// base to a constant exponent (`x.powf(R::from_f64(3.0))`) or use
    /// [`powi`](Self::powi).
    fn powf(self, exponent: Self) -> Self;
    /// `x^n` for an integer `n`.
    fn powi(self, n: i32) -> Self;
    /// The sine.
    fn sin(self) -> Self;
    /// The cosine.
    fn cos(self) -> Self;
    /// The hyperbolic tangent. Its derivative stays representable after the
    /// value rounds to ±1 (out to |x| = 373).
    fn tanh(self) -> Self;
    /// The logistic function `1 / (1 + e^-x)`, without overflow.
    fn sigmoid(self) -> Self;
    /// `ln(sigmoid(x)) = -softplus(-x)`, accurate in both tails.
    fn log_sigmoid(self) -> Self;
    /// `ln(1 + e^x)`, without overflow; its derivative is `sigmoid(x)`.
    fn softplus(self) -> Self;
    /// `ln Γ(x)` for `x > 0`; `+inf` at and below 0.
    ///
    /// The value is the crate's Lanczos approximation, within 4e-13 of
    /// mpmath at the points the tests check (relative where the value
    /// exceeds 1, absolute below). The derivative is
    /// [`digamma`](Self::digamma), which is less accurate than that.
    fn ln_gamma(self) -> Self;
    /// The digamma function ψ(x) = d/dx ln Γ(x), with derivative the trigamma
    /// function. NaN at the poles 0, -1, -2, ...
    ///
    /// The value is the crate's existing series, off by up to about 2.4e-10
    /// absolute below x = 8. That error changes with the number of
    /// recurrence steps, so the value jumps by about 1.5e-10 at each integer
    /// from 1 to 8. The derivative, trigamma, is within 3e-15 relative of mpmath
    /// at the points the tests check.
    fn digamma(self) -> Self;
    /// The error function.
    fn erf(self) -> Self;
    /// The complementary error function `1 - erf(x)`, accurate in the upper
    /// tail where `1 - erf(x)` would round to 0.
    fn erfc(self) -> Self;
    /// The standard normal distribution function Φ(x).
    fn std_normal_cdf(self) -> Self;
    /// `ln Φ(x)`, finite far into the lower tail (about -804.6 at x = -40)
    /// with derivative tending to `-x` there.
    fn std_normal_log_cdf(self) -> Self;
    /// `ln(sum(exp(x)))`, shifted by the maximum so it does not overflow,
    /// with the smaller terms summed with compensation and added to the count
    /// of entries tied at the maximum, so tiny terms are kept (`[0, -40]`
    /// gives 4.2e-18, not 0) even when there are many of them. With `k > 1`
    /// tied maxima the value carries the rounding of `ln k`, half an ulp of
    /// it, so raising an entry until it ties the maximum can lower the result
    /// by an ulp (`[-1e-18, 0, -1]` gives 0.8619948040582511, `[0, 0, -1]`
    /// 0.861994804058251). A term below about `exp(-745)` of the maximum
    /// underflows and is dropped, which only matters for a result below about
    /// `n * 2e-308` with `n` such terms. Its gradient is the softmax weights.
    ///
    /// At the infinities the weights have no single limit, so these are
    /// conventions: with every entry `-inf` the value is `-inf` and the
    /// weights are equal (slope 1 for one entry, where this is the
    /// identity); with any entry `+inf` the value is `+inf` and the weight is
    /// shared equally among the infinite entries. An empty slice gives `-inf`
    /// and records nothing.
    fn log_sum_exp(xs: &[Self]) -> Self;
    /// The larger value. A NaN argument loses, as with [`f64::max`]. For
    /// `Var`, a tie returns `self`, so the derivative is `self`'s.
    fn max(self, other: Self) -> Self;
    /// The smaller value. A NaN argument loses, as with [`f64::min`]. For
    /// `Var`, a tie returns `self`, so the derivative is `self`'s.
    fn min(self, other: Self) -> Self;
}

/// The value-only path: no tape, no allocation.
impl Real for f64 {
    #[inline]
    fn from_f64(value: f64) -> Self {
        value
    }
    #[inline]
    fn value(self) -> f64 {
        self
    }
    #[inline]
    fn from_parts(value: f64, inputs: &[Self], partials: &[f64]) -> Self {
        assert_eq!(
            inputs.len(),
            partials.len(),
            "from_parts needs one partial per input"
        );
        value
    }
    #[inline]
    fn from_parts_iter<I>(value: f64, _parts: I) -> Self
    where
        I: IntoIterator<Item = (Self, f64)>,
    {
        value
    }
    #[inline]
    fn exp(self) -> Self {
        f64::exp(self)
    }
    #[inline]
    fn ln(self) -> Self {
        f64::ln(self)
    }
    #[inline]
    fn ln_1p(self) -> Self {
        f64::ln_1p(self)
    }
    #[inline]
    fn exp_m1(self) -> Self {
        f64::exp_m1(self)
    }
    #[inline]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline]
    fn abs(self) -> Self {
        f64::abs(self)
    }
    #[inline]
    fn powf(self, exponent: Self) -> Self {
        f64::powf(self, exponent)
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        f64::powi(self, n)
    }
    #[inline]
    fn sin(self) -> Self {
        f64::sin(self)
    }
    #[inline]
    fn cos(self) -> Self {
        f64::cos(self)
    }
    #[inline]
    fn tanh(self) -> Self {
        f64::tanh(self)
    }
    #[inline]
    fn sigmoid(self) -> Self {
        numerics::stable_sigmoid(self)
    }
    #[inline]
    fn log_sigmoid(self) -> Self {
        -numerics::softplus(-self)
    }
    #[inline]
    fn softplus(self) -> Self {
        numerics::softplus(self)
    }
    #[inline]
    fn ln_gamma(self) -> Self {
        numerics::ln_gamma(self)
    }
    #[inline]
    fn digamma(self) -> Self {
        numerics::digamma(self)
    }
    #[inline]
    fn erf(self) -> Self {
        numerics::erf(self)
    }
    #[inline]
    fn erfc(self) -> Self {
        numerics::erfc(self)
    }
    #[inline]
    fn std_normal_cdf(self) -> Self {
        numerics::std_normal_cdf(self)
    }
    #[inline]
    fn std_normal_log_cdf(self) -> Self {
        numerics::std_normal_log_cdf(self)
    }
    #[inline]
    fn log_sum_exp(xs: &[Self]) -> Self {
        numerics::log_sum_exp_parts(xs.iter().copied()).0
    }
    #[inline]
    fn max(self, other: Self) -> Self {
        f64::max(self, other)
    }
    #[inline]
    fn min(self, other: Self) -> Self {
        f64::min(self, other)
    }
}
