//! Continuous distributions on the positive half-line and on intervals.

use super::incomplete::{beta_tails, gamma_tails};
use super::special::{
    digamma, ln_beta, ln_binomial_split, ln_gamma_1p, ln_poisson_raw, log1m_exp_neg,
    log1m_exp_neg_slope,
};
use super::{flat, invalid, outside, positive, reduce, require, vectorized, Arg, HALF_LN_TAU};
use crate::ad::Real;
use crate::numerics::{std_normal_log_cdf, std_normal_log_cdf_derivative};
use rand::distributions::Open01;
use rand::Rng;
use rand_distr::{Distribution, Exp1, StandardNormal};

/// `ln P(alpha, z)` for a `z = e^log_z` below the smallest normal number,
/// where `z` itself has underflowed or kept only a few bits: the leading
/// term `alpha ln z - ln Γ(alpha + 1)`, exact to a relative `O(z)`. Returns
/// the value and its derivatives with respect to `ln z` and `alpha`.
fn gamma_lower_tiny(alpha: f64, log_z: f64) -> (f64, f64, f64) {
    (
        alpha * log_z - ln_gamma_1p(alpha),
        alpha,
        log_z - digamma(alpha + 1.0),
    )
}

/// `ln Q(alpha, z) = ln(1 - P)` for the same tiny `z`. `P` is not small
/// there unless `alpha` is not small too: `z^alpha` is 0.49 at `z = 1e-310`
/// and `alpha = 1e-3`. Returns the value, its derivatives with respect to
/// two arguments of which `ln z` is `ln u_i + const` or `const - ln u_i`
/// (`sign_i` and `ln u_i` given), and its derivative with respect to
/// `alpha`, each formed on the log scale: `P` can underflow where its
/// derivatives do not (`d/dx (-beta x) = -beta` at `beta x = 1e-400`).
fn gamma_upper_tiny(alpha: f64, log_z: f64, args: [(f64, f64); 2]) -> (f64, [f64; 2], f64) {
    let (log_p, _, da) = gamma_lower_tiny(alpha, log_z);
    // ln Q = ln(1 - e^log_p), and d ln Q = -(P / Q) d ln P.
    let log_q = log1m_exp_neg(-log_p);
    let log_ratio = log_p - log_q;
    let d = args.map(|(sign, log_u)| -sign * (log_ratio + alpha.ln() - log_u).exp());
    let dalpha = -da.signum() * (log_ratio + da.abs().ln()).exp();
    (log_q, d, dalpha)
}

/// The value of a density `x^(shape - 1) ...` at `x = 0`: infinite below
/// shape 1, `at_one` (a value and its partials) at shape 1, zero above. At
/// shape 1 the partial with respect to the shape does not exist (the value
/// jumps from `+inf` to `-inf` across it), and the callers give it as NaN.
fn at_zero<const K: usize>(shape: f64, at_one: (f64, [f64; K])) -> (f64, [f64; K]) {
    if shape < 1.0 {
        flat(f64::INFINITY)
    } else if shape == 1.0 {
        at_one
    } else {
        outside()
    }
}

/// The exponential distribution with rate `lambda` (mean `1 / lambda`).
#[derive(Debug, Clone, Copy)]
pub struct Exponential;

impl Exponential {
    vectorized! {
        /// `ln(lambda) - lambda x` for `x >= 0`, summed over the broadcast
        /// elements; `-inf` for negative `x`.
        fn lpdf(x: X / MX, lambda: L / ML) {
            reduce("Exponential::lpdf", [x.operand(), lambda.operand()], [],
                |[], [x, lambda], _| {
                    if !positive(lambda) {
                        return invalid();
                    }
                    if x < 0.0 {
                        return outside();
                    }
                    (lambda.ln() - lambda * x, [-lambda, 1.0 / lambda - x])
                })
        }
    }

    vectorized! {
        /// `ln(1 - exp(-lambda x))`, summed over the broadcast elements.
        fn lcdf(x: X / MX, lambda: L / ML) {
            reduce("Exponential::lcdf", [x.operand(), lambda.operand()], [],
                |[], [x, lambda], _| {
                    if !positive(lambda) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return outside();
                    }
                    let u = lambda * x;
                    if u == f64::INFINITY {
                        return flat(0.0);
                    }
                    let h = log1m_exp_neg_slope(u);
                    (log1m_exp_neg(u), [h * lambda, h * x])
                })
        }
    }

    vectorized! {
        /// `-lambda x` for `x >= 0` (and 0 below), summed over the broadcast
        /// elements. The log survival function, for right-censored data.
        fn lccdf(x: X / MX, lambda: L / ML) {
            reduce("Exponential::lccdf", [x.operand(), lambda.operand()], [],
                |[], [x, lambda], _| {
                    if !positive(lambda) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return flat(0.0);
                    }
                    (-lambda * x, [-lambda, -x])
                })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(lambda: f64, rng: &mut G) -> Result<f64, String> {
        require(
            positive(lambda),
            "Exponential::sample",
            "lambda must be finite and positive",
        )?;
        let e: f64 = Exp1.sample(rng);
        Ok(e / lambda)
    }
}

/// `ln Gamma(x | alpha, rate beta)` for `x > 0`, in Loader's saddle-point
/// form as R's `dgamma` computes it, which keeps its precision at large
/// shapes where `alpha ln(beta x)` and `beta x` nearly cancel.
fn gamma_log_density(x: f64, alpha: f64, beta: f64) -> f64 {
    let y = beta * x;
    if alpha < 1.0 {
        let ratio = alpha / x;
        let log_ratio = if ratio.is_finite() {
            ratio.ln()
        } else {
            alpha.ln() - x.ln()
        };
        ln_poisson_raw(alpha, y) + log_ratio
    } else {
        ln_poisson_raw(alpha - 1.0, y) + beta.ln()
    }
}

/// The gamma distribution with shape `alpha` and rate `beta` (mean
/// `alpha / beta`).
#[derive(Debug, Clone, Copy)]
pub struct Gamma;

impl Gamma {
    vectorized! {
        /// `ln Gamma(x | alpha, beta)`, summed over the broadcast elements;
        /// `-inf` for negative `x`. At `x = 0` the density is infinite for
        /// `alpha < 1`, `beta` for `alpha = 1` and 0 above.
        fn lpdf(x: X / MX, alpha: A / MA, beta: B / MB) {
            reduce("Gamma::lpdf", [x.operand(), alpha.operand(), beta.operand()], [],
                |[], [x, alpha, beta], [_, want_alpha, _]| {
                    if !positive(alpha) || !positive(beta) {
                        return invalid();
                    }
                    if x < 0.0 || x == f64::INFINITY {
                        return outside();
                    }
                    if x == 0.0 {
                        return at_zero(alpha, (beta.ln(), [-beta, f64::NAN, 1.0 / beta]));
                    }
                    let dalpha = if want_alpha {
                        beta.ln() - digamma(alpha) + x.ln()
                    } else {
                        0.0
                    };
                    (
                        gamma_log_density(x, alpha, beta),
                        [(alpha - 1.0) / x - beta, dalpha, alpha / beta - x],
                    )
                })
        }
    }

    vectorized! {
        /// `ln P(X <= x)`, the regularized lower incomplete gamma function
        /// `P(alpha, beta x)` on the log scale, summed over the broadcast
        /// elements. Its partial with respect to `alpha` differentiates the
        /// series or continued fraction (see the module docs on accuracy).
        fn lcdf(x: X / MX, alpha: A / MA, beta: B / MB) {
            reduce("Gamma::lcdf", [x.operand(), alpha.operand(), beta.operand()], [],
                |[], [x, alpha, beta], [_, want_alpha, _]| {
                    if !positive(alpha) || !positive(beta) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return outside();
                    }
                    if x == f64::INFINITY {
                        return flat(0.0);
                    }
                    let z = beta * x;
                    if z < f64::MIN_POSITIVE {
                        let (value, d_log_z, da) = gamma_lower_tiny(alpha, beta.ln() + x.ln());
                        return (value, [d_log_z / x, da, d_log_z / beta]);
                    }
                    let (tails, [slope, _]) = gamma_tails(alpha, z, want_alpha);
                    // d ln P / d ln z = e^slope, and ln z = ln beta + ln x.
                    let da = tails.d_lower[1];
                    let d = |u: f64| (slope - u.ln()).exp();
                    (tails.log_lower, [d(x), da, d(beta)])
                })
        }
    }

    vectorized! {
        /// `ln P(X > x)`, the regularized upper incomplete gamma function
        /// `Q(alpha, beta x)` on the log scale, summed over the broadcast
        /// elements.
        fn lccdf(x: X / MX, alpha: A / MA, beta: B / MB) {
            reduce("Gamma::lccdf", [x.operand(), alpha.operand(), beta.operand()], [],
                |[], [x, alpha, beta], [_, want_alpha, _]| {
                    if !positive(alpha) || !positive(beta) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return flat(0.0);
                    }
                    if x == f64::INFINITY {
                        return outside();
                    }
                    let z = beta * x;
                    if z < f64::MIN_POSITIVE {
                        let (value, [dx, dbeta], da) = gamma_upper_tiny(
                            alpha,
                            beta.ln() + x.ln(),
                            [(1.0, x.ln()), (1.0, beta.ln())],
                        );
                        return (value, [dx, da, dbeta]);
                    }
                    let (tails, [_, slope]) = gamma_tails(alpha, z, want_alpha);
                    // d ln Q / d ln z = -e^slope, and ln z = ln beta + ln x.
                    let da = tails.d_upper[1];
                    let d = |u: f64| -(slope - u.ln()).exp();
                    (tails.log_upper, [d(x), da, d(beta)])
                })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(alpha: f64, beta: f64, rng: &mut G) -> Result<f64, String> {
        require(
            positive(alpha),
            "Gamma::sample",
            "alpha must be finite and positive",
        )?;
        require(
            positive(beta),
            "Gamma::sample",
            "beta must be finite and positive",
        )?;
        Ok(unit_gamma(alpha, rng)? / beta)
    }
}

/// A Gamma(shape, 1) draw.
fn unit_gamma<G: Rng + ?Sized>(shape: f64, rng: &mut G) -> Result<f64, String> {
    Ok(rand_distr::Gamma::new(shape, 1.0)
        .map_err(|e| format!("gamma draw: {e}"))?
        .sample(rng))
}

/// The inverse-gamma distribution with shape `alpha` and scale `beta`: the
/// reciprocal of a `Gamma(alpha, rate beta)` variable, with mean
/// `beta / (alpha - 1)` for `alpha > 1`.
#[derive(Debug, Clone, Copy)]
pub struct InverseGamma;

impl InverseGamma {
    vectorized! {
        /// `ln InverseGamma(x | alpha, beta)`, summed over the broadcast
        /// elements; `-inf` for `x <= 0`.
        fn lpdf(x: X / MX, alpha: A / MA, beta: B / MB) {
            reduce("InverseGamma::lpdf", [x.operand(), alpha.operand(), beta.operand()], [],
                |[], [x, alpha, beta], [_, want_alpha, _]| {
                    if !positive(alpha) || !positive(beta) {
                        return invalid();
                    }
                    if x <= 0.0 || x == f64::INFINITY {
                        return outside();
                    }
                    // With y = beta / x ~ Gamma(alpha, 1): f(x) = g(y) beta / x².
                    let y = beta / x;
                    let value = if y.is_finite() && y > 0.0 {
                        gamma_log_density(y, alpha, 1.0) + beta.ln() - 2.0 * x.ln()
                    } else {
                        alpha * beta.ln() - super::special::ln_gamma(alpha)
                            - (alpha + 1.0) * x.ln() - y
                    };
                    let dalpha = if want_alpha {
                        beta.ln() - digamma(alpha) - x.ln()
                    } else {
                        0.0
                    };
                    (value, [(y - alpha - 1.0) / x, dalpha, alpha / beta - 1.0 / x])
                })
        }
    }

    vectorized! {
        /// `ln P(X <= x) = ln Q(alpha, beta / x)`, summed over the broadcast
        /// elements.
        fn lcdf(x: X / MX, alpha: A / MA, beta: B / MB) {
            reduce("InverseGamma::lcdf", [x.operand(), alpha.operand(), beta.operand()], [],
                |[], [x, alpha, beta], [_, want_alpha, _]| {
                    if !positive(alpha) || !positive(beta) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return outside();
                    }
                    if x == f64::INFINITY {
                        return flat(0.0);
                    }
                    let z = beta / x;
                    if z < f64::MIN_POSITIVE {
                        let (value, [dx, dbeta], da) = gamma_upper_tiny(
                            alpha,
                            beta.ln() - x.ln(),
                            [(-1.0, x.ln()), (1.0, beta.ln())],
                        );
                        return (value, [dx, da, dbeta]);
                    }
                    let (tails, [_, slope]) = gamma_tails(alpha, z, want_alpha);
                    // d ln Q / d ln z = -e^slope, and ln z = ln beta - ln x.
                    let da = tails.d_upper[1];
                    let d = |u: f64| (slope - u.ln()).exp();
                    (tails.log_upper, [d(x), da, -d(beta)])
                })
        }
    }

    vectorized! {
        /// `ln P(X > x) = ln P(alpha, beta / x)`, summed over the broadcast
        /// elements.
        fn lccdf(x: X / MX, alpha: A / MA, beta: B / MB) {
            reduce("InverseGamma::lccdf", [x.operand(), alpha.operand(), beta.operand()], [],
                |[], [x, alpha, beta], [_, want_alpha, _]| {
                    if !positive(alpha) || !positive(beta) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return flat(0.0);
                    }
                    if x == f64::INFINITY {
                        return outside();
                    }
                    let z = beta / x;
                    if z < f64::MIN_POSITIVE {
                        let (value, d_log_z, da) = gamma_lower_tiny(alpha, beta.ln() - x.ln());
                        return (value, [-d_log_z / x, da, d_log_z / beta]);
                    }
                    let (tails, [slope, _]) = gamma_tails(alpha, z, want_alpha);
                    // d ln P / d ln z = e^slope, and ln z = ln beta - ln x.
                    let da = tails.d_lower[1];
                    let d = |u: f64| (slope - u.ln()).exp();
                    (tails.log_lower, [-d(x), da, d(beta)])
                })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(alpha: f64, beta: f64, rng: &mut G) -> Result<f64, String> {
        require(
            positive(alpha),
            "InverseGamma::sample",
            "alpha must be finite and positive",
        )?;
        require(
            positive(beta),
            "InverseGamma::sample",
            "beta must be finite and positive",
        )?;
        Ok(beta / unit_gamma(alpha, rng)?)
    }
}

/// The Weibull distribution with shape `alpha` and scale `sigma`:
/// `P(X > x) = exp(-(x / sigma)^alpha)`.
#[derive(Debug, Clone, Copy)]
pub struct Weibull;

impl Weibull {
    vectorized! {
        /// `ln Weibull(x | alpha, sigma)`, summed over the broadcast
        /// elements; `-inf` for negative `x`.
        fn lpdf(x: X / MX, alpha: A / MA, sigma: S / MS) {
            reduce("Weibull::lpdf", [x.operand(), alpha.operand(), sigma.operand()], [],
                |[], [x, alpha, sigma], _| {
                    if !positive(alpha) || !positive(sigma) {
                        return invalid();
                    }
                    if x < 0.0 || x == f64::INFINITY {
                        return outside();
                    }
                    if x == 0.0 {
                        let d = -1.0 / sigma;
                        return at_zero(alpha, (-sigma.ln(), [d, f64::NAN, d]));
                    }
                    let u = (x / sigma).ln();
                    let w = (alpha * u).exp();
                    let value = alpha.ln() - sigma.ln() + (alpha - 1.0) * u - w;
                    (
                        value,
                        [(alpha - 1.0 - alpha * w) / x, 1.0 / alpha + u * (1.0 - w), alpha * (w - 1.0) / sigma],
                    )
                })
        }
    }

    vectorized! {
        /// `ln(1 - exp(-(x / sigma)^alpha))`, summed over the broadcast
        /// elements.
        fn lcdf(x: X / MX, alpha: A / MA, sigma: S / MS) {
            reduce("Weibull::lcdf", [x.operand(), alpha.operand(), sigma.operand()], [],
                |[], [x, alpha, sigma], _| {
                    if !positive(alpha) || !positive(sigma) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return outside();
                    }
                    let u = (x / sigma).ln();
                    let w = (alpha * u).exp();
                    if w == f64::INFINITY {
                        return flat(0.0);
                    }
                    // d/dw ln(1 - e^-w) = 1 / expm1(w), and dw = w d(alpha u).
                    let h = w * log1m_exp_neg_slope(w);
                    (log1m_exp_neg(w), [h * alpha / x, h * u, -h * alpha / sigma])
                })
        }
    }

    vectorized! {
        /// `-(x / sigma)^alpha` for `x >= 0` (and 0 below), summed over the
        /// broadcast elements.
        fn lccdf(x: X / MX, alpha: A / MA, sigma: S / MS) {
            reduce("Weibull::lccdf", [x.operand(), alpha.operand(), sigma.operand()], [],
                |[], [x, alpha, sigma], _| {
                    if !positive(alpha) || !positive(sigma) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return flat(0.0);
                    }
                    let u = (x / sigma).ln();
                    let w = (alpha * u).exp();
                    (-w, [-w * alpha / x, -w * u, w * alpha / sigma])
                })
        }
    }

    /// A draw, by inverting the distribution function.
    pub fn sample<G: Rng + ?Sized>(alpha: f64, sigma: f64, rng: &mut G) -> Result<f64, String> {
        require(
            positive(alpha),
            "Weibull::sample",
            "alpha must be finite and positive",
        )?;
        require(
            positive(sigma),
            "Weibull::sample",
            "sigma must be finite and positive",
        )?;
        let e: f64 = Exp1.sample(rng);
        Ok(sigma * e.powf(1.0 / alpha))
    }
}

/// The log-normal distribution: `ln X ~ Normal(mu, sigma)`.
#[derive(Debug, Clone, Copy)]
pub struct LogNormal;

impl LogNormal {
    vectorized! {
        /// `ln LogNormal(x | mu, sigma)`, summed over the broadcast
        /// elements; `-inf` for `x <= 0`.
        fn lpdf(x: X / MX, mu: Mu / MMu, sigma: S / MS) {
            reduce("LogNormal::lpdf", [x.operand(), mu.operand(), sigma.operand()], [],
                |[], [x, mu, sigma], _| {
                    if !mu.is_finite() || !positive(sigma) {
                        return invalid();
                    }
                    if x <= 0.0 || x == f64::INFINITY {
                        return outside();
                    }
                    let log_x = x.ln();
                    let z = (log_x - mu) / sigma;
                    (
                        -0.5 * z * z - sigma.ln() - HALF_LN_TAU - log_x,
                        [-(z / sigma + 1.0) / x, z / sigma, (z * z - 1.0) / sigma],
                    )
                })
        }
    }

    vectorized! {
        /// `ln P(X <= x)`, summed over the broadcast elements.
        fn lcdf(x: X / MX, mu: Mu / MMu, sigma: S / MS) {
            reduce("LogNormal::lcdf", [x.operand(), mu.operand(), sigma.operand()], [],
                |[], [x, mu, sigma], _| {
                    if !mu.is_finite() || !positive(sigma) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return outside();
                    }
                    if x == f64::INFINITY {
                        return flat(0.0);
                    }
                    let z = (x.ln() - mu) / sigma;
                    let h = std_normal_log_cdf_derivative(z);
                    (std_normal_log_cdf(z), [h / (sigma * x), -h / sigma, -h * z / sigma])
                })
        }
    }

    vectorized! {
        /// `ln P(X > x)`, summed over the broadcast elements.
        fn lccdf(x: X / MX, mu: Mu / MMu, sigma: S / MS) {
            reduce("LogNormal::lccdf", [x.operand(), mu.operand(), sigma.operand()], [],
                |[], [x, mu, sigma], _| {
                    if !mu.is_finite() || !positive(sigma) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return flat(0.0);
                    }
                    if x == f64::INFINITY {
                        return outside();
                    }
                    let z = (x.ln() - mu) / sigma;
                    let h = std_normal_log_cdf_derivative(-z);
                    (std_normal_log_cdf(-z), [-h / (sigma * x), h / sigma, h * z / sigma])
                })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(mu: f64, sigma: f64, rng: &mut G) -> Result<f64, String> {
        require(mu.is_finite(), "LogNormal::sample", "mu must be finite")?;
        require(
            positive(sigma),
            "LogNormal::sample",
            "sigma must be finite and positive",
        )?;
        let z: f64 = StandardNormal.sample(rng);
        Ok((mu + sigma * z).exp())
    }
}

/// The beta distribution on `[0, 1]` with shapes `alpha` and `beta`.
#[derive(Debug, Clone, Copy)]
pub struct Beta;

impl Beta {
    vectorized! {
        /// `ln Beta(x | alpha, beta)`, summed over the broadcast elements;
        /// `-inf` outside `[0, 1]`. At 0 (and likewise at 1) the density is
        /// infinite for `alpha < 1`, `beta` for `alpha = 1` and 0 above.
        fn lpdf(x: X / MX, alpha: A / MA, beta: B / MB) {
            reduce("Beta::lpdf", [x.operand(), alpha.operand(), beta.operand()], [],
                |[], [x, alpha, beta], [_, want_a, want_b]| {
                    if !positive(alpha) || !positive(beta) {
                        return invalid();
                    }
                    if !(0.0..=1.0).contains(&x) {
                        return outside();
                    }
                    if x == 0.0 {
                        let at_one = (beta.ln(), [1.0 - beta, f64::NAN, 1.0 / beta]);
                        return at_zero(alpha, at_one);
                    }
                    if x == 1.0 {
                        let at_one = (alpha.ln(), [alpha - 1.0, 1.0 / alpha, f64::NAN]);
                        return at_zero(beta, at_one);
                    }
                    let log_x = x.ln();
                    let log_1mx = (-x).ln_1p();
                    let value = if alpha > 2.0 && beta > 2.0 {
                        // R's dbeta: the binomial saddle-point form, which keeps
                        // its precision at large shapes.
                        (alpha + beta - 1.0).ln()
                            + ln_binomial_split(alpha - 1.0, beta - 1.0, x, 1.0 - x)
                    } else {
                        (alpha - 1.0) * log_x + (beta - 1.0) * log_1mx - ln_beta(alpha, beta)
                    };
                    let total = if want_a || want_b { digamma(alpha + beta) } else { 0.0 };
                    let da = if want_a { log_x - digamma(alpha) + total } else { 0.0 };
                    let db = if want_b { log_1mx - digamma(beta) + total } else { 0.0 };
                    (value, [(alpha - 1.0) / x - (beta - 1.0) / (1.0 - x), da, db])
                })
        }
    }

    vectorized! {
        /// `ln P(X <= x)`, the regularized incomplete beta function
        /// `I_x(alpha, beta)` on the log scale, summed over the broadcast
        /// elements, with partials with respect to both shapes.
        fn lcdf(x: X / MX, alpha: A / MA, beta: B / MB) {
            reduce("Beta::lcdf", [x.operand(), alpha.operand(), beta.operand()], [],
                |[], [x, alpha, beta], [_, want_a, want_b]| {
                    if !positive(alpha) || !positive(beta) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return outside();
                    }
                    if x >= 1.0 {
                        return flat(0.0);
                    }
                    let tails = beta_tails(alpha, beta, x, 1.0 - x, want_a || want_b);
                    (tails.log_lower, tails.d_lower)
                })
        }
    }

    vectorized! {
        /// `ln P(X > x) = ln(1 - I_x(alpha, beta))`, summed over the
        /// broadcast elements.
        fn lccdf(x: X / MX, alpha: A / MA, beta: B / MB) {
            reduce("Beta::lccdf", [x.operand(), alpha.operand(), beta.operand()], [],
                |[], [x, alpha, beta], [_, want_a, want_b]| {
                    if !positive(alpha) || !positive(beta) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return flat(0.0);
                    }
                    if x >= 1.0 {
                        return outside();
                    }
                    let tails = beta_tails(alpha, beta, x, 1.0 - x, want_a || want_b);
                    (tails.log_upper, tails.d_upper)
                })
        }
    }

    /// A draw, as `sigmoid(ln G_a - ln G_b)` for independent unit gamma
    /// draws, taken on the log scale so small shapes do not underflow to
    /// `0 / 0` (the crate's prior sampler's method).
    pub fn sample<G: Rng + ?Sized>(alpha: f64, beta: f64, rng: &mut G) -> Result<f64, String> {
        require(
            positive(alpha),
            "Beta::sample",
            "alpha must be finite and positive",
        )?;
        require(
            positive(beta),
            "Beta::sample",
            "beta must be finite and positive",
        )?;
        let logit = crate::prior_sampling::logit_beta(alpha, beta, rng)
            .map_err(|e| format!("Beta::sample: {e}"))?;
        Ok(super::special::sigmoid(logit))
    }
}

/// The continuous uniform distribution on `[lower, upper]`.
#[derive(Debug, Clone, Copy)]
pub struct Uniform;

impl Uniform {
    vectorized! {
        /// `-ln(upper - lower)` inside `[lower, upper]` and `-inf` outside,
        /// summed over the broadcast elements. The partial with respect to
        /// `x` is 0; a parameter that moves the boundary past an observation
        /// changes the value from finite to `-inf`, which no gradient shows.
        fn lpdf(x: X / MX, lower: L / ML, upper: U / MU) {
            reduce("Uniform::lpdf", [x.operand(), lower.operand(), upper.operand()], [],
                |[], [x, lower, upper], _| {
                    if !lower.is_finite() || !upper.is_finite() || lower >= upper {
                        return invalid();
                    }
                    if x.is_nan() {
                        return invalid();
                    }
                    if x < lower || x > upper {
                        return outside();
                    }
                    let width = upper - lower;
                    (-width.ln(), [0.0, 1.0 / width, -1.0 / width])
                })
        }
    }

    vectorized! {
        /// `ln((x - lower) / (upper - lower))` clamped to the support,
        /// summed over the broadcast elements.
        fn lcdf(x: X / MX, lower: L / ML, upper: U / MU) {
            reduce("Uniform::lcdf", [x.operand(), lower.operand(), upper.operand()], [],
                |[], [x, lower, upper], _| {
                    if !lower.is_finite() || !upper.is_finite() || lower >= upper {
                        return invalid();
                    }
                    if x <= lower {
                        return outside();
                    }
                    if x >= upper {
                        return flat(0.0);
                    }
                    let (above, below, width) = (x - lower, upper - x, upper - lower);
                    // Near the upper end take ln_1p of the small complement.
                    let value = if below < 0.5 * width {
                        (-below / width).ln_1p()
                    } else {
                        (above / width).ln()
                    };
                    (value, [1.0 / above, 1.0 / width - 1.0 / above, -1.0 / width])
                })
        }
    }

    vectorized! {
        /// `ln((upper - x) / (upper - lower))` clamped to the support,
        /// summed over the broadcast elements.
        fn lccdf(x: X / MX, lower: L / ML, upper: U / MU) {
            reduce("Uniform::lccdf", [x.operand(), lower.operand(), upper.operand()], [],
                |[], [x, lower, upper], _| {
                    if !lower.is_finite() || !upper.is_finite() || lower >= upper {
                        return invalid();
                    }
                    if x <= lower {
                        return flat(0.0);
                    }
                    if x >= upper {
                        return outside();
                    }
                    let (above, below, width) = (x - lower, upper - x, upper - lower);
                    // Near the lower end take ln_1p of the small complement.
                    let value = if above < 0.5 * width {
                        (-above / width).ln_1p()
                    } else {
                        (below / width).ln()
                    };
                    (value, [-1.0 / below, 1.0 / width, 1.0 / below - 1.0 / width])
                })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(lower: f64, upper: f64, rng: &mut G) -> Result<f64, String> {
        require(
            lower.is_finite() && upper.is_finite() && lower < upper,
            "Uniform::sample",
            "lower and upper must be finite with lower < upper",
        )?;
        let u: f64 = rng.sample(Open01);
        Ok(lower + (upper - lower) * u)
    }
}
