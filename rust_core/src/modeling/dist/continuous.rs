//! Continuous distributions on the whole real line, and their half (folded
//! at zero) versions.

use super::incomplete::{beta_tails, Tails};
use super::special::{
    digamma_shift, ln_beta, log1m_exp_neg, log1m_exp_neg_slope, sigmoid, softplus,
};
use super::{flat, invalid, outside, positive, reduce, require, vectorized, Arg, HALF_LN_TAU};
use crate::ad::Real;
use crate::numerics::{std_normal_log_cdf, std_normal_log_cdf_derivative};
use rand::distributions::Open01;
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};
use std::f64::consts::{FRAC_2_PI, LN_2, PI};

const LN_PI: f64 = 1.144_729_885_849_400_2;

/// `ln Φ(z)` and its derivative, with the limits at infinity.
fn log_phi(z: f64) -> (f64, f64) {
    if z == f64::INFINITY {
        return (0.0, 0.0);
    }
    (std_normal_log_cdf(z), std_normal_log_cdf_derivative(z))
}

/// The normal distribution with mean `mu` and standard deviation `sigma`.
#[derive(Debug, Clone, Copy)]
pub struct Normal;

impl Normal {
    vectorized! {
        /// `ln N(x | mu, sigma)`, summed over the broadcast elements.
        fn lpdf(x: X / MX, mu: Mu / MMu, sigma: S / MS) {
            reduce("Normal::lpdf", [x.operand(), mu.operand(), sigma.operand()], [],
                |[], [x, mu, sigma], _| {
                    if !mu.is_finite() || !positive(sigma) {
                        return invalid();
                    }
                    let z = (x - mu) / sigma;
                    let dx = -z / sigma;
                    (-0.5 * z * z - sigma.ln() - HALF_LN_TAU, [dx, -dx, (z * z - 1.0) / sigma])
                })
        }
    }

    vectorized! {
        /// `ln P(X <= x)`, summed over the broadcast elements. Accurate in
        /// the lower tail long after the probability underflows.
        fn lcdf(x: X / MX, mu: Mu / MMu, sigma: S / MS) {
            reduce("Normal::lcdf", [x.operand(), mu.operand(), sigma.operand()], [],
                |[], [x, mu, sigma], _| {
                    if !mu.is_finite() || !positive(sigma) {
                        return invalid();
                    }
                    let z = (x - mu) / sigma;
                    let (value, h) = log_phi(z);
                    if h == 0.0 {
                        // The limit at an infinite variate: h times the
                        // infinite standardized variate would be NaN.
                        return flat(value);
                    }
                    (value, [h / sigma, -h / sigma, -h * z / sigma])
                })
        }
    }

    vectorized! {
        /// `ln P(X > x)`, summed over the broadcast elements.
        fn lccdf(x: X / MX, mu: Mu / MMu, sigma: S / MS) {
            reduce("Normal::lccdf", [x.operand(), mu.operand(), sigma.operand()], [],
                |[], [x, mu, sigma], _| {
                    if !mu.is_finite() || !positive(sigma) {
                        return invalid();
                    }
                    let z = (x - mu) / sigma;
                    let (value, h) = log_phi(-z);
                    if h == 0.0 {
                        // The limit at an infinite variate: h times the
                        // infinite standardized variate would be NaN.
                        return flat(value);
                    }
                    (value, [-h / sigma, h / sigma, h * z / sigma])
                })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(mu: f64, sigma: f64, rng: &mut G) -> Result<f64, String> {
        require(mu.is_finite(), "Normal::sample", "mu must be finite")?;
        require(
            positive(sigma),
            "Normal::sample",
            "sigma must be finite and positive",
        )?;
        let z: f64 = StandardNormal.sample(rng);
        Ok(mu + sigma * z)
    }
}

/// `ln t_nu((x - mu) / sigma) - ln sigma` and its partials with respect to
/// x, mu, sigma and nu (the last only if `want_nu`).
fn student_t(x: f64, nu: f64, mu: f64, sigma: f64, want_nu: bool) -> (f64, [f64; 4]) {
    let t = (x - mu) / sigma;
    if t.is_infinite() {
        return outside();
    }
    let t2 = t * t;
    let r = t2 / nu;
    // ln(1 + t²/ν), also where t²/ν overflows.
    let log_term = if r < 1e300 {
        r.ln_1p()
    } else {
        2.0 * t.abs().ln() - nu.ln() + (nu / t2).ln_1p()
    };
    // ln Γ((ν+1)/2) - ln Γ(ν/2) - ln(νπ)/2 = -ln B(ν/2, 1/2) - ln(ν)/2, which
    // does not cancel at large ν.
    let value = -ln_beta(0.5 * nu, 0.5) - 0.5 * nu.ln() - sigma.ln() - 0.5 * (nu + 1.0) * log_term;
    // w = (ν+1) / (ν + t²) and w t², written so t² may overflow.
    let (wt, wt2) = if t2.is_finite() {
        let w = (nu + 1.0) / (nu + t2);
        (w * t, w * t2)
    } else {
        ((nu + 1.0) / t, nu + 1.0)
    };
    let dx = -wt / sigma;
    let dsigma = (wt2 - 1.0) / sigma;
    let dnu = if want_nu {
        0.5 * digamma_shift(0.5 * nu, 0.5, 0.5 * (nu + 1.0)) - 0.5 / nu - 0.5 * log_term
            + 0.5 * wt2 / nu
    } else {
        0.0
    };
    (value, [dx, -dx, dsigma, dnu])
}

/// `ln I_z(nu / 2, 1 / 2)` with `z = nu / (nu + t^2)`, where `|t|` is so far
/// out (`2 ln|t| - ln nu > 640`, so `z < e^-640`, about 1.1e-278) that the leading term of
/// the power series, `(nu / 2) ln z - ln(nu / 2) - ln B(nu / 2, 1 / 2)`, is
/// the whole value to double precision (the next term is a factor of
/// order `z` smaller), and `t^2`, which overflows past 1.3e154, is not
/// formed. It takes `ln z` as `ln nu - 2 ln|t|`, dropping `ln(1 + nu /
/// t^2) < e^-640`: that changes the logarithm by a relative amount below
/// `e^-640`, though `nu / 2` times it, the change in the log probability,
/// can exceed 1 at a huge `nu`. Returns the value and its derivatives with
/// respect to `|t|` and `nu`.
fn student_t_far_asymptotic(t_abs: f64, nu: f64, want_nu: bool) -> (f64, f64, f64) {
    let log_z = nu.ln() - 2.0 * t_abs.ln();
    let value = 0.5 * nu * log_z - (0.5 * nu).ln() - ln_beta(0.5 * nu, 0.5);
    // d/dnu of the value is 0.5 ln z + 0.5 - 1/nu - (ψ(nu/2) - ψ((nu+1)/2)) / 2,
    // and -1/nu - ψ(nu/2) / 2 is -ψ(nu/2 + 1) / 2, which does not cancel
    // at a tiny nu.
    let d_nu = if want_nu {
        0.5 * log_z + 0.5 - 0.5 * digamma_shift(0.5 * (nu + 1.0), 0.5, 0.5 * nu + 1.0)
    } else {
        0.0
    };
    (value, -nu / t_abs, d_nu)
}

/// Whether `|t|` is far enough out for [`student_t_far_asymptotic`].
fn student_t_is_far(t_abs: f64, nu: f64) -> bool {
    2.0 * t_abs.ln() - nu.ln() > 640.0
}

/// The tails of the standard Student's t distribution at `t`, with the
/// derivatives of each logarithm with respect to `[t, nu]` (the `nu` one
/// only if `want_nu`). The far tail is `P(T > |t|) = I_z(nu / 2, 1 / 2) / 2`
/// with `z = nu / (nu + t^2)`; its complement `w = t^2 / (nu + t^2)` is
/// passed to the incomplete beta function as computed, so a small `|t|`
/// does not lose it to `1 - z`.
fn student_t_tails(t: f64, nu: f64, want_nu: bool) -> Tails<2> {
    let far_is_lower = t <= 0.0;
    if student_t_is_far(t.abs(), nu) {
        let (log_i, d_abs, d_nu) = student_t_far_asymptotic(t.abs(), nu, want_nu);
        let d_t = if far_is_lower { -d_abs } else { d_abs };
        return Tails::from_small(log_i - LN_2, [d_t, d_nu], far_is_lower);
    }
    let t2 = t * t;
    // t^2 overflows only for nu near the top of the range.
    let (z, w) = if t2.is_finite() {
        (nu / (nu + t2), t2 / (nu + t2))
    } else {
        (nu / t / t, 1.0)
    };
    let beta = beta_tails(0.5 * nu, 0.5, z, w, want_nu);
    let log_far = beta.log_lower - LN_2;
    // dz/dnu = t^2 / (nu + t^2)^2 = z w / nu.
    let d_nu = if want_nu {
        0.5 * beta.d_lower[1] + beta.d_lower[0] * z * w / nu
    } else {
        0.0
    };
    // d ln F / dt = f / F and d ln(1 - F) / dt = -f / (1 - F) from the log
    // density, which is right for the tail near 1 and for t near 0.
    let (log_density, _) = student_t(t, nu, 0.0, 1.0, false);
    let mut tails =
        Tails::from_small(log_far, [0.0, d_nu], far_is_lower).with_variable_slopes(log_density);
    if w.is_normal() {
        // The far tail's slope from the beta function's own variable
        // partial and dz/dt = -2 z w / t: f / F from the logs subtracts two
        // huge values (both -3.5e19 at nu = 1e20, t = 1e10, where one ulp
        // is 4096 and their difference is 22).
        // d[0] z first: z / t underflows at z = 1e-240, t = 1e120.
        let d_far = (beta.d_lower[0] * z) * (-2.0 * w / t);
        if far_is_lower {
            tails.d_lower[0] = d_far;
        } else {
            tails.d_upper[0] = d_far;
        }
    }
    tails
}

/// Student's t distribution with `nu` degrees of freedom, location `mu`
/// and scale `sigma`.
#[derive(Debug, Clone, Copy)]
pub struct StudentT;

impl StudentT {
    vectorized! {
        /// `ln t(x | nu, mu, sigma)`, summed over the broadcast elements.
        fn lpdf(x: X / MX, nu: Nu / MNu, mu: Mu / MMu, sigma: S / MS) {
            reduce("StudentT::lpdf", [x.operand(), nu.operand(), mu.operand(), sigma.operand()], [],
                |[], [x, nu, mu, sigma], [_, want_nu, _, _]| {
                    if !positive(nu) || !mu.is_finite() || !positive(sigma) {
                        return invalid();
                    }
                    let (value, [dx, dmu, ds, dnu]) = student_t(x, nu, mu, sigma, want_nu);
                    (value, [dx, dnu, dmu, ds])
                })
        }
    }

    vectorized! {
        /// `ln P(X <= x)`, summed over the broadcast elements, through the
        /// regularized incomplete beta function, with partials with
        /// respect to every argument including `nu`.
        fn lcdf(x: X / MX, nu: Nu / MNu, mu: Mu / MMu, sigma: S / MS) {
            reduce("StudentT::lcdf", [x.operand(), nu.operand(), mu.operand(), sigma.operand()], [],
                |[], [x, nu, mu, sigma], [_, want_nu, _, _]| {
                    if !positive(nu) || !mu.is_finite() || !positive(sigma) || x.is_nan() {
                        return invalid();
                    }
                    let t = (x - mu) / sigma;
                    if t == f64::NEG_INFINITY {
                        return outside();
                    }
                    if t == f64::INFINITY {
                        return flat(0.0);
                    }
                    let tails = student_t_tails(t, nu, want_nu);
                    let [dt, dnu] = tails.d_lower;
                    (tails.log_lower, [dt / sigma, dnu, -dt / sigma, -dt * t / sigma])
                })
        }
    }

    vectorized! {
        /// `ln P(X > x)`, summed over the broadcast elements.
        fn lccdf(x: X / MX, nu: Nu / MNu, mu: Mu / MMu, sigma: S / MS) {
            reduce("StudentT::lccdf", [x.operand(), nu.operand(), mu.operand(), sigma.operand()], [],
                |[], [x, nu, mu, sigma], [_, want_nu, _, _]| {
                    if !positive(nu) || !mu.is_finite() || !positive(sigma) || x.is_nan() {
                        return invalid();
                    }
                    let t = (x - mu) / sigma;
                    if t == f64::NEG_INFINITY {
                        return flat(0.0);
                    }
                    if t == f64::INFINITY {
                        return outside();
                    }
                    let tails = student_t_tails(t, nu, want_nu);
                    let [dt, dnu] = tails.d_upper;
                    (tails.log_upper, [dt / sigma, dnu, -dt / sigma, -dt * t / sigma])
                })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(
        nu: f64,
        mu: f64,
        sigma: f64,
        rng: &mut G,
    ) -> Result<f64, String> {
        require(
            positive(nu),
            "StudentT::sample",
            "nu must be finite and positive",
        )?;
        require(mu.is_finite(), "StudentT::sample", "mu must be finite")?;
        require(
            positive(sigma),
            "StudentT::sample",
            "sigma must be finite and positive",
        )?;
        let t: f64 = rand_distr::StudentT::new(nu)
            .map_err(|e| format!("StudentT::sample: {e}"))?
            .sample(rng);
        Ok(mu + sigma * t)
    }
}

/// `ln F(t)` of the standard Cauchy distribution and its derivative.
fn cauchy_log_cdf(t: f64) -> (f64, f64) {
    if t == f64::NEG_INFINITY {
        return (f64::NEG_INFINITY, 0.0);
    }
    if t == f64::INFINITY {
        return (0.0, 0.0);
    }
    let a = t.abs();
    // atan(1/|t|) / π is the tail beyond |t|, without the cancellation of
    // 1/2 + atan(t)/π for large negative t.
    let tail = (1.0 / a).atan() / PI;
    if t < 0.0 {
        // f / F = 1 / (π (1 + t²) F), with π (1 + t²) F written as
        // (|t| + 1/|t|) |t| atan(1/|t|) so nothing overflows.
        let slope = 1.0 / ((a + 1.0 / a) * (a * (1.0 / a).atan()));
        (tail.ln(), slope)
    } else {
        let f = 1.0 / (PI * (1.0 + t * t));
        let cdf = 1.0 - tail;
        ((-tail).ln_1p(), f / cdf)
    }
}

/// The Cauchy distribution with location `mu` and scale `sigma`.
#[derive(Debug, Clone, Copy)]
pub struct Cauchy;

impl Cauchy {
    vectorized! {
        /// `ln Cauchy(x | mu, sigma)`, summed over the broadcast elements.
        fn lpdf(x: X / MX, mu: Mu / MMu, sigma: S / MS) {
            reduce("Cauchy::lpdf", [x.operand(), mu.operand(), sigma.operand()], [],
                |[], [x, mu, sigma], _| {
                    if !mu.is_finite() || !positive(sigma) {
                        return invalid();
                    }
                    let t = (x - mu) / sigma;
                    let (value, dt) = cauchy_kernel(t);
                    (value - sigma.ln(), [dt / sigma, -dt / sigma, (-1.0 - dt * t) / sigma])
                })
        }
    }

    vectorized! {
        /// `ln P(X <= x)`, summed over the broadcast elements.
        fn lcdf(x: X / MX, mu: Mu / MMu, sigma: S / MS) {
            reduce("Cauchy::lcdf", [x.operand(), mu.operand(), sigma.operand()], [],
                |[], [x, mu, sigma], _| {
                    if !mu.is_finite() || !positive(sigma) {
                        return invalid();
                    }
                    let t = (x - mu) / sigma;
                    let (value, h) = cauchy_log_cdf(t);
                    if h == 0.0 {
                        // The limit at an infinite variate: h times the
                        // infinite standardized variate would be NaN.
                        return flat(value);
                    }
                    (value, [h / sigma, -h / sigma, -h * t / sigma])
                })
        }
    }

    vectorized! {
        /// `ln P(X > x)`, summed over the broadcast elements.
        fn lccdf(x: X / MX, mu: Mu / MMu, sigma: S / MS) {
            reduce("Cauchy::lccdf", [x.operand(), mu.operand(), sigma.operand()], [],
                |[], [x, mu, sigma], _| {
                    if !mu.is_finite() || !positive(sigma) {
                        return invalid();
                    }
                    let t = (x - mu) / sigma;
                    let (value, h) = cauchy_log_cdf(-t);
                    if h == 0.0 {
                        // The limit at an infinite variate: h times the
                        // infinite standardized variate would be NaN.
                        return flat(value);
                    }
                    (value, [-h / sigma, h / sigma, h * t / sigma])
                })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(mu: f64, sigma: f64, rng: &mut G) -> Result<f64, String> {
        require(mu.is_finite(), "Cauchy::sample", "mu must be finite")?;
        require(
            positive(sigma),
            "Cauchy::sample",
            "sigma must be finite and positive",
        )?;
        Ok(mu + sigma * standard_cauchy(rng))
    }
}

/// `-ln π - ln(1 + t²)` and its derivative `-2t / (1 + t²)`, finite for
/// any finite `t`.
fn cauchy_kernel(t: f64) -> (f64, f64) {
    if t.is_infinite() {
        return (f64::NEG_INFINITY, 0.0);
    }
    let a = t.abs();
    let (log_term, slope) = if a > 1e150 {
        // ln(1 + t²) = 2 ln|t| + ln(1 + 1/t²), and 2t/(1 + t²) = 2/(t + 1/t).
        (2.0 * a.ln() + (1.0 / (a * a)).ln_1p(), 2.0 / (t + 1.0 / t))
    } else {
        ((t * t).ln_1p(), 2.0 * t / (1.0 + t * t))
    };
    (-LN_PI - log_term, -slope)
}

fn standard_cauchy<G: Rng + ?Sized>(rng: &mut G) -> f64 {
    let u: f64 = rng.sample(Open01);
    (PI * (u - 0.5)).tan()
}

/// The Laplace (double exponential) distribution with location `mu` and
/// scale `b`.
#[derive(Debug, Clone, Copy)]
pub struct Laplace;

impl Laplace {
    vectorized! {
        /// `ln Laplace(x | mu, b)`, summed over the broadcast elements. At
        /// `x = mu` the partials of `|x - mu|` are taken as 0.
        fn lpdf(x: X / MX, mu: Mu / MMu, b: B / MB) {
            reduce("Laplace::lpdf", [x.operand(), mu.operand(), b.operand()], [],
                |[], [x, mu, b], _| {
                    if !mu.is_finite() || !positive(b) {
                        return invalid();
                    }
                    let d = x - mu;
                    let sign = if d > 0.0 { 1.0 } else if d < 0.0 { -1.0 } else { 0.0 };
                    let a = d.abs() / b;
                    (-LN_2 - b.ln() - a, [-sign / b, sign / b, (a - 1.0) / b])
                })
        }
    }

    vectorized! {
        /// `ln P(X <= x)`, summed over the broadcast elements.
        fn lcdf(x: X / MX, mu: Mu / MMu, b: B / MB) {
            reduce("Laplace::lcdf", [x.operand(), mu.operand(), b.operand()], [],
                |[], [x, mu, b], _| {
                    if !mu.is_finite() || !positive(b) {
                        return invalid();
                    }
                    let z = (x - mu) / b;
                    let (value, h) = laplace_log_cdf(z);
                    if h == 0.0 {
                        // The limit at an infinite variate: h times the
                        // infinite standardized variate would be NaN.
                        return flat(value);
                    }
                    (value, [h / b, -h / b, -h * z / b])
                })
        }
    }

    vectorized! {
        /// `ln P(X > x)`, summed over the broadcast elements.
        fn lccdf(x: X / MX, mu: Mu / MMu, b: B / MB) {
            reduce("Laplace::lccdf", [x.operand(), mu.operand(), b.operand()], [],
                |[], [x, mu, b], _| {
                    if !mu.is_finite() || !positive(b) {
                        return invalid();
                    }
                    let z = (x - mu) / b;
                    let (value, h) = laplace_log_cdf(-z);
                    if h == 0.0 {
                        // The limit at an infinite variate: h times the
                        // infinite standardized variate would be NaN.
                        return flat(value);
                    }
                    (value, [-h / b, h / b, h * z / b])
                })
        }
    }

    /// A draw, by inverting the distribution function.
    pub fn sample<G: Rng + ?Sized>(mu: f64, b: f64, rng: &mut G) -> Result<f64, String> {
        require(mu.is_finite(), "Laplace::sample", "mu must be finite")?;
        require(
            positive(b),
            "Laplace::sample",
            "b must be finite and positive",
        )?;
        let u: f64 = rng.sample(Open01);
        Ok(if u < 0.5 {
            mu + b * (2.0 * u).ln()
        } else {
            mu - b * (2.0 * (1.0 - u)).ln()
        })
    }
}

/// `ln F(z)` of the standard Laplace distribution and its derivative.
fn laplace_log_cdf(z: f64) -> (f64, f64) {
    if z == f64::INFINITY {
        return (0.0, 0.0);
    }
    if z < 0.0 {
        (z - LN_2, 1.0)
    } else {
        // ln(1 - e^-z / 2), with slope (e^-z / 2) / (1 - e^-z / 2).
        let half_tail = 0.5 * (-z).exp();
        ((-half_tail).ln_1p(), 1.0 / (2.0 * z.exp() - 1.0))
    }
}

/// The logistic distribution with location `mu` and scale `s`.
#[derive(Debug, Clone, Copy)]
pub struct Logistic;

impl Logistic {
    vectorized! {
        /// `ln Logistic(x | mu, s)`, summed over the broadcast elements.
        fn lpdf(x: X / MX, mu: Mu / MMu, s: S / MS) {
            reduce("Logistic::lpdf", [x.operand(), mu.operand(), s.operand()], [],
                |[], [x, mu, s], _| {
                    if !mu.is_finite() || !positive(s) {
                        return invalid();
                    }
                    let z = (x - mu) / s;
                    if z.is_infinite() {
                        return outside();
                    }
                    // ln σ(z) + ln σ(-z) - ln s, symmetric and stable.
                    let value = -softplus(-z) - softplus(z) - s.ln();
                    let dz = sigmoid(-z) - sigmoid(z);
                    (value, [dz / s, -dz / s, (-1.0 - dz * z) / s])
                })
        }
    }

    vectorized! {
        /// `ln P(X <= x)`, summed over the broadcast elements.
        fn lcdf(x: X / MX, mu: Mu / MMu, s: S / MS) {
            reduce("Logistic::lcdf", [x.operand(), mu.operand(), s.operand()], [],
                |[], [x, mu, s], _| {
                    if !mu.is_finite() || !positive(s) {
                        return invalid();
                    }
                    let z = (x - mu) / s;
                    if z.is_infinite() {
                        return flat(if z > 0.0 { 0.0 } else { f64::NEG_INFINITY });
                    }
                    let h = sigmoid(-z);
                    (-softplus(-z), [h / s, -h / s, -h * z / s])
                })
        }
    }

    vectorized! {
        /// `ln P(X > x)`, summed over the broadcast elements.
        fn lccdf(x: X / MX, mu: Mu / MMu, s: S / MS) {
            reduce("Logistic::lccdf", [x.operand(), mu.operand(), s.operand()], [],
                |[], [x, mu, s], _| {
                    if !mu.is_finite() || !positive(s) {
                        return invalid();
                    }
                    let z = (x - mu) / s;
                    if z.is_infinite() {
                        return flat(if z < 0.0 { 0.0 } else { f64::NEG_INFINITY });
                    }
                    let h = sigmoid(z);
                    (-softplus(z), [-h / s, h / s, h * z / s])
                })
        }
    }

    /// A draw, by inverting the distribution function.
    pub fn sample<G: Rng + ?Sized>(mu: f64, s: f64, rng: &mut G) -> Result<f64, String> {
        require(mu.is_finite(), "Logistic::sample", "mu must be finite")?;
        require(
            positive(s),
            "Logistic::sample",
            "s must be finite and positive",
        )?;
        let u: f64 = rng.sample(Open01);
        Ok(mu + s * (u.ln() - (-u).ln_1p()))
    }
}

/// The Gumbel (type I extreme value, for maxima) distribution with
/// location `mu` and scale `beta`.
#[derive(Debug, Clone, Copy)]
pub struct Gumbel;

impl Gumbel {
    vectorized! {
        /// `ln Gumbel(x | mu, beta)`, summed over the broadcast elements.
        fn lpdf(x: X / MX, mu: Mu / MMu, beta: B / MB) {
            reduce("Gumbel::lpdf", [x.operand(), mu.operand(), beta.operand()], [],
                |[], [x, mu, beta], _| {
                    if !mu.is_finite() || !positive(beta) {
                        return invalid();
                    }
                    let z = (x - mu) / beta;
                    let e = (-z).exp();
                    let dz = e - 1.0;
                    (-beta.ln() - z - e, [dz / beta, -dz / beta, (-1.0 - dz * z) / beta])
                })
        }
    }

    vectorized! {
        /// `ln P(X <= x) = -exp(-(x - mu) / beta)`, summed over the
        /// broadcast elements.
        fn lcdf(x: X / MX, mu: Mu / MMu, beta: B / MB) {
            reduce("Gumbel::lcdf", [x.operand(), mu.operand(), beta.operand()], [],
                |[], [x, mu, beta], _| {
                    if !mu.is_finite() || !positive(beta) {
                        return invalid();
                    }
                    let z = (x - mu) / beta;
                    if z == f64::INFINITY {
                        return flat(0.0);
                    }
                    let e = (-z).exp();
                    (-e, [e / beta, -e / beta, -e * z / beta])
                })
        }
    }

    vectorized! {
        /// `ln P(X > x)`, summed over the broadcast elements.
        fn lccdf(x: X / MX, mu: Mu / MMu, beta: B / MB) {
            reduce("Gumbel::lccdf", [x.operand(), mu.operand(), beta.operand()], [],
                |[], [x, mu, beta], _| {
                    if !mu.is_finite() || !positive(beta) {
                        return invalid();
                    }
                    let z = (x - mu) / beta;
                    let e = (-z).exp();
                    if e == f64::INFINITY {
                        return flat(0.0);
                    }
                    if e == 0.0 {
                        return flat(f64::NEG_INFINITY);
                    }
                    // ln(1 - exp(-e)); d/dz = -e / expm1(e).
                    let h = -e * log1m_exp_neg_slope(e);
                    (log1m_exp_neg(e), [h / beta, -h / beta, -h * z / beta])
                })
        }
    }

    /// A draw, by inverting the distribution function.
    pub fn sample<G: Rng + ?Sized>(mu: f64, beta: f64, rng: &mut G) -> Result<f64, String> {
        require(mu.is_finite(), "Gumbel::sample", "mu must be finite")?;
        require(
            positive(beta),
            "Gumbel::sample",
            "beta must be finite and positive",
        )?;
        let u: f64 = rng.sample(Open01);
        Ok(mu - beta * (-u.ln()).ln())
    }
}

/// The skew-normal distribution with location `xi`, scale `omega` and
/// shape `alpha` (Azzalini): density `2 / omega φ(z) Φ(alpha z)` with
/// `z = (x - xi) / omega`. `alpha = 0` is the normal distribution.
///
/// There is no `lcdf` or `lccdf`: the distribution function needs Owen's T
/// function, which this crate does not have.
#[derive(Debug, Clone, Copy)]
pub struct SkewNormal;

impl SkewNormal {
    vectorized! {
        /// `ln SkewNormal(x | xi, omega, alpha)`, summed over the broadcast
        /// elements.
        fn lpdf(x: X / MX, xi: Xi / MXi, omega: W / MW, alpha: A / MA) {
            reduce("SkewNormal::lpdf", [x.operand(), xi.operand(), omega.operand(), alpha.operand()], [],
                |[], [x, xi, omega, alpha], _| {
                    if !xi.is_finite() || !positive(omega) || !alpha.is_finite() {
                        return invalid();
                    }
                    let z = (x - xi) / omega;
                    if z.is_infinite() {
                        return outside();
                    }
                    let (log_phi_az, h) = log_phi(alpha * z);
                    let value = LN_2 - omega.ln() - HALF_LN_TAU - 0.5 * z * z + log_phi_az;
                    let dz = -z + alpha * h;
                    (value, [dz / omega, -dz / omega, (-1.0 - dz * z) / omega, z * h])
                })
        }
    }

    /// A draw, by Azzalini's representation: with `delta = alpha /
    /// sqrt(1 + alpha^2)` and independent standard normals `u0`, `v`,
    /// `delta |u0| + sqrt(1 - delta^2) v` is standard skew-normal.
    pub fn sample<G: Rng + ?Sized>(
        xi: f64,
        omega: f64,
        alpha: f64,
        rng: &mut G,
    ) -> Result<f64, String> {
        require(xi.is_finite(), "SkewNormal::sample", "xi must be finite")?;
        require(
            positive(omega),
            "SkewNormal::sample",
            "omega must be finite and positive",
        )?;
        require(
            alpha.is_finite(),
            "SkewNormal::sample",
            "alpha must be finite",
        )?;
        let u0: f64 = StandardNormal.sample(rng);
        let v: f64 = StandardNormal.sample(rng);
        let norm = alpha.hypot(1.0);
        let z = (alpha / norm) * u0.abs() + v / norm;
        Ok(xi + omega * z)
    }
}

/// The half-normal distribution on `[0, inf)` with scale `sigma`: the
/// absolute value of a `Normal(0, sigma)` variable.
#[derive(Debug, Clone, Copy)]
pub struct HalfNormal;

impl HalfNormal {
    vectorized! {
        /// `ln HalfNormal(x | sigma)`, summed over the broadcast elements;
        /// `-inf` for negative `x`.
        fn lpdf(x: X / MX, sigma: S / MS) {
            reduce("HalfNormal::lpdf", [x.operand(), sigma.operand()], [],
                |[], [x, sigma], _| {
                    if !positive(sigma) {
                        return invalid();
                    }
                    if x < 0.0 {
                        return outside();
                    }
                    let z = x / sigma;
                    (LN_2 - HALF_LN_TAU - sigma.ln() - 0.5 * z * z, [-z / sigma, (z * z - 1.0) / sigma])
                })
        }
    }

    vectorized! {
        /// `ln P(X <= x)`, summed over the broadcast elements.
        fn lcdf(x: X / MX, sigma: S / MS) {
            reduce("HalfNormal::lcdf", [x.operand(), sigma.operand()], [],
                |[], [x, sigma], _| {
                    if !positive(sigma) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return outside();
                    }
                    let z = x / sigma;
                    if z == f64::INFINITY {
                        return flat(0.0);
                    }
                    // F = 1 - 2Φ(-z). Small z: ln(erf(z/√2)) directly; large z:
                    // ln_1p(-2Φ(-z)).
                    let (value, h) = if z < 1.0 {
                        let erf = crate::numerics::erf(z * std::f64::consts::FRAC_1_SQRT_2);
                        let density = 2.0 * crate::numerics::std_normal_pdf(z);
                        (erf.ln(), density / erf)
                    } else {
                        let tail = 2.0 * crate::numerics::std_normal_cdf(-z);
                        let density = 2.0 * crate::numerics::std_normal_pdf(z);
                        ((-tail).ln_1p(), density / (1.0 - tail))
                    };
                    (value, [h / sigma, -h * z / sigma])
                })
        }
    }

    vectorized! {
        /// `ln P(X > x)`, summed over the broadcast elements.
        fn lccdf(x: X / MX, sigma: S / MS) {
            reduce("HalfNormal::lccdf", [x.operand(), sigma.operand()], [],
                |[], [x, sigma], _| {
                    if !positive(sigma) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return flat(0.0);
                    }
                    let z = x / sigma;
                    let (value, h) = if z < 1.0 {
                        // ln(1 - erf(z/√2)): ln 2 + ln Φ(-z) would cancel here.
                        let erf = crate::numerics::erf(z * std::f64::consts::FRAC_1_SQRT_2);
                        let density = 2.0 * crate::numerics::std_normal_pdf(z);
                        ((-erf).ln_1p(), density / (1.0 - erf))
                    } else {
                        // ln(2 Φ(-z)), accurate far into the tail.
                        let (value, h) = log_phi(-z);
                        (LN_2 + value, h)
                    };
                    (value, [-h / sigma, h * z / sigma])
                })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(sigma: f64, rng: &mut G) -> Result<f64, String> {
        require(
            positive(sigma),
            "HalfNormal::sample",
            "sigma must be finite and positive",
        )?;
        let z: f64 = StandardNormal.sample(rng);
        Ok(sigma * z.abs())
    }
}

/// The half-Cauchy distribution on `[0, inf)` with scale `sigma`.
#[derive(Debug, Clone, Copy)]
pub struct HalfCauchy;

impl HalfCauchy {
    vectorized! {
        /// `ln HalfCauchy(x | sigma)`, summed over the broadcast elements;
        /// `-inf` for negative `x`.
        fn lpdf(x: X / MX, sigma: S / MS) {
            reduce("HalfCauchy::lpdf", [x.operand(), sigma.operand()], [],
                |[], [x, sigma], _| {
                    if !positive(sigma) {
                        return invalid();
                    }
                    if x < 0.0 {
                        return outside();
                    }
                    let t = x / sigma;
                    let (value, dt) = cauchy_kernel(t);
                    (LN_2 + value - sigma.ln(), [dt / sigma, (-1.0 - dt * t) / sigma])
                })
        }
    }

    vectorized! {
        /// `ln P(X <= x) = ln((2/π) atan(x / sigma))`, summed over the
        /// broadcast elements.
        fn lcdf(x: X / MX, sigma: S / MS) {
            reduce("HalfCauchy::lcdf", [x.operand(), sigma.operand()], [],
                |[], [x, sigma], _| {
                    if !positive(sigma) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return outside();
                    }
                    let t = x / sigma;
                    if t == f64::INFINITY {
                        return flat(0.0);
                    }
                    let (value, h) = if t <= 1.0 {
                        // d/dt ln atan(t) = 1 / ((1 + t²) atan(t)).
                        (FRAC_2_PI.ln() + t.atan().ln(), 1.0 / ((1.0 + t * t) * t.atan()))
                    } else {
                        // 1 - (2/π) atan(1/t), with slope f / F.
                        let tail = FRAC_2_PI * (1.0 / t).atan();
                        let density = FRAC_2_PI / (1.0 + t * t);
                        ((-tail).ln_1p(), density / (1.0 - tail))
                    };
                    (value, [h / sigma, -h * t / sigma])
                })
        }
    }

    vectorized! {
        /// `ln P(X > x) = ln((2/π) atan(sigma / x))`, summed over the
        /// broadcast elements.
        fn lccdf(x: X / MX, sigma: S / MS) {
            reduce("HalfCauchy::lccdf", [x.operand(), sigma.operand()], [],
                |[], [x, sigma], _| {
                    if !positive(sigma) {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return flat(0.0);
                    }
                    let t = x / sigma;
                    if t == f64::INFINITY {
                        return outside();
                    }
                    let (value, h) = if t >= 1.0 {
                        // -1 / ((1 + t²) atan(1/t)), with (1 + t²) atan(1/t)
                        // written as (t + 1/t) t atan(1/t).
                        let inverse = (1.0 / t).atan();
                        (FRAC_2_PI.ln() + inverse.ln(), -1.0 / ((t + 1.0 / t) * (t * inverse)))
                    } else {
                        // 1 - (2/π) atan(t).
                        let cdf = FRAC_2_PI * t.atan();
                        let density = FRAC_2_PI / (1.0 + t * t);
                        ((-cdf).ln_1p(), -density / (1.0 - cdf))
                    };
                    (value, [h / sigma, -h * t / sigma])
                })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(sigma: f64, rng: &mut G) -> Result<f64, String> {
        require(
            positive(sigma),
            "HalfCauchy::sample",
            "sigma must be finite and positive",
        )?;
        Ok(sigma * standard_cauchy(rng).abs())
    }
}

/// One tail of the standard half Student's t distribution at `t > 0`,
/// given with its logarithm `log_t` (so a `t = x / sigma` that underflows
/// keeps its value): the logarithm of `P(|T| <= t)` (if `lower`) or
/// `P(|T| > t)`, its derivatives with respect to `t` and `ln t` (as
/// [`TSlope`]), and its derivative with respect to `nu`.
fn half_student_t_tail(
    t: f64,
    log_t: f64,
    nu: f64,
    want_nu: bool,
    lower: bool,
) -> (f64, TSlope, f64) {
    if t == f64::INFINITY {
        let none = TSlope {
            sign: 1.0,
            log_dt: f64::NEG_INFINITY,
            log_dlnt: f64::NEG_INFINITY,
        };
        return (if lower { 0.0 } else { f64::NEG_INFINITY }, none, 0.0);
    }
    // P(|T| <= t) = 2 t f(0) (1 - (nu + 1) t^2 / (6 nu) + ...): exact to
    // rounding once t^2 (nu + 1) / nu is below 1e-16. The other branches
    // form t^2 / (nu + t^2), which underflows before that at a large nu.
    if log_t - 0.5 * (nu / (nu + 1.0)).ln() < -18.42 {
        let (log_density, [_, _, _, d_nu]) = student_t(0.0, nu, 0.0, 1.0, want_nu);
        let log_inner = LN_2 + log_t + log_density;
        if lower {
            let slope = TSlope {
                sign: 1.0,
                log_dt: -log_t,
                log_dlnt: 0.0,
            };
            return (log_inner, slope, d_nu);
        }
        // ln P(|T| > t) = ln(1 - P), with P = 2 f(0) t formed as a
        // product where t is normal: exp(ln t + ...) would magnify the
        // rounding of ln t (-460 at 1e-200). -P alone is off by P^2 / 2,
        // 2e-9 relative at P = 4.5e-9.
        let inner = if t.is_normal() {
            (LN_2 + log_density).exp() * t
        } else {
            log_inner.exp()
        };
        let log_q = (-inner).ln_1p();
        // d ln(1 - P) = -P / (1 - P) d ln P, and d ln P / d ln t = 1.
        let ratio = inner / (1.0 - inner);
        let d_nu = if ratio.is_normal() {
            -ratio * d_nu
        } else {
            -d_nu.signum() * (log_inner - log_q + d_nu.abs().ln()).exp()
        };
        let slope = TSlope {
            sign: -1.0,
            log_dt: LN_2 + log_density - log_q,
            log_dlnt: log_inner - log_q,
        };
        return (log_q, slope, d_nu);
    }
    if student_t_is_far(t, nu) {
        // P(|T| > t) from the leading term; P(|T| <= t) is its complement.
        let (log_upper, d_t, d_nu) = student_t_far_asymptotic(t, nu, want_nu);
        let tails = Tails::from_small(log_upper, [d_t, d_nu], false);
        let (log_tail, [d_t, d_nu]) = if lower {
            (tails.log_lower, tails.d_lower)
        } else {
            (tails.log_upper, tails.d_upper)
        };
        let log_dt = d_t.abs().ln();
        let slope = TSlope {
            sign: d_t.signum(),
            log_dt,
            log_dlnt: log_dt + log_t,
        };
        return (log_tail, slope, d_nu);
    }
    let t2 = t * t;
    // t^2 overflows only for nu near the top of the range.
    let (z, w) = if t2.is_finite() {
        (nu / (nu + t2), t2 / (nu + t2))
    } else {
        (nu / t / t, 1.0)
    };
    let beta = beta_tails(0.5 * nu, 0.5, z, w, want_nu);
    // P(|T| > t) is the beta's lower tail in z.
    let (log_tail, d) = if lower {
        (beta.log_upper, beta.d_upper)
    } else {
        (beta.log_lower, beta.d_lower)
    };
    let d_nu = if want_nu {
        0.5 * d[1] + d[0] * z * w / nu
    } else {
        0.0
    };
    let sign = if lower { 1.0 } else { -1.0 };
    let slope = if w.is_normal() {
        // From the beta function's own variable partial and dz/d ln t =
        // -2 z w, without the difference of two huge logarithms that f / F
        // from the log density needs far out in the tail, and without
        // z / t, which underflows at z = 1e-240, t = 1e120.
        let log_dlnt = (d[0] * z).abs().ln() + LN_2 + w.ln();
        TSlope {
            sign,
            log_dt: log_dlnt - log_t,
            log_dlnt,
        }
    } else {
        // The density of |T| is 2 f(t).
        let (log_density, _) = student_t(t, nu, 0.0, 1.0, false);
        let log_dt = LN_2 + log_density - log_tail;
        TSlope {
            sign,
            log_dt,
            log_dlnt: log_dt + log_t,
        }
    };
    (log_tail, slope, d_nu)
}

/// The derivative of a function of `t = x / sigma` with respect to `t`
/// and to `ln t`, as a sign and the logarithms of their magnitudes. Either
/// can overflow or underflow where the partials with respect to `x` and
/// `sigma` do not (`1 / t` at `t = 1e-310`; `2 f(0) t` at `t = 1e-400`),
/// and `exp` of a large logarithm magnifies its rounding (by 700 times at
/// `ln 1e-300`), so [`TSlope::partials`] divides whichever is representable
/// and nearer 1.
#[derive(Debug, Clone, Copy)]
struct TSlope {
    sign: f64,
    log_dt: f64,
    log_dlnt: f64,
}

impl TSlope {
    /// The partials with respect to `x` and `sigma`: `d/dt / sigma` (or
    /// `d/d ln t / x`) and `-d/d ln t / sigma`.
    fn partials(self, x: f64, sigma: f64) -> [f64; 2] {
        let (dt, dlnt) = (self.log_dt.exp(), self.log_dlnt.exp());
        let d_x =
            if dt.is_normal() && (!dlnt.is_normal() || self.log_dt.abs() <= self.log_dlnt.abs()) {
                dt / sigma
            } else if dlnt.is_normal() {
                dlnt / x
            } else {
                (self.log_dlnt - x.ln()).exp()
            };
        let d_sigma = if dlnt.is_normal() {
            dlnt / sigma
        } else {
            (self.log_dlnt - sigma.ln()).exp()
        };
        [self.sign * d_x, -self.sign * d_sigma]
    }
}

/// The half Student's t distribution on `[0, inf)` with `nu` degrees of
/// freedom and scale `sigma`: the absolute value of a `StudentT(nu, 0,
/// sigma)` variable.
#[derive(Debug, Clone, Copy)]
pub struct HalfStudentT;

impl HalfStudentT {
    vectorized! {
        /// `ln HalfStudentT(x | nu, sigma)`, summed over the broadcast
        /// elements; `-inf` for negative `x`.
        fn lpdf(x: X / MX, nu: Nu / MNu, sigma: S / MS) {
            reduce("HalfStudentT::lpdf", [x.operand(), nu.operand(), sigma.operand()], [],
                |[], [x, nu, sigma], [_, want_nu, _]| {
                    if !positive(nu) || !positive(sigma) {
                        return invalid();
                    }
                    if x < 0.0 {
                        return outside();
                    }
                    let (value, [dx, _, ds, dnu]) = student_t(x, nu, 0.0, sigma, want_nu);
                    (LN_2 + value, [dx, dnu, ds])
                })
        }
    }

    vectorized! {
        /// `ln P(X <= x) = ln I_w(1 / 2, nu / 2)` with `w = t^2 / (nu +
        /// t^2)` and `t = x / sigma`, summed over the broadcast elements.
        /// Both tails come from the incomplete beta function directly, not
        /// as `1 - 2 P(T > t)`.
        fn lcdf(x: X / MX, nu: Nu / MNu, sigma: S / MS) {
            reduce("HalfStudentT::lcdf", [x.operand(), nu.operand(), sigma.operand()], [],
                |[], [x, nu, sigma], [_, want_nu, _]| {
                    if !positive(nu) || !positive(sigma) || x.is_nan() {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return outside();
                    }
                    if x == f64::INFINITY {
                        return flat(0.0);
                    }
                    let (t, log_t) = (x / sigma, x.ln() - sigma.ln());
                    let (log_cdf, slope, dnu) = half_student_t_tail(t, log_t, nu, want_nu, true);
                    let [d_x, d_sigma] = slope.partials(x, sigma);
                    (log_cdf, [d_x, dnu, d_sigma])
                })
        }
    }

    vectorized! {
        /// `ln P(X > x) = ln I_z(nu / 2, 1 / 2)` with `z = nu / (nu + t^2)`,
        /// summed over the broadcast elements.
        fn lccdf(x: X / MX, nu: Nu / MNu, sigma: S / MS) {
            reduce("HalfStudentT::lccdf", [x.operand(), nu.operand(), sigma.operand()], [],
                |[], [x, nu, sigma], [_, want_nu, _]| {
                    if !positive(nu) || !positive(sigma) || x.is_nan() {
                        return invalid();
                    }
                    if x <= 0.0 {
                        return flat(0.0);
                    }
                    if x == f64::INFINITY {
                        return outside();
                    }
                    let (t, log_t) = (x / sigma, x.ln() - sigma.ln());
                    let (log_ccdf, slope, dnu) = half_student_t_tail(t, log_t, nu, want_nu, false);
                    let [d_x, d_sigma] = slope.partials(x, sigma);
                    (log_ccdf, [d_x, dnu, d_sigma])
                })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(nu: f64, sigma: f64, rng: &mut G) -> Result<f64, String> {
        require(
            positive(nu),
            "HalfStudentT::sample",
            "nu must be finite and positive",
        )?;
        require(
            positive(sigma),
            "HalfStudentT::sample",
            "sigma must be finite and positive",
        )?;
        let t: f64 = rand_distr::StudentT::new(nu)
            .map_err(|e| format!("HalfStudentT::sample: {e}"))?
            .sample(rng);
        Ok(sigma * t.abs())
    }
}
