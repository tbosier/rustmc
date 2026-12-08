//! The regularized incomplete gamma and beta functions, on the log scale,
//! with their derivatives with respect to the variable and to the shape
//! parameters.
//!
//! The values follow the classical regions (Numerical Recipes, 3rd ed.,
//! sections 6.2 and 6.4): the power series for the lower gamma tail below
//! `x = a + 1` and Legendre's continued fraction for the upper tail above
//! it; for the beta function, the continued fraction for whichever tail
//! lies below the mean, by the symmetry `I_x(a, b) = 1 - I_{1-x}(b, a)`,
//! evaluated by the modified Lentz method. The prefactors `x^a e^-x /
//! Γ(a + 1)` and `x^a (1 - x)^b / B(a, b)` are taken in Loader's
//! saddle-point form (`special::ln_poisson_raw`, `special::ln_binomial_raw`)
//! so large shapes do not lose them to cancellation, and everything is kept
//! as a logarithm, so a tail far below the underflow threshold is still
//! returned to full precision.
//!
//! The shape derivatives differentiate the same series and continued
//! fractions in forward mode: every quantity in the iteration carries its
//! derivative with respect to the shapes (a dual number), and the iteration
//! stops only when both the value and the derivatives have converged. For
//! the continued fractions this is the approach of Boik and Robison-Cox,
//! "Derivatives of the incomplete beta function", Journal of Statistical
//! Software 3(1), 1998, who differentiate the recurrences for the
//! convergents; differentiating Lentz's recurrence instead gives the
//! derivative of the same convergents. The derivative of a convergent
//! converges to the derivative of the limit for these fractions (Boik and
//! Robison-Cox, section 3), and the tests compare the results with mpmath's
//! numerical derivatives at 60 digits.
//!
//! Both tails are returned. The one the series or continued fraction
//! gives keeps its relative precision, however small; the other is `ln_1p`
//! of minus it. The regions make the direct tail the smaller one except at
//! shapes well below 1, where it can be the one near 1 and the complement
//! keeps only about 1e-14 absolute (see the module docs of `dist`).
//! Iteration counts grow with the shape near the mean, roughly like its
//! cube root: the beta continued fraction at `a = b`, `x = 1/2` stops after
//! 26 steps at a shape of 1e2, 526 at 1e6 and 10,696 at 1e10 (measured,
//! value only). Past `MAX_ITERATIONS` the result is NaN.

use super::special::{digamma, ln_binomial_raw, ln_poisson_raw};
use std::ops::{Add, Div, Mul, Sub};

const MAX_ITERATIONS: usize = 1_000_000;
const EPS: f64 = f64::EPSILON;
const TINY: f64 = 1e-300;

/// A value with its derivatives with respect to `N` parameters.
#[derive(Debug, Clone, Copy)]
struct Dual<const N: usize> {
    v: f64,
    d: [f64; N],
}

impl<const N: usize> Dual<N> {
    fn constant(v: f64) -> Self {
        Dual { v, d: [0.0; N] }
    }
    fn variable(v: f64, i: usize) -> Self {
        let mut d = [0.0; N];
        d[i] = 1.0;
        Dual { v, d }
    }
    fn recip(self) -> Self {
        let r = 1.0 / self.v;
        Dual {
            v: r,
            d: self.d.map(|d| -d * r * r),
        }
    }
    /// The derivatives of `ln self`.
    fn log_derivatives(self) -> [f64; N] {
        self.d.map(|d| d / self.v)
    }
    /// Lentz's guard against a zero denominator.
    fn guard(self) -> Self {
        if self.v.abs() < TINY {
            Dual::constant(TINY)
        } else {
            self
        }
    }
}

impl<const N: usize> Add for Dual<N> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Dual {
            v: self.v + o.v,
            d: std::array::from_fn(|i| self.d[i] + o.d[i]),
        }
    }
}

impl<const N: usize> Sub for Dual<N> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Dual {
            v: self.v - o.v,
            d: std::array::from_fn(|i| self.d[i] - o.d[i]),
        }
    }
}

impl<const N: usize> Mul for Dual<N> {
    type Output = Self;
    // The product rule.
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn mul(self, o: Self) -> Self {
        Dual {
            v: self.v * o.v,
            d: std::array::from_fn(|i| self.d[i] * o.v + self.v * o.d[i]),
        }
    }
}

impl<const N: usize> Div for Dual<N> {
    type Output = Self;
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, o: Self) -> Self {
        self * o.recip()
    }
}

impl<const N: usize> Add<f64> for Dual<N> {
    type Output = Self;
    fn add(self, o: f64) -> Self {
        Dual {
            v: self.v + o,
            d: self.d,
        }
    }
}

impl<const N: usize> Mul<f64> for Dual<N> {
    type Output = Self;
    fn mul(self, o: f64) -> Self {
        Dual {
            v: self.v * o,
            d: self.d.map(|d| d * o),
        }
    }
}

/// Whether a factor `del` multiplying a running product `h` has converged
/// in value and in every derivative.
fn converged<const N: usize>(del: Dual<N>, h: Dual<N>) -> bool {
    (del.v - 1.0).abs() < EPS
        && (0..N).all(|i| (del.d[i] / del.v).abs() <= EPS * (h.d[i] / h.v).abs().max(1.0))
}

/// Both tails of a distribution on the log scale, with the derivatives of
/// each logarithm with respect to `N` parameters.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Tails<const N: usize> {
    /// `ln P(X <= x)`.
    pub(crate) log_lower: f64,
    /// `ln P(X > x)`.
    pub(crate) log_upper: f64,
    pub(crate) d_lower: [f64; N],
    pub(crate) d_upper: [f64; N],
}

impl<const N: usize> Tails<N> {
    fn nan() -> Self {
        Tails {
            log_lower: f64::NAN,
            log_upper: f64::NAN,
            d_lower: [f64::NAN; N],
            d_upper: [f64::NAN; N],
        }
    }

    fn limit(lower_is_one: bool) -> Self {
        let (log_lower, log_upper) = if lower_is_one {
            (0.0, f64::NEG_INFINITY)
        } else {
            (f64::NEG_INFINITY, 0.0)
        };
        Tails {
            log_lower,
            log_upper,
            d_lower: [0.0; N],
            d_upper: [0.0; N],
        }
    }

    /// Both tails from the logarithm of the smaller one (`small_is_lower`
    /// says which) and its derivatives: the other is `ln_1p(-small)`, and
    /// `d ln(1 - s) = -s / (1 - s) d ln s`.
    pub(crate) fn from_small(log_small: f64, d_small: [f64; N], small_is_lower: bool) -> Self {
        let small = log_small.exp();
        let log_large = (-small).ln_1p();
        let ratio = -(log_small - log_large).exp();
        let d_large = d_small.map(|d| ratio * d);
        if small_is_lower {
            Tails {
                log_lower: log_small,
                log_upper: log_large,
                d_lower: d_small,
                d_upper: d_large,
            }
        } else {
            Tails {
                log_lower: log_large,
                log_upper: log_small,
                d_lower: d_large,
                d_upper: d_small,
            }
        }
    }
}

/// The regularized incomplete gamma function: `P(a, x)` (lower) and
/// `Q(a, x)` (upper) for `a > 0`, `x >= 0`, with derivatives with respect
/// to `[x, a]`. The `a` derivatives are computed only if `want_a`.
pub(crate) fn gamma_tails(a: f64, x: f64, want_a: bool) -> Tails<2> {
    if a.is_nan() || a <= 0.0 || x.is_nan() || a == f64::INFINITY {
        return Tails::nan();
    }
    if x <= 0.0 {
        return Tails::limit(false);
    }
    if x == f64::INFINITY {
        return Tails::limit(true);
    }
    // ln(x^a e^-x / Γ(a + 1)), and the log density x^(a-1) e^-x / Γ(a).
    let log_poisson = ln_poisson_raw(a, x);
    let log_density = log_poisson + a.ln() - x.ln();
    if x < a + 1.0 {
        // P = x^a e^-x / Γ(a + 1) * sum_n x^n / ((a + 1) ... (a + n)).
        let ad = Dual::<1>::variable(a, 0);
        let mut term = Dual::<1>::constant(1.0);
        let mut sum = term;
        let mut done = false;
        for n in 1..MAX_ITERATIONS {
            term = term * (ad + n as f64).recip() * x;
            sum = sum + term;
            if term.v <= EPS * sum.v
                && (!want_a || term.d[0].abs() <= EPS * sum.d[0].abs().max(sum.v))
            {
                done = true;
                break;
            }
        }
        if !done {
            return Tails::nan();
        }
        let log_lower = log_poisson + sum.v.ln();
        let da = if want_a {
            x.ln() - digamma(a + 1.0) + sum.log_derivatives()[0]
        } else {
            0.0
        };
        let dx = (log_density - log_lower).exp();
        Tails::from_small(log_lower, [dx, da], true)
    } else {
        // Q = x^a e^-x / Γ(a) * 1 / (x + 1 - a - 1 (1 - a) / (x + 3 - a - ...)).
        let ad = Dual::<1>::variable(a, 0);
        let mut b = (ad * -1.0) + (x + 1.0);
        let mut c = Dual::<1>::constant(1.0 / TINY);
        let mut d = b.guard().recip();
        let mut h = d;
        let mut done = false;
        for i in 1..MAX_ITERATIONS {
            let i = i as f64;
            // a_i = -i (i - a), with derivative i.
            let an = (ad * -1.0 + i) * -i;
            b = b + 2.0;
            d = (an * d + b).guard().recip();
            c = (b + an / c).guard();
            let del = d * c;
            h = h * del;
            if converged(del, h) || (!want_a && (del.v - 1.0).abs() < EPS) {
                done = true;
                break;
            }
        }
        if !done {
            return Tails::nan();
        }
        let log_upper = log_poisson + a.ln() + h.v.ln();
        let da = if want_a {
            x.ln() - digamma(a) + h.log_derivatives()[0]
        } else {
            0.0
        };
        let dx = -(log_density - log_upper).exp();
        Tails::from_small(log_upper, [dx, da], false)
    }
}

/// The continued fraction of `I_x(a, b)` (Numerical Recipes' `betacf`),
/// with derivatives with respect to `[a, b]`.
fn beta_fraction(a: f64, b: f64, x: f64, want: bool) -> Option<Dual<2>> {
    let a = Dual::<2>::variable(a, 0);
    let b = Dual::<2>::variable(b, 1);
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a + -1.0;
    let one = Dual::<2>::constant(1.0);
    let mut c = one;
    let mut d = (one - qab * x / qap).guard().recip();
    let mut h = d;
    for m in 1..MAX_ITERATIONS {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = (b + -m) * (m * x) / ((qam + m2) * (a + m2));
        d = (one + aa * d).guard().recip();
        c = (one + aa / c).guard();
        h = h * d * c;
        let aa = (a + m) * (qab + m) * -x / ((a + m2) * (qap + m2));
        d = (one + aa * d).guard().recip();
        c = (one + aa / c).guard();
        let del = d * c;
        h = h * del;
        if converged(del, h) || (!want && (del.v - 1.0).abs() < EPS) {
            return Some(h);
        }
    }
    None
}

/// The regularized incomplete beta function `I_x(a, b)` (lower) and
/// `1 - I_x(a, b)` (upper) for `a, b > 0`, with `y = 1 - x` given
/// separately so a caller who has it more precisely than `1 - x` keeps
/// it. Derivatives are with respect to `[x, a, b]`; those with respect to
/// the shapes are computed only if `want_shapes`.
pub(crate) fn beta_tails(a: f64, b: f64, x: f64, y: f64, want_shapes: bool) -> Tails<3> {
    if !(a > 0.0 && b > 0.0) || x.is_nan() || y.is_nan() || a == f64::INFINITY || b == f64::INFINITY
    {
        return Tails::nan();
    }
    if x <= 0.0 {
        return Tails::limit(false);
    }
    if y <= 0.0 {
        return Tails::limit(true);
    }
    // ln(x^a y^b / B(a, b)) = ln(ab / (a + b)) + ln(C(a + b, a) x^a y^b).
    let log_prefix = a.ln() + b.ln() - (a + b).ln() + ln_binomial_raw(a, a + b, x, y);
    let log_density = log_prefix - x.ln() - y.ln();
    let (dpre_a, dpre_b) = if want_shapes {
        let total = digamma(a + b);
        (x.ln() - digamma(a) + total, y.ln() - digamma(b) + total)
    } else {
        (0.0, 0.0)
    };
    if x < (a + 1.0) / (a + b + 2.0) {
        let Some(cf) = beta_fraction(a, b, x, want_shapes) else {
            return Tails::nan();
        };
        let log_lower = log_prefix + cf.v.ln() - a.ln();
        let [cf_a, cf_b] = cf.log_derivatives();
        let d = [
            (log_density - log_lower).exp(),
            if want_shapes {
                dpre_a + cf_a - 1.0 / a
            } else {
                0.0
            },
            if want_shapes { dpre_b + cf_b } else { 0.0 },
        ];
        Tails::from_small(log_lower, d, true)
    } else {
        let Some(cf) = beta_fraction(b, a, y, want_shapes) else {
            return Tails::nan();
        };
        let log_upper = log_prefix + cf.v.ln() - b.ln();
        // The fraction's parameters are (b, a): its first derivative is b's.
        let [cf_b, cf_a] = cf.log_derivatives();
        let d = [
            -(log_density - log_upper).exp(),
            if want_shapes { dpre_a + cf_a } else { 0.0 },
            if want_shapes {
                dpre_b + cf_b - 1.0 / b
            } else {
                0.0
            },
        ];
        Tails::from_small(log_upper, d, false)
    }
}
