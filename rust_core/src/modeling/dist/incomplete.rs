//! The regularized incomplete gamma and beta functions, on the log scale,
//! with their derivatives with respect to the variable and to the shape
//! parameters.
//!
//! The values use the series and continued fractions of Numerical Recipes
//! (3rd ed., sections 6.2 and 6.4) in its regions, without the quadrature
//! that edition switches to at large shapes: the power series for the
//! lower gamma tail below `x = a + 1` and Legendre's continued fraction for
//! the upper tail above it; for the beta function, the continued fraction
//! for the lower tail below `x = (a + 1) / (a + b + 2)` and for the upper
//! tail above it, by the symmetry `I_x(a, b) = 1 - I_{1-x}(b, a)`, both
//! evaluated by the modified Lentz method. The prefactors `x^a e^-x /
//! Γ(a + 1)` and `x^a (1 - x)^b / B(a, b)` are taken in Loader's
//! saddle-point form (`special::ln_poisson_raw`,
//! `special::ln_binomial_split`) so large shapes do not lose them to
//! cancellation, and everything is kept as a logarithm, so a tail far
//! below the underflow threshold is still returned to full precision.
//!
//! The shape derivatives differentiate the same series and continued
//! fractions in forward mode: every quantity in the iteration carries its
//! derivative with respect to the shapes (a dual number), and the iteration
//! stops only when both the value and the derivatives have settled. Boik
//! and Robison-Cox, "Derivatives of the incomplete beta function", Journal
//! of Statistical Software 3(1), 1998, differentiate the recurrences for the
//! convergents; differentiating Lentz's recurrence instead gives the
//! derivatives of the same convergents. That these converge to the
//! derivatives of the limit is not proved here: the tests compare them with
//! mpmath's numerical derivatives at 60 and 100 digits.
//!
//! Both tails are returned. The one the series or continued fraction
//! gives keeps its relative precision, however small; the other is `ln_1p`
//! of minus it, which keeps its relative precision while it is not small
//! and loses about `eps / c` of it at a value `c`. The direct tail is not
//! always the smaller: `P(2, 2.9) = 0.79` is summed directly and its
//! complement is 0.21, and `Q(1, 1.99) = 0.137` is a complement too. At
//! shapes well below 1 the direct tail can be the one near 1, and the
//! complement keeps only about 1e-14 absolute (see the module docs of
//! `dist`).
//!
//! The number of steps grows with the shape near the mean. The gamma
//! series there takes a number growing like `sqrt(a)`, passes
//! `MAX_ITERATIONS` between shapes of 1e10 and 2e10, and returns NaN from
//! there up. The beta continued fraction at `a = b`, `x = 1/2` still
//! settles at 1e12 (measured once).

use super::special::{digamma, digamma_shift, ln_binomial_split, ln_poisson_raw};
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

/// Whether the derivatives of a factor `del` multiplying a running product
/// `h` have settled relative to those of `h`.
fn derivatives_settled<const N: usize>(del: Dual<N>, h: Dual<N>) -> bool {
    (0..N).all(|i| (del.d[i] / del.v).abs() <= EPS * (h.d[i] / h.v).abs().max(1.0))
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

    /// Replaces the derivatives with respect to the variable (index 0) by
    /// `f / F` and `-f / (1 - F)` from the log density, which keeps them
    /// finite where the ratio in [`Tails::from_small`] would overflow
    /// first (a variable near the bottom of the range).
    pub(crate) fn with_variable_slopes(mut self, log_density: f64) -> Self {
        self.d_lower[0] = (log_density - self.log_lower).exp();
        self.d_upper[0] = -(log_density - self.log_upper).exp();
        self
    }

    /// Both tails from the logarithm of one of them (`small_is_lower` says
    /// which; it is the smaller one except in the gamma series, which
    /// gives `P` on its whole region) and its derivatives: the other is
    /// `ln_1p(-small)`, and
    /// `d ln(1 - s) = -s / (1 - s) d ln s`.
    pub(crate) fn from_small(log_small: f64, d_small: [f64; N], small_is_lower: bool) -> Self {
        // A probability cannot exceed 1; at shapes far below 1 the direct
        // tail can round just above it. (f64::min would turn a NaN into 0,
        // a certainty.)
        let log_small = if log_small > 0.0 { 0.0 } else { log_small };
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
/// to `[ln x, a]` (the `a` ones only if `want_a`), and the logarithms of
/// the magnitudes of the two `ln x` derivatives, `ln(x f / P)` and
/// `ln(x f / Q)`. A caller whose argument `u` enters as a power of `x`
/// takes its partial as `exp(log_slope - ln u)`, which neither overflows
/// where `d/dx` does (`a / x` at a tiny `x`) nor underflows where `d/d ln
/// x` does (`x f / Q` at `x = 1e-200`, while `f / Q` is 1e-299).
pub(crate) fn gamma_tails(a: f64, x: f64, want_a: bool) -> (Tails<2>, [f64; 2]) {
    if a.is_nan() || a <= 0.0 || x.is_nan() || a == f64::INFINITY {
        return (Tails::nan(), [f64::NAN; 2]);
    }
    if x <= 0.0 {
        return (Tails::limit(false), [f64::NEG_INFINITY; 2]);
    }
    if x == f64::INFINITY {
        return (Tails::limit(true), [f64::NEG_INFINITY; 2]);
    }
    // ln(x^a e^-x / Γ(a + 1)), and ln(x f(x)) for the density f(x) =
    // x^(a-1) e^-x / Γ(a).
    let log_poisson = ln_poisson_raw(a, x);
    let log_x_density = log_poisson + a.ln();
    if x < a + 1.0 {
        // P = x^a e^-x / Γ(a + 1) * sum_n x^n / ((a + 1) ... (a + n)).
        let ad = Dual::<1>::variable(a, 0);
        let mut term = Dual::<1>::constant(1.0);
        let mut sum = term;
        let mut done = false;
        for n in 1..MAX_ITERATIONS {
            term = term * (ad + n as f64).recip() * x;
            sum = sum + term;
            // The terms shrink by at least `rho` from here on, so the rest of
            // the sum is at most term rho / (1 - rho); near the mean of a
            // large shape `rho` is near 1, and stopping at the first term
            // below eps left 3.8e-14 in ln P(1e6, 1e6).
            let rho = x / (a + n as f64 + 1.0);
            if rho < 1.0
                && term.v * rho <= EPS * sum.v * (1.0 - rho)
                && (!want_a || term.d[0].abs() <= EPS * sum.d[0].abs().max(sum.v))
            {
                done = true;
                break;
            }
        }
        if !done {
            return (Tails::nan(), [f64::NAN; 2]);
        }
        let log_lower = log_poisson + sum.v.ln();
        let da = if want_a {
            x.ln() - digamma(a + 1.0) + sum.log_derivatives()[0]
        } else {
            0.0
        };
        // d ln P / d ln x = x f / P = a / sum, with no difference of large
        // logarithms.
        let log_slope_lower = a.ln() - sum.v.ln();
        let mut tails = Tails::from_small(log_lower, [log_slope_lower.exp(), da], true);
        let log_slope_upper = log_x_density - tails.log_upper;
        tails.d_upper[0] = -log_slope_upper.exp();
        (tails, [log_slope_lower, log_slope_upper])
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
            // <=, as Numerical Recipes: at x = 1.1e308, b + 2 rounds to b and
            // del stays at 1 + 2^-52.
            if (del.v - 1.0).abs() <= EPS && (!want_a || derivatives_settled(del, h)) {
                done = true;
                break;
            }
        }
        if !done {
            return (Tails::nan(), [f64::NAN; 2]);
        }
        let log_upper = log_poisson + a.ln() + h.v.ln();
        let da = if want_a {
            x.ln() - digamma(a) + h.log_derivatives()[0]
        } else {
            0.0
        };
        // d ln Q / d ln x = -x f / Q = -1 / h.
        let log_slope_upper = -h.v.ln();
        let mut tails = Tails::from_small(log_upper, [-log_slope_upper.exp(), da], false);
        let log_slope_lower = log_x_density - tails.log_lower;
        tails.d_lower[0] = log_slope_lower.exp();
        (tails, [log_slope_lower, log_slope_upper])
    }
}

/// The continued fraction of `I_x(a, b)` (Numerical Recipes' `betacf`),
/// with derivatives with respect to `[a, b]`, for `x` given with its
/// complement `y = 1 - x`.
///
/// With `x` near 1 and `a` large, the odd steps of Lentz's recurrence form
/// `1 - r x` with `r = (a + m)(a + b + m) / ((a + 2m)(a + 2m + 1))` near 1,
/// and lose about `eps / (1 - r x)` of relative precision per step, which
/// reached 4e-8 in a Student's t at `nu = 1e16` and 5e-6 in a negative
/// binomial at a size of 1e12. For `x > 1/2` those steps are written as
/// `(1 - r) + r y` instead, with `1 - r` from its expanded numerator, and
/// take `c - 1` and `d - 1` from the even step before them, so `1 + aa d`
/// near 0 is formed without cancelling.
fn beta_fraction(a: f64, b: f64, x: f64, y: f64, want: bool) -> Option<Dual<2>> {
    let a = Dual::<2>::variable(a, 0);
    let b = Dual::<2>::variable(b, 1);
    let near_one = x > 0.5;
    let one = Dual::<2>::constant(1.0);
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a + -1.0;
    // 1 - (a + b) x / (a + 1) = ((1 - b) + (a + b) y) / (a + 1).
    let first = if near_one {
        ((one - b) + qab * y) / qap
    } else {
        one - qab * x / qap
    };
    let mut d = first.guard().recip();
    let mut c = one;
    let mut h = d;
    for m in 1..MAX_ITERATIONS {
        let m = m as f64;
        let m2 = 2.0 * m;
        // Even step, keeping d' - 1 = -aa d d' and c' - 1 = aa / c for the
        // odd step.
        let aa = (b + -m) * (m * x) / ((qam + m2) * (a + m2));
        let d_new = (one + aa * d).guard().recip();
        let dm1 = (aa * d * d_new) * -1.0;
        let cm1 = aa / c;
        c = (one + cm1).guard();
        d = d_new;
        h = h * d * c;
        // Odd step, aa = -r x.
        let denominator = (a + m2) * (qap + m2);
        let r = (a + m) * (qab + m) / denominator;
        let aa = r * -x;
        let (d_den, c_new) = if near_one {
            // 1 - r = (a (2m + 1 - b) + m (3m + 2 - b)) / denominator.
            let one_minus_r =
                (a * ((one * (m2 + 1.0)) - b) + (one * (3.0 * m + 2.0) - b) * m) / denominator;
            let g = one_minus_r + r * y;
            // 1 + aa d = 1 - r x (1 + (d - 1)), and c + aa = (c - 1) + (1 - r x).
            (g - r * x * dm1, (g + cm1) / c)
        } else {
            (one + aa * d, one + aa / c)
        };
        d = d_den.guard().recip();
        c = c_new.guard();
        let del = d * c;
        h = h * del;
        // The distance of del from 1 directly: formed from c - 1 and d - 1
        // it rounds to the size of those (1.8e-12 at nu = 1e6) and reads
        // as settled early.
        if (del.v - 1.0).abs() <= EPS && (!want || derivatives_settled(del, h)) {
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
    // The logarithm of the larger of x and y through ln_1p of the smaller,
    // which is the one given precisely.
    let log_x = if x > 0.5 { (-y).ln_1p() } else { x.ln() };
    let log_y = if y > 0.5 { (-x).ln_1p() } else { y.ln() };
    let total = a + b;
    // ln(x^a y^b / B(a, b)) = ln(ab / (a + b)) + ln(C(a + b, a) x^a y^b),
    // with a and b passed separately so neither is lost to a + b.
    let log_prefix = a.ln() + b.ln() - total.ln() + ln_binomial_split(a, b, x, y);
    let log_density = log_prefix - log_x - log_y;
    // The prefactor's shape derivatives are ln x - ψ(a) + ψ(a + b) and
    // ln y - ψ(b) + ψ(a + b). The continued fraction's tail also divides by
    // its first shape, and -ψ(a) - 1/a is -ψ(a + 1); taking the digamma
    // differences whole avoids cancelling large terms (a large shape, or
    // the 1/a of a tiny one).
    // x < (a + 1) / (a + b + 2), tested on y where x is near 1: both sides
    // can round to 1 (nu = 1e20 in a Student's t), while y keeps its value.
    let lower_region = if x > 0.5 {
        y > (b + 1.0) / (total + 2.0)
    } else {
        x < (a + 1.0) / (total + 2.0)
    };
    if lower_region {
        let Some(cf) = beta_fraction(a, b, x, y, want_shapes) else {
            return Tails::nan();
        };
        let log_lower = log_prefix + cf.v.ln() - a.ln();
        let [cf_a, cf_b] = cf.log_derivatives();
        let d = [
            // density / I = a / (x y cf).
            (a.ln() - log_x - log_y - cf.v.ln()).exp(),
            if want_shapes {
                log_x + digamma_shift(a + 1.0, b - 1.0, total) + cf_a
            } else {
                0.0
            },
            if want_shapes {
                log_y + digamma_shift(b, a, total) + cf_b
            } else {
                0.0
            },
        ];
        let mut tails = Tails::from_small(log_lower, d, true);
        tails.d_upper[0] = -(log_density - tails.log_upper).exp();
        tails
    } else {
        let Some(cf) = beta_fraction(b, a, y, x, want_shapes) else {
            return Tails::nan();
        };
        let log_upper = log_prefix + cf.v.ln() - b.ln();
        // The fraction's parameters are (b, a): its first derivative is b's.
        let [cf_b, cf_a] = cf.log_derivatives();
        let d = [
            -(b.ln() - log_x - log_y - cf.v.ln()).exp(),
            if want_shapes {
                log_x + digamma_shift(a, b, total) + cf_a
            } else {
                0.0
            },
            if want_shapes {
                log_y + digamma_shift(b + 1.0, a - 1.0, total) + cf_b
            } else {
                0.0
            },
        ];
        let mut tails = Tails::from_small(log_upper, d, false);
        tails.d_lower[0] = (log_density - tails.log_lower).exp();
        tails
    }
}
