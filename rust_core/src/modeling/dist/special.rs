//! Special functions the distributions need to full double precision.
//!
//! `crate::numerics::ln_gamma` is a six-term Lanczos approximation, off by
//! up to about 4e-13 relative (3e-11 absolute near 30), and
//! `crate::numerics::digamma` by up to 2.4e-10 absolute below 8. Both are
//! fine for the graph evaluator; a normalizing constant here should be as
//! good as the rest of the density, so these step the argument up to 16 and
//! use the Stirling series there, where its first omitted term is below
//! 2e-17 relative.

const HALF_LN_TAU: f64 = 0.918_938_533_204_672_8;

/// `ln Γ(x) - ((x - 1/2) ln x - x + ln(2π)/2)`, Stirling's remainder, for
/// `x >= 16`: the series through `x^-9`, whose first omitted term
/// (`691 / 360360 x^-11`) is below 1.1e-16 there.
pub(crate) fn stirling_remainder(x: f64) -> f64 {
    debug_assert!(x >= 16.0 || x.is_nan());
    let inverse = 1.0 / x;
    let square = inverse * inverse;
    inverse
        * (1.0 / 12.0
            + square
                * (-1.0 / 360.0
                    + square * (1.0 / 1260.0 + square * (-1.0 / 1680.0 + square / 1188.0))))
}

/// `ln Γ(x)` for `x > 0`, to a few ulp where the value is not near zero
/// (and to about 1e-15 absolute near the zeros at 1 and 2). `+inf` at and
/// below 0 and at `+inf`, NaN for NaN.
pub(crate) fn ln_gamma(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 || x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x >= 16.0 {
        return (x - 0.5) * x.ln() - x + HALF_LN_TAU + stirling_remainder(x);
    }
    // Γ(x) = Γ(x + n) / (x (x + 1) ... (x + n - 1)), with x + n in [16, 17).
    let mut shifted = x;
    let mut product = 1.0;
    while shifted < 16.0 {
        product *= shifted;
        shifted += 1.0;
    }
    let stirling =
        (shifted - 0.5) * shifted.ln() - shifted + HALF_LN_TAU + stirling_remainder(shifted);
    if product.is_finite() && product > 0.0 && product >= f64::MIN_POSITIVE {
        stirling - product.ln()
    } else {
        // A subnormal x: the product underflows to a subnormal or zero.
        let mut log_product = x.ln();
        let mut y = x + 1.0;
        while y < 16.0 {
            log_product += y.ln();
            y += 1.0;
        }
        stirling - log_product
    }
}

/// The digamma function ψ(x) for `x > 0`, to about 1e-15 absolute.
/// NaN at and below 0 (the distributions never ask for it there).
pub(crate) fn digamma(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    let mut x = x;
    let mut result = 0.0;
    while x < 16.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let r2 = 1.0 / (x * x);
    // ln x - 1/(2x) - sum B_2k / (2k x^2k), through B_10; the first omitted
    // term, 691 / 32760 x^-12, is below 1e-16 at 16.
    result + x.ln()
        - 0.5 / x
        - r2 * (1.0 / 12.0
            - r2 * (1.0 / 120.0 - r2 * (1.0 / 252.0 - r2 * (1.0 / 240.0 - r2 / 132.0))))
}

/// `ψ(x + h) - ψ(x)` for `x > 0` and `x + h > 0`, without the cancellation
/// of the direct difference when `x` is large and `h` small next to it (at
/// `x = 1e12` each digamma is 27.6, so the direct difference has an
/// absolute error near 4e-15, while the difference itself is about
/// `h / x`). From 50 up, the asymptotic series of both terms, with their
/// logarithms combined as `ln_1p(h / x)`; the first omitted term is below
/// 1e-22 there. `y` is `x + h` as the caller best has it, for the direct
/// difference below 50 (`(a + 1) + (b - 1)` would lose a tiny `b`).
pub(crate) fn digamma_shift(x: f64, h: f64, y: f64) -> f64 {
    if !(x >= 50.0 && y >= 50.0) || !y.is_finite() {
        return digamma(y) - digamma(x);
    }
    let tail = |x: f64| {
        let r2 = 1.0 / (x * x);
        r2 * (1.0 / 12.0
            - r2 * (1.0 / 120.0 - r2 * (1.0 / 252.0 - r2 * (1.0 / 240.0 - r2 / 132.0))))
    };
    (h / x).ln_1p() + 0.5 * h / (x * y) - (tail(y) - tail(x))
}

/// `ln Γ(1 + a)` for `0 <= a < 0.01`, from its Taylor series `-γ a +
/// sum_k (-1)^k ζ(k) a^k / k`, which keeps its relative precision where
/// `ln_gamma(1 + a)` keeps only about 1e-14 absolute (and loses `a` to the
/// rounding of `1 + a` below 1e-16). Above 0.01, `ln_gamma(1 + a)`.
pub(crate) fn ln_gamma_1p(a: f64) -> f64 {
    if !(0.0..0.01).contains(&a) {
        return ln_gamma(1.0 + a);
    }
    // ζ(2) to ζ(10); the first omitted term is below a^11 / 11 < 1e-23.
    const ZETA: [f64; 9] = [
        1.644_934_066_848_226_4,
        1.202_056_903_159_594_3,
        1.082_323_233_711_138_2,
        1.036_927_755_143_37,
        1.017_343_061_984_449,
        1.008_349_277_381_922_8,
        1.004_077_356_197_944_3,
        1.002_008_392_826_082_2,
        1.000_994_575_127_818_1,
    ];
    const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
    let mut sum = 0.0;
    for (i, &zeta) in ZETA.iter().enumerate().rev() {
        let k = (i + 2) as f64;
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        sum = sum * a + sign * zeta / k;
    }
    // sum is now sum_k (-1)^k ζ(k) a^(k-2) / k.
    a * (-EULER_GAMMA + a * sum)
}

/// `ln B(a, b) = ln Γ(a) + ln Γ(b) - ln Γ(a + b)` for positive `a` and `b`,
/// without the cancellation the direct sum suffers when either is large
/// (`ln Γ(1e10)` is 2.2e11, so the direct sum loses everything below 1e-5).
///
/// The method is R's `lbeta` (nmath/lbeta.c, after the SLATEC routine
/// DLBETA): with `p <= q`, both at least 16 takes the Stirling form of all
/// three terms, `q` alone at least 16 takes it for the two that contain `q`,
/// and below that the log-gammas are summed directly.
pub(crate) fn ln_beta(a: f64, b: f64) -> f64 {
    let (p, q) = if a < b { (a, b) } else { (b, a) };
    if p.is_nan() || q.is_nan() || p <= 0.0 {
        return f64::NAN;
    }
    if q == f64::INFINITY {
        return f64::NEG_INFINITY;
    }
    let total = p + q;
    if p >= 16.0 {
        let correction = stirling_remainder(p) + stirling_remainder(q) - stirling_remainder(total);
        -0.5 * q.ln()
            + HALF_LN_TAU
            + correction
            + (p - 0.5) * (p / total).ln()
            + q * (-p / total).ln_1p()
    } else if q >= 16.0 {
        let correction = stirling_remainder(q) - stirling_remainder(total);
        ln_gamma(p) + correction + p - p * total.ln() + (q - 0.5) * (-p / total).ln_1p()
    } else {
        ln_gamma(p) + ln_gamma(q) - ln_gamma(total)
    }
}

/// Stirling's remainder `ln Γ(x + 1) - ((x + 1/2) ln x - x + ln(2π)/2)` for
/// any `x > 0` (R's `stirlerr`). From 16 the series; below, the direct
/// difference, which loses about 1e-14 absolute to cancellation.
pub(crate) fn stirling_error(x: f64) -> f64 {
    if x >= 16.0 {
        // ln Γ(x + 1) = ln Γ(x) + ln x, so the remainder of Γ(x + 1) in
        // terms of x is the remainder of Γ(x).
        return stirling_remainder(x);
    }
    ln_gamma(x + 1.0) - (x + 0.5) * x.ln() + x - HALF_LN_TAU
}

/// `x ln(x / m) + m - x`, the deviance term of Loader's saddle-point
/// densities ("Fast and accurate computation of binomial probabilities",
/// 2000; R's `bd0`), by its series when `x` is near `m`, where the direct
/// form cancels.
pub(crate) fn bd0(x: f64, m: f64) -> f64 {
    if x == 0.0 {
        return m;
    }
    if (x - m).abs() < 0.1 * (x + m) {
        let mut v = (x - m) / (x + m);
        let mut s = (x - m) * v;
        let mut ej = 2.0 * x * v;
        v *= v;
        for j in 1..1000 {
            ej *= v;
            let next = s + ej / (2 * j + 1) as f64;
            if next == s {
                return next;
            }
            s = next;
        }
        return s;
    }
    let ratio = x / m;
    // A subnormal m (or an x near the top of the range) overflows or
    // underflows the ratio; the logarithms of the two do not.
    let log_ratio = if ratio.is_normal() {
        ratio.ln()
    } else {
        x.ln() - m.ln()
    };
    x * log_ratio + m - x
}

/// `ln(e^-λ λ^x / Γ(x + 1))` for real `x >= 0` (R's `dpois_raw`), in
/// saddle-point form so a large `x` near `λ` keeps its precision.
pub(crate) fn ln_poisson_raw(x: f64, lambda: f64) -> f64 {
    if lambda == 0.0 {
        return if x == 0.0 { 0.0 } else { f64::NEG_INFINITY };
    }
    if !lambda.is_finite() || x < 0.0 {
        return f64::NEG_INFINITY;
    }
    if x <= lambda * f64::MIN_POSITIVE {
        return -lambda;
    }
    if lambda < x * f64::MIN_POSITIVE {
        if !x.is_finite() {
            return f64::NEG_INFINITY;
        }
        return x * lambda.ln() - lambda - ln_gamma(x + 1.0);
    }
    if x < 0.01 {
        // The saddle-point terms grow like ln x at a small x and cancel
        // (7e-15 absolute at x = 1e-3, against a P of 0.9994 whose log is
        // -5.6e-4); the direct form has no large terms here.
        return x * lambda.ln() - lambda - ln_gamma_1p(x);
    }
    -stirling_error(x) - bd0(x, lambda) - 0.5 * (std::f64::consts::TAU * x).ln()
}

/// `ln(C(n, x) p^x q^(n - x))` for real `0 <= x <= n` and `q = 1 - p`
/// given separately (R's `dbinom_raw`), in Loader's saddle-point form.
pub(crate) fn ln_binomial_raw(x: f64, n: f64, p: f64, q: f64) -> f64 {
    if p == 0.0 {
        return if x == 0.0 { 0.0 } else { f64::NEG_INFINITY };
    }
    if q == 0.0 {
        return if x == n { 0.0 } else { f64::NEG_INFINITY };
    }
    if x == 0.0 {
        if n == 0.0 {
            return 0.0;
        }
        return if p < 0.1 {
            -bd0(n, n * q) - n * p
        } else {
            n * q.ln()
        };
    }
    if x == n {
        return if q < 0.1 {
            -bd0(n, n * p) - n * q
        } else {
            n * p.ln()
        };
    }
    if x < 0.0 || x > n {
        return f64::NEG_INFINITY;
    }
    ln_binomial_split(x, n - x, p, q)
}

/// The saddle-point form of `ln(C(x + y, x) p^x q^y)` for real `x > 0`,
/// `y > 0` and `p`, `q` positive with `p + q = 1`, with the two counts
/// given separately. Forming `y` as `n - x` loses it when it is much
/// smaller than `x`: `n` rounds to a multiple of the spacing of `x`
/// (`1e6 + 0.001` keeps 0.001 to 6e-8, and `5e19 + 0.5` is `5e19`), which
/// the incomplete beta prefactor `x^a (1 - x)^b / B(a, b)` meets with one
/// shape far larger than the other.
pub(crate) fn ln_binomial_split(x: f64, y: f64, p: f64, q: f64) -> f64 {
    let n = x + y;
    let (np, nq) = (n * p, n * q);
    if !(np.is_normal() && nq.is_normal()) {
        // A mean below the smallest normal number (a subnormal p with a
        // small n) would reach bd0 as zero or with few bits; the direct form
        // has no large terms when it is that small.
        return -ln_beta(x + 1.0, y + 1.0) - (n + 1.0).ln() + x * p.ln() + y * q.ln();
    }
    let lc = stirling_error(n) - stirling_error(x) - stirling_error(y) - bd0(x, np) - bd0(y, nq);
    // ln(y / n), as a ratio of the smaller count to the total (one rounding
    // each) rather than log1p of minus the larger one's ratio, whose
    // rounding is magnified by n / y when y is the smaller. A ratio that
    // underflows is taken as a difference of logarithms.
    let log_rest = if y < x {
        let ratio = y / n;
        if ratio.is_normal() {
            ratio.ln()
        } else {
            y.ln() - n.ln()
        }
    } else {
        (-x / n).ln_1p()
    };
    let lf = std::f64::consts::TAU.ln() + x.ln() + log_rest;
    lc - 0.5 * lf
}

/// `ln(1 - e^-u)` for `u >= 0`, accurate at both ends (Mächler, "Accurately
/// computing log(1 - exp(-|a|))", 2012): `ln(-expm1(-u))` below `ln 2`,
/// `ln_1p(-exp(-u))` above.
pub(crate) fn log1m_exp_neg(u: f64) -> f64 {
    if u <= std::f64::consts::LN_2 {
        (-(-u).exp_m1()).ln()
    } else {
        (-(-u).exp()).ln_1p()
    }
}

/// The derivative of [`log1m_exp_neg`]: `e^-u / (1 - e^-u) = 1 / expm1(u)`.
pub(crate) fn log1m_exp_neg_slope(u: f64) -> f64 {
    1.0 / u.exp_m1()
}

/// The logistic function, without overflow.
pub(crate) fn sigmoid(x: f64) -> f64 {
    crate::numerics::stable_sigmoid(x)
}

/// `ln(1 + e^x)`, without overflow.
pub(crate) fn softplus(x: f64) -> f64 {
    crate::numerics::softplus(x)
}
