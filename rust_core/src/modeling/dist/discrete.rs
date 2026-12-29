//! Discrete distributions over counts.
//!
//! The counts (and a binomial's number of trials) are data: any [`Counts`]
//! type, broadcast like the real arguments. A count that is negative or not
//! a whole number has log mass `-inf`; a number of trials that is negative
//! or not whole is an invalid parameter and gives NaN. Draws are `u64`.

use super::incomplete::{beta_tails, gamma_tails};
use super::special::{
    digamma, ln_beta, ln_binomial_raw, ln_binomial_split, ln_gamma, ln_poisson_raw, log1m_exp_neg,
    log1m_exp_neg_slope, sigmoid, softplus, stirling_remainder,
};
use super::{flat, invalid, outside, positive, reduce, require, vectorized, Arg, Counts};
use crate::ad::Real;
use crate::count_sampling;
use rand::distributions::Open01;
use rand::Rng;
use rand_distr::Distribution;

/// Whether `k` is a whole number at least 0 (false for NaN and infinity).
#[inline]
fn is_count(k: f64) -> bool {
    k >= 0.0 && k.fract() == 0.0
}

/// Whether `p` is a probability.
#[inline]
fn is_probability(p: f64) -> bool {
    (0.0..=1.0).contains(&p)
}

/// The largest count a draw returns: above it an `f64` would not hold the
/// count exactly, and it is reported as an error instead.
const MAX_DRAW: f64 = 9_007_199_254_740_991.0;

fn count_draw(sampler: &str, k: f64) -> Result<u64, String> {
    require(k <= MAX_DRAW, sampler, "the draw exceeds 2^53 - 1")?;
    Ok(k as u64)
}

/// The Bernoulli distribution: 1 with probability `p`, else 0.
#[derive(Debug, Clone, Copy)]
pub struct Bernoulli;

impl Bernoulli {
    vectorized! {
        /// `ln p` for `k = 1` and `ln(1 - p)` for `k = 0`, summed over the
        /// broadcast elements; `-inf` for any other `k`.
        fn lpmf(k: K; p: P / MP) {
            reduce("Bernoulli::lpmf", [p.operand()], [&k], |[k], [p], _| {
                if !is_probability(p) {
                    return invalid();
                }
                if k == 1.0 {
                    (p.ln(), [1.0 / p])
                } else if k == 0.0 {
                    ((-p).ln_1p(), [-1.0 / (1.0 - p)])
                } else {
                    outside()
                }
            })
        }
    }

    vectorized! {
        /// `ln P(K <= k)`, summed over the broadcast elements.
        fn lcdf(k: K; p: P / MP) {
            reduce("Bernoulli::lcdf", [p.operand()], [&k], |[k], [p], _| {
                if !is_probability(p) || k.is_nan() {
                    return invalid();
                }
                if k < 0.0 {
                    outside()
                } else if k < 1.0 {
                    ((-p).ln_1p(), [-1.0 / (1.0 - p)])
                } else {
                    flat(0.0)
                }
            })
        }
    }

    vectorized! {
        /// `ln P(K > k)`, summed over the broadcast elements.
        fn lccdf(k: K; p: P / MP) {
            reduce("Bernoulli::lccdf", [p.operand()], [&k], |[k], [p], _| {
                if !is_probability(p) || k.is_nan() {
                    return invalid();
                }
                if k < 0.0 {
                    flat(0.0)
                } else if k < 1.0 {
                    (p.ln(), [1.0 / p])
                } else {
                    outside()
                }
            })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(p: f64, rng: &mut G) -> Result<u64, String> {
        require(
            is_probability(p),
            "Bernoulli::sample",
            "p must be in [0, 1]",
        )?;
        let u: f64 = rng.gen();
        Ok(u64::from(u < p))
    }
}

/// The Bernoulli distribution on the log-odds scale: 1 with probability
/// `sigmoid(eta)`.
#[derive(Debug, Clone, Copy)]
pub struct BernoulliLogit;

impl BernoulliLogit {
    vectorized! {
        /// `ln sigmoid(eta)` for `k = 1` and `ln sigmoid(-eta)` for `k = 0`,
        /// summed over the broadcast elements; accurate in both tails.
        fn lpmf(k: K; eta: E / ME) {
            reduce("BernoulliLogit::lpmf", [eta.operand()], [&k], |[k], [eta], _| {
                if !eta.is_finite() {
                    return invalid();
                }
                if k == 1.0 {
                    (-softplus(-eta), [sigmoid(-eta)])
                } else if k == 0.0 {
                    (-softplus(eta), [-sigmoid(eta)])
                } else {
                    outside()
                }
            })
        }
    }

    vectorized! {
        /// `ln P(K <= k)`, summed over the broadcast elements.
        fn lcdf(k: K; eta: E / ME) {
            reduce("BernoulliLogit::lcdf", [eta.operand()], [&k], |[k], [eta], _| {
                if !eta.is_finite() || k.is_nan() {
                    return invalid();
                }
                if k < 0.0 {
                    outside()
                } else if k < 1.0 {
                    (-softplus(eta), [-sigmoid(eta)])
                } else {
                    flat(0.0)
                }
            })
        }
    }

    vectorized! {
        /// `ln P(K > k)`, summed over the broadcast elements.
        fn lccdf(k: K; eta: E / ME) {
            reduce("BernoulliLogit::lccdf", [eta.operand()], [&k], |[k], [eta], _| {
                if !eta.is_finite() || k.is_nan() {
                    return invalid();
                }
                if k < 0.0 {
                    flat(0.0)
                } else if k < 1.0 {
                    (-softplus(-eta), [sigmoid(-eta)])
                } else {
                    outside()
                }
            })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(eta: f64, rng: &mut G) -> Result<u64, String> {
        require(
            eta.is_finite(),
            "BernoulliLogit::sample",
            "eta must be finite",
        )?;
        let u: f64 = rng.gen();
        Ok(u64::from(u < sigmoid(eta)))
    }
}

/// `ln C(n, k) + k ln p + (n - k) ln q` for whole `0 <= k <= n`, with `p`
/// and `q = 1 - p` given separately so a caller holding both precisely
/// (from log-odds) keeps them.
fn binomial_log_mass(k: f64, n: f64, p: f64, q: f64, log_p: f64, log_q: f64) -> f64 {
    if p >= f64::MIN_POSITIVE && q >= f64::MIN_POSITIVE {
        return ln_binomial_raw(k, n, p, q);
    }
    // One of p and q is subnormal or zero: the direct form, with the zero
    // count's term left out so 0 * ln 0 does not give NaN.
    let choose = -(n + 1.0).ln() - ln_beta(n - k + 1.0, k + 1.0);
    let mut value = choose;
    if k > 0.0 {
        value += k * log_p;
    }
    if n - k > 0.0 {
        value += (n - k) * log_q;
    }
    value
}

/// One tail of the binomial distribution at `k` (its floor), on the log
/// scale, with its derivative with respect to `p`: `P(K <= k)` if `lower`,
/// else `P(K > k)`. `q` is `1 - p`, passed separately so a caller with a
/// more precise value keeps it. Uses `P(K <= k) = I_q(n - k, k + 1)`.
fn binomial_tail(k: f64, n: f64, p: f64, q: f64, lower: bool) -> (f64, [f64; 1]) {
    let k = k.floor();
    if k < 0.0 {
        return if lower { outside() } else { flat(0.0) };
    }
    if k >= n {
        return if lower { flat(0.0) } else { outside() };
    }
    // The ends of [0, 1], where d P(K <= k) / dp = -n P(K' = k) for K' ~
    // Binomial(n - 1, p): -n at k = 0 when p = 0, and n at k = n - 1 when
    // p = 1 for the upper tail.
    if p == 0.0 {
        return if lower {
            (0.0, [if k == 0.0 { -n } else { 0.0 }])
        } else {
            outside()
        };
    }
    if q == 0.0 {
        return if lower {
            outside()
        } else {
            (0.0, [if k == n - 1.0 { n } else { 0.0 }])
        };
    }
    let tails = beta_tails(n - k, k + 1.0, q, p, false);
    // The beta variable is q, and dq / dp = -1.
    if lower {
        (tails.log_lower, [-tails.d_lower[0]])
    } else {
        (tails.log_upper, [-tails.d_upper[0]])
    }
}

/// One tail of the negative binomial distribution at a whole `k >= 0`, on
/// the log scale, with its partials with respect to `mu` and `phi`: `P(K
/// <= k) = I_x(phi, k + 1)` with `x = phi / (mu + phi)` if `lower`, else
/// its complement.
fn negative_binomial_tail(
    k: f64,
    mu: f64,
    phi: f64,
    want_phi: bool,
    lower: bool,
) -> (f64, [f64; 2]) {
    let total = mu + phi;
    let (x, y) = (phi / total, mu / total);
    let tails = beta_tails(phi, k + 1.0, x, y, want_phi);
    let (value, [dx, dphi, _]) = if lower {
        (tails.log_lower, tails.d_lower)
    } else {
        (tails.log_upper, tails.d_upper)
    };
    // dx / dmu = -x / (mu + phi) and dx / dphi = y / (mu + phi).
    let d_phi = if want_phi { dphi + dx * y / total } else { 0.0 };
    (value, [-dx * x / total, d_phi])
}

/// The binomial distribution: successes in `n` independent trials, each
/// with probability `p`.
#[derive(Debug, Clone, Copy)]
pub struct Binomial;

impl Binomial {
    vectorized! {
        /// `ln C(n, k) + k ln p + (n - k) ln(1 - p)`, summed over the
        /// broadcast elements; `-inf` for `k` outside `0..=n`. Computed in
        /// Loader's saddle-point form (R's `dbinom`), which keeps its
        /// precision at large `n`.
        fn lpmf(k: K, n: N; p: P / MP) {
            reduce("Binomial::lpmf", [p.operand()], [&k, &n], |[k, n], [p], _| {
                if !is_probability(p) || !is_count(n) {
                    return invalid();
                }
                if !is_count(k) || k > n {
                    return outside();
                }
                let q = 1.0 - p;
                let value = binomial_log_mass(k, n, p, q, p.ln(), (-p).ln_1p());
                let mut dp = 0.0;
                if k > 0.0 {
                    dp += k / p;
                }
                if n - k > 0.0 {
                    dp -= (n - k) / q;
                }
                (value, [dp])
            })
        }
    }

    vectorized! {
        /// `ln P(K <= k) = ln I_{1-p}(n - k, k + 1)`, the regularized
        /// incomplete beta function, summed over the broadcast elements. A
        /// `k` that is not whole counts as its floor.
        fn lcdf(k: K, n: N; p: P / MP) {
            reduce("Binomial::lcdf", [p.operand()], [&k, &n], |[k, n], [p], _| {
                if !is_probability(p) || !is_count(n) || k.is_nan() {
                    return invalid();
                }
                binomial_tail(k, n, p, 1.0 - p, true)
            })
        }
    }

    vectorized! {
        /// `ln P(K > k) = ln I_p(k + 1, n - k)`, summed over the broadcast
        /// elements.
        fn lccdf(k: K, n: N; p: P / MP) {
            reduce("Binomial::lccdf", [p.operand()], [&k, &n], |[k, n], [p], _| {
                if !is_probability(p) || !is_count(n) || k.is_nan() {
                    return invalid();
                }
                binomial_tail(k, n, p, 1.0 - p, false)
            })
        }
    }

    /// A draw, by inversion if fewer than 10 successes or fewer than 10
    /// failures are expected, and by transformed rejection otherwise. It uses
    /// no random numbers if `p` is 0 or 1.
    ///
    /// rand_distr 0.4.3 is not used because its sampler can loop forever below
    /// a mean of 10 (one draw in 2e7 at `n = 1e9`, `p = 2e-9`), gives 0 twice
    /// its probability above it, and is inaccurate from about 1e14 trials.
    pub fn sample<G: Rng + ?Sized>(n: u64, p: f64, rng: &mut G) -> Result<u64, String> {
        require(is_probability(p), "Binomial::sample", "p must be in [0, 1]")?;
        let small = p.min(1.0 - p);
        let k = if small == 0.0 {
            0
        } else if (n as f64) * small < 10.0 {
            binomial_inversion(n, small, rng)
        } else {
            binomial_rejection(n, small, rng)
        };
        Ok(if p <= 0.5 { k } else { n - k })
    }
}

/// A binomial draw with `p <= 1/2` and a mean `n p` of at least 10, by
/// Hörmann's transformed rejection BTRS (1993, "The generation of binomial
/// random variates", J. Stat. Comput. Simul. 46), with the acceptance test in
/// the saddle-point form of the mass, which stays accurate at large `n`.
fn binomial_rejection<G: Rng + ?Sized>(n: u64, p: f64, rng: &mut G) -> u64 {
    let (n_real, q) = (n as f64, 1.0 - p);
    let sd = (n_real * p * q).sqrt();
    let b = 1.15 + 2.53 * sd;
    let a = -0.0873 + 0.0248 * b + 0.01 * p;
    let alpha = (2.83 + 5.1 / b) * sd;
    let squeeze = 0.92 - 4.2 / b;
    // Counts are proposed as whole steps from the center. Near 2^53 the sum of
    // the two has no bits for a fraction, and above it none for every count.
    let center = (n_real * p).floor();
    let rest = n_real * p - center + 0.5;
    let log_mass = |k: f64| ln_binomial_raw(k, n_real, p, q);
    let mode = ((n_real + 1.0) * p).floor();
    loop {
        let u = rng.sample::<f64, _>(Open01) - 0.5;
        let v: f64 = rng.sample(Open01);
        let distance = 0.5 - u.abs();
        let step = ((2.0 * a / distance + b) * u + rest).floor() as i64;
        let Some(k) = (center as u64).checked_add_signed(step).filter(|&k| k <= n) else {
            continue;
        };
        if (distance >= 0.07 && v <= squeeze)
            || (v * alpha / (a / (distance * distance) + b)).ln()
                <= log_mass(k as f64) - log_mass(mode)
        {
            return k;
        }
    }
}

/// A binomial draw with `p <= 1/2` and a mean `n p` below 10, by sequential
/// inversion from `P(K = 0) = exp(n ln(1 - p))`. A uniform still left after
/// the terms reach 0 (or after `n`), which the rounding of the masses leaves
/// to at most about one draw in 1e14, is discarded and drawn again.
fn binomial_inversion<G: Rng + ?Sized>(n: u64, p: f64, rng: &mut G) -> u64 {
    let q = 1.0 - p;
    let s = p / q;
    let a = (n as f64 + 1.0) * s;
    let first = ((n as f64) * (-p).ln_1p()).exp();
    loop {
        let mut u: f64 = rng.gen();
        let mut r = first;
        let mut k = 0u64;
        while u > r && r > 0.0 && k < n {
            u -= r;
            k += 1;
            r *= a / (k as f64) - s;
        }
        if u <= r {
            return k;
        }
    }
}

/// The binomial distribution with success probability `sigmoid(eta)`.
#[derive(Debug, Clone, Copy)]
pub struct BinomialLogit;

impl BinomialLogit {
    vectorized! {
        /// `ln C(n, k) + k ln sigmoid(eta) + (n - k) ln sigmoid(-eta)`,
        /// summed over the broadcast elements. Both probabilities come from
        /// `eta` directly, so neither tail loses precision to `1 - p`.
        fn lpmf(k: K, n: N; eta: E / ME) {
            reduce("BinomialLogit::lpmf", [eta.operand()], [&k, &n], |[k, n], [eta], _| {
                if !eta.is_finite() || !is_count(n) {
                    return invalid();
                }
                if !is_count(k) || k > n {
                    return outside();
                }
                let (p, q) = (sigmoid(eta), sigmoid(-eta));
                let value = binomial_log_mass(k, n, p, q, -softplus(-eta), -softplus(eta));
                // k (1 - p) - (n - k) p, from both probabilities as given.
                (value, [k * q - (n - k) * p])
            })
        }
    }

    vectorized! {
        /// `ln P(K <= k)` with success probability `sigmoid(eta)`, summed
        /// over the broadcast elements. Both probabilities come from `eta`
        /// directly.
        fn lcdf(k: K, n: N; eta: E / ME) {
            reduce("BinomialLogit::lcdf", [eta.operand()], [&k, &n], |[k, n], [eta], _| {
                if !eta.is_finite() || !is_count(n) || k.is_nan() {
                    return invalid();
                }
                let (p, q) = (sigmoid(eta), sigmoid(-eta));
                let k = k.floor();
                if n * q < 1e-17 && k >= 0.0 && k < n {
                    // The mass at k is the whole tail to a relative n (1 - p)
                    // / p, below rounding here, and its logarithm comes from
                    // eta directly. The general path's d/dp, about -n / q,
                    // overflows when q is near the bottom of the range.
                    let (log_p, log_q) = (-softplus(-eta), -softplus(eta));
                    let value = binomial_log_mass(k, n, p, q, log_p, log_q);
                    return (value, [k * q - (n - k) * p]);
                }
                let (value, [dp]) = binomial_tail(k, n, p, q, true);
                (value, [dp * p * q])
            })
        }
    }

    vectorized! {
        /// `ln P(K > k)` with success probability `sigmoid(eta)`, summed
        /// over the broadcast elements.
        fn lccdf(k: K, n: N; eta: E / ME) {
            reduce("BinomialLogit::lccdf", [eta.operand()], [&k, &n], |[k, n], [eta], _| {
                if !eta.is_finite() || !is_count(n) || k.is_nan() {
                    return invalid();
                }
                let (p, q) = (sigmoid(eta), sigmoid(-eta));
                let k = k.floor();
                if n * p < 1e-17 && k >= 0.0 && k < n {
                    // P(K > k) is the mass at k + 1 to a relative n p / q,
                    // below rounding here.
                    let (log_p, log_q) = (-softplus(-eta), -softplus(eta));
                    let value = binomial_log_mass(k + 1.0, n, p, q, log_p, log_q);
                    return (value, [(k + 1.0) * q - (n - k - 1.0) * p]);
                }
                let (value, [dp]) = binomial_tail(k, n, p, q, false);
                (value, [dp * p * q])
            })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(n: u64, eta: f64, rng: &mut G) -> Result<u64, String> {
        require(
            eta.is_finite(),
            "BinomialLogit::sample",
            "eta must be finite",
        )?;
        Binomial::sample(n, sigmoid(eta), rng)
    }
}

/// The Poisson distribution with rate `lambda`.
#[derive(Debug, Clone, Copy)]
pub struct Poisson;

impl Poisson {
    vectorized! {
        /// `k ln(lambda) - lambda - ln(k!)`, summed over the broadcast
        /// elements (the crate's Poisson log mass, which is accurate for
        /// large counts near their rate).
        fn lpmf(k: K; lambda: L / ML) {
            reduce("Poisson::lpmf", [lambda.operand()], [&k], |[k], [lambda], _| {
                if !(lambda >= 0.0 && lambda.is_finite()) {
                    return invalid();
                }
                if !is_count(k) {
                    return outside();
                }
                let value = count_sampling::log_mass(k, lambda);
                let d = if k > 0.0 { k / lambda - 1.0 } else { -1.0 };
                (value, [d])
            })
        }
    }

    vectorized! {
        /// `ln P(K <= k) = ln Q(k + 1, lambda)`, the regularized upper
        /// incomplete gamma function, summed over the broadcast elements. A
        /// `k` that is not whole counts as its floor.
        fn lcdf(k: K; lambda: L / ML) {
            reduce("Poisson::lcdf", [lambda.operand()], [&k], |[k], [lambda], _| {
                if !(lambda >= 0.0 && lambda.is_finite()) || k.is_nan() {
                    return invalid();
                }
                if k < 0.0 {
                    return outside();
                }
                if k == f64::INFINITY {
                    return flat(0.0);
                }
                let m = k.floor() + 1.0;
                if lambda == 0.0 {
                    // d P(K <= k) / d lambda = -P(K = k), which is 1 at k = 0.
                    return (0.0, [if m == 1.0 { -1.0 } else { 0.0 }]);
                }
                let (tails, [_, slope]) = gamma_tails(m, lambda, false);
                // d ln Q / d ln lambda = -e^slope.
                (tails.log_upper, [-(slope - lambda.ln()).exp()])
            })
        }
    }

    vectorized! {
        /// `ln P(K > k) = ln P(k + 1, lambda)`, the regularized lower
        /// incomplete gamma function, summed over the broadcast elements.
        fn lccdf(k: K; lambda: L / ML) {
            reduce("Poisson::lccdf", [lambda.operand()], [&k], |[k], [lambda], _| {
                if !(lambda >= 0.0 && lambda.is_finite()) || k.is_nan() {
                    return invalid();
                }
                if k < 0.0 {
                    return flat(0.0);
                }
                if k == f64::INFINITY || lambda == 0.0 {
                    return outside();
                }
                let (tails, [slope, _]) = gamma_tails(k.floor() + 1.0, lambda, false);
                (tails.log_lower, [(slope - lambda.ln()).exp()])
            })
        }
    }

    /// A draw (Hörmann's PTRS above rate 10, the crate's Poisson sampler).
    pub fn sample<G: Rng + ?Sized>(lambda: f64, rng: &mut G) -> Result<u64, String> {
        let k =
            count_sampling::poisson(lambda, rng).map_err(|e| format!("Poisson::sample: {e}"))?;
        count_draw("Poisson::sample", k)
    }
}

/// The Poisson distribution with log rate `eta`.
#[derive(Debug, Clone, Copy)]
pub struct PoissonLog;

impl PoissonLog {
    vectorized! {
        /// `k eta - exp(eta) - ln(k!)`, summed over the broadcast elements.
        /// The log rate is used directly, so a positive count keeps a
        /// finite log mass after `exp(eta)` underflows.
        fn lpmf(k: K; eta: E / ME) {
            reduce("PoissonLog::lpmf", [eta.operand()], [&k], |[k], [eta], _| {
                if eta.is_nan() || eta == f64::INFINITY {
                    return invalid();
                }
                if !is_count(k) {
                    return outside();
                }
                if eta == f64::NEG_INFINITY {
                    return if k == 0.0 { flat(0.0) } else { outside() };
                }
                let value = count_sampling::log_mass_from_log_rate(k, eta);
                (value, [k - eta.exp()])
            })
        }
    }

    vectorized! {
        /// `ln P(K <= k)` with rate `exp(eta)`, summed over the broadcast
        /// elements.
        fn lcdf(k: K; eta: E / ME) {
            reduce("PoissonLog::lcdf", [eta.operand()], [&k], |[k], [eta], _| {
                if eta.is_nan() || eta == f64::INFINITY || k.is_nan() {
                    return invalid();
                }
                if k < 0.0 {
                    return outside();
                }
                if k == f64::INFINITY {
                    // P(K <= inf) = 1 at every rate.
                    return flat(0.0);
                }
                let lambda = eta.exp();
                if lambda == f64::INFINITY {
                    // The rate overflows. ln P(K <= k) can still be finite
                    // for a count near the rate, but forming it needs every
                    // term on the log scale, which this does not do.
                    return outside();
                }
                if lambda == 0.0 {
                    // d ln P(K <= k) / d eta = -lambda P(K = k) / P(K <= k).
                    let d = if k.floor() == 0.0 { -lambda } else { 0.0 };
                    return (0.0, [d]);
                }
                let (tails, [_, slope]) = gamma_tails(k.floor() + 1.0, lambda, false);
                // d/d eta = d/d ln lambda = -e^slope.
                (tails.log_upper, [-slope.exp()])
            })
        }
    }

    vectorized! {
        /// `ln P(K > k)` with rate `exp(eta)`, summed over the broadcast
        /// elements. Where `exp(eta)` underflows, the leading term `(k + 1)
        /// eta - ln((k + 1)!)` of the series is used, so the value stays
        /// finite.
        fn lccdf(k: K; eta: E / ME) {
            reduce("PoissonLog::lccdf", [eta.operand()], [&k], |[k], [eta], _| {
                if eta.is_nan() || eta == f64::INFINITY || k.is_nan() {
                    return invalid();
                }
                if k < 0.0 {
                    return flat(0.0);
                }
                if k == f64::INFINITY || eta == f64::NEG_INFINITY {
                    return outside();
                }
                let m = k.floor() + 1.0;
                if eta < -40.0 {
                    // P(m, lambda) = lambda^m / m! (1 + O(lambda)), and
                    // lambda < 5e-18 here, so the leading term is exact to
                    // rounding.
                    return (m * eta - ln_gamma(m + 1.0), [m]);
                }
                let lambda = eta.exp();
                if lambda == f64::INFINITY {
                    return flat(0.0);
                }
                let (tails, [slope, _]) = gamma_tails(m, lambda, false);
                (tails.log_lower, [slope.exp()])
            })
        }
    }

    /// A draw.
    pub fn sample<G: Rng + ?Sized>(eta: f64, rng: &mut G) -> Result<u64, String> {
        require(
            !eta.is_nan() && eta != f64::INFINITY,
            "PoissonLog::sample",
            "eta must be below infinity",
        )?;
        Poisson::sample(eta.exp(), rng)
    }
}

/// The negative binomial distribution with mean `mu` and dispersion (size)
/// `phi`: variance `mu + mu^2 / phi`, so a large `phi` approaches the
/// Poisson. In the number-of-failures form it is `phi` successes needed
/// with success probability `phi / (phi + mu)`; it is Stan's
/// `neg_binomial_2(mu, phi)` and scipy's `nbinom(phi, phi / (phi + mu))`.
#[derive(Debug, Clone, Copy)]
pub struct NegativeBinomial;

impl NegativeBinomial {
    vectorized! {
        /// `ln Γ(k + phi) - ln Γ(phi) - ln(k!) + phi ln(phi / (mu + phi)) +
        /// k ln(mu / (mu + phi))`, summed over the broadcast elements, in
        /// saddle-point form (R's `dnbinom_mu`) so the log-gammas do not
        /// cancel. The partials are the crate's negative binomial scores,
        /// which keep the `phi` partial accurate as `phi` grows.
        fn lpmf(k: K; mu: Mu / MMu, phi: Phi / MPhi) {
            reduce("NegativeBinomial::lpmf", [mu.operand(), phi.operand()], [&k], |[k], [mu, phi], _| {
                if !positive(mu) || !positive(phi) {
                    return invalid();
                }
                if !is_count(k) {
                    return outside();
                }
                let eta = mu.ln();
                let value = negative_binomial_log_mass(k, mu, phi);
                let (d_eta, d_phi) = crate::negative_binomial::gradients(k, eta, phi);
                (value, [d_eta / mu, d_phi])
            })
        }
    }

    vectorized! {
        /// `ln P(K <= k) = ln I_x(phi, k + 1)` with `x = phi / (mu + phi)`,
        /// summed over the broadcast elements, with partials with respect
        /// to both `mu` and `phi`. A `k` that is not whole counts as its
        /// floor.
        fn lcdf(k: K; mu: Mu / MMu, phi: Phi / MPhi) {
            reduce("NegativeBinomial::lcdf", [mu.operand(), phi.operand()], [&k], |[k], [mu, phi], [_, want_phi]| {
                if !positive(mu) || !positive(phi) || k.is_nan() {
                    return invalid();
                }
                if k < 0.0 {
                    return outside();
                }
                if k == f64::INFINITY {
                    return flat(0.0);
                }
                negative_binomial_tail(k.floor(), mu, phi, want_phi, true)
            })
        }
    }

    vectorized! {
        /// `ln P(K > k) = ln(1 - I_x(phi, k + 1))`, summed over the
        /// broadcast elements.
        fn lccdf(k: K; mu: Mu / MMu, phi: Phi / MPhi) {
            reduce("NegativeBinomial::lccdf", [mu.operand(), phi.operand()], [&k], |[k], [mu, phi], [_, want_phi]| {
                if !positive(mu) || !positive(phi) || k.is_nan() {
                    return invalid();
                }
                if k < 0.0 {
                    return flat(0.0);
                }
                if k == f64::INFINITY {
                    return outside();
                }
                negative_binomial_tail(k.floor(), mu, phi, want_phi, false)
            })
        }
    }

    /// A draw, as a Poisson count whose rate is a `Gamma(phi, rate phi /
    /// mu)` draw.
    pub fn sample<G: Rng + ?Sized>(mu: f64, phi: f64, rng: &mut G) -> Result<u64, String> {
        require(
            positive(mu),
            "NegativeBinomial::sample",
            "mu must be finite and positive",
        )?;
        require(
            positive(phi),
            "NegativeBinomial::sample",
            "phi must be finite and positive",
        )?;
        let rate = rand_distr::Gamma::new(phi, mu / phi)
            .map_err(|e| format!("NegativeBinomial::sample: {e}"))?
            .sample(rng);
        Poisson::sample(rate, rng)
    }
}

/// The negative binomial log mass with mean `mu` and size `phi`, as R's
/// `dnbinom_mu` computes it (nmath/dnbinom.c): `phi / (phi + k)` times the
/// binomial mass of `phi` successes in `k + phi` trials, in Loader's
/// saddle-point form, so neither a large count nor a large size cancels.
fn negative_binomial_log_mass(k: f64, mu: f64, phi: f64) -> f64 {
    let total = mu + phi;
    if k == 0.0 {
        return phi
            * if phi < mu {
                (phi / total).ln()
            } else {
                (-mu / total).ln_1p()
            };
    }
    if k < 1e-10 * phi {
        // A size so large that ln Γ(k + phi) - ln Γ(phi) - k ln phi, the sum
        // of ln(1 + j / phi) for j below k, is k (k - 1) / (2 phi) less
        // k (k - 1) (2k - 1) / (12 phi^2), to within k^4 / phi^3. (R takes
        // ln_1p of the first term, which is off by its square.) The rest is
        // the Poisson mass at lambda = mu phi / (mu + phi) in saddle-point
        // form, so a large count near lambda does not cancel, plus
        // phi ln(phi / total) + lambda = phi (ln(1 - s) + s) with
        // s = mu / total. R writes that as -mu, which drops mu^2 / (2 phi).
        let share = mu / total;
        let lambda = mu * (phi / total);
        let sum = k * (k - 1.0) / (2.0 * phi) * (1.0 - (2.0 * k - 1.0) / (6.0 * phi));
        return ln_poisson_raw(k, lambda) + phi * ln_1m_plus(share) + sum;
    }
    // phi and k passed apart: k + phi rounds, and k recovered from it loses
    // digits when phi is not a whole number much larger than k.
    (phi / (phi + k)).ln() + ln_binomial_split(phi, k, phi / total, mu / total)
}

/// `ln(1 - s) + s` for `0 <= s < 1`. Below 0.1, where the two terms
/// cancel, from the series `-(s^2 / 2 + s^3 / 3 + ...)`.
fn ln_1m_plus(s: f64) -> f64 {
    if s >= 0.1 {
        return (-s).ln_1p() + s;
    }
    let (mut sum, mut power) = (0.0, s * s);
    for j in 2..60 {
        let term = power / j as f64;
        sum += term;
        if term <= 1e-17 * sum {
            break;
        }
        power *= s;
    }
    -sum
}

/// `ln Γ(x + h) - ln Γ(x) - h ln x` for `x >= 16`, from the Stirling form:
/// `(x + h - 1/2) ln(1 + h/x) - h` plus the difference of the remainders.
fn ln_gamma_shift_remainder(x: f64, h: f64) -> f64 {
    (x + h - 0.5) * (h / x).ln_1p() - h + stirling_remainder(x + h) - stirling_remainder(x)
}

/// `ln Γ(y) - ln Γ(x)` for `x > 0` and `y = x + h > 0`, without forming
/// either log-gamma when both arguments are at least 16. `y` is passed as
/// the caller has it: `(k + 1) + (a - 1)` would round a small `a` away.
fn ln_gamma_ratio(x: f64, h: f64, y: f64) -> f64 {
    if x >= 16.0 && y >= 16.0 {
        h * x.ln() + ln_gamma_shift_remainder(x, h)
    } else {
        super::special::ln_gamma(y) - super::special::ln_gamma(x)
    }
}

/// `ln C(n, k) + ln B(k + a, n - k + b) - ln B(a, b)`, arranged by regime
/// so that no two large terms cancel:
///
/// - Both shapes at least 16 and `n` at most the smaller: the log-beta
///   difference is mostly `k ln p + (n - k) ln q` with `p = a / (a + b)`,
///   which together with the binomial coefficient is the binomial mass at
///   `p` in saddle-point form; three Stirling corrections remain. Directly,
///   the two log-betas are each about `(a + b) ln 2` and their difference
///   loses 1e-11 at shapes of 1e6.
/// - Shapes summing to less than `n`: as `Γ(k + a) / Γ(k + 1)`,
///   `Γ(n - k + b) / Γ(n - k + 1)` and `Γ(n + 1) / Γ(n + a + b)`, each about
///   `(a + b) ln n`. Directly, the binomial coefficient alone is about
///   `n ln 2` and loses 1e-11 at `n = 1e6`.
/// - Otherwise, directly.
fn beta_binomial_log_mass(k: f64, n: f64, a: f64, b: f64) -> f64 {
    if a >= 16.0 && b >= 16.0 && n <= a.min(b) {
        let total = a + b;
        return ln_binomial_raw(k, n, a / total, b / total)
            + ln_gamma_shift_remainder(a, k)
            + ln_gamma_shift_remainder(b, n - k)
            - ln_gamma_shift_remainder(total, n);
    }
    if a + b < n {
        return ln_gamma_ratio(k + 1.0, a - 1.0, k + a)
            + ln_gamma_ratio(n - k + 1.0, b - 1.0, (n - k) + b)
            - ln_gamma_ratio(n + 1.0, a + b - 1.0, n + (a + b))
            - ln_beta(a, b);
    }
    let choose = if k == 0.0 || k == n {
        0.0
    } else {
        -(n + 1.0).ln() - ln_beta(n - k + 1.0, k + 1.0)
    };
    choose + ln_beta(k + a, n - k + b) - ln_beta(a, b)
}

/// The beta-binomial distribution: a binomial count whose success
/// probability is a `Beta(alpha, beta)` draw.
#[derive(Debug, Clone, Copy)]
pub struct BetaBinomial;

impl BetaBinomial {
    vectorized! {
        /// `ln C(n, k) + ln B(k + alpha, n - k + beta) - ln B(alpha, beta)`,
        /// summed over the broadcast elements.
        fn lpmf(k: K, n: N; alpha: A / MA, beta: B / MB) {
            reduce("BetaBinomial::lpmf", [alpha.operand(), beta.operand()], [&k, &n],
                |[k, n], [alpha, beta], [want_a, want_b]| {
                    if !positive(alpha) || !positive(beta) || !is_count(n) {
                        return invalid();
                    }
                    if !is_count(k) || k > n {
                        return outside();
                    }
                    let value = beta_binomial_log_mass(k, n, alpha, beta);
                    let common = if want_a || want_b {
                        digamma(alpha + beta) - digamma(n + alpha + beta)
                    } else {
                        0.0
                    };
                    let da = if want_a { digamma(k + alpha) - digamma(alpha) + common } else { 0.0 };
                    let db = if want_b { digamma(n - k + beta) - digamma(beta) + common } else { 0.0 };
                    (value, [da, db])
                })
        }
    }

    /// A draw: `p ~ Beta(alpha, beta)`, then `Binomial(n, p)`.
    pub fn sample<G: Rng + ?Sized>(
        n: u64,
        alpha: f64,
        beta: f64,
        rng: &mut G,
    ) -> Result<u64, String> {
        let p = super::Beta::sample(alpha, beta, rng)
            .map_err(|e| e.replace("Beta::sample", "BetaBinomial::sample"))?;
        Binomial::sample(n, p, rng)
    }
}

/// The geometric distribution: the number of failures before the first
/// success in trials with success probability `p`, on `0, 1, 2, ...`
/// (scipy's `geom` counts trials, so its `logpmf(k + 1, p)` is this
/// `lpmf(k, p)`).
#[derive(Debug, Clone, Copy)]
pub struct Geometric;

impl Geometric {
    vectorized! {
        /// `ln p + k ln(1 - p)`, summed over the broadcast elements.
        fn lpmf(k: K; p: P / MP) {
            reduce("Geometric::lpmf", [p.operand()], [&k], |[k], [p], _| {
                if !(p > 0.0 && p <= 1.0) {
                    return invalid();
                }
                if !is_count(k) {
                    return outside();
                }
                if k == 0.0 {
                    return (p.ln(), [1.0 / p]);
                }
                (p.ln() + k * (-p).ln_1p(), [1.0 / p - k / (1.0 - p)])
            })
        }
    }

    vectorized! {
        /// `ln P(K <= k) = ln(1 - (1 - p)^(k + 1))`, summed over the
        /// broadcast elements. A `k` that is not whole counts as its floor.
        fn lcdf(k: K; p: P / MP) {
            reduce("Geometric::lcdf", [p.operand()], [&k], |[k], [p], _| {
                if !(p > 0.0 && p <= 1.0) || k.is_nan() {
                    return invalid();
                }
                if k < 0.0 {
                    return outside();
                }
                let m = k.floor() + 1.0;
                let u = -m * (-p).ln_1p();
                if u == f64::INFINITY {
                    return flat(0.0);
                }
                let h = log1m_exp_neg_slope(u);
                (log1m_exp_neg(u), [h * m / (1.0 - p)])
            })
        }
    }

    vectorized! {
        /// `ln P(K > k) = (k + 1) ln(1 - p)`, summed over the broadcast
        /// elements. A `k` that is not whole counts as its floor.
        fn lccdf(k: K; p: P / MP) {
            reduce("Geometric::lccdf", [p.operand()], [&k], |[k], [p], _| {
                if !(p > 0.0 && p <= 1.0) || k.is_nan() {
                    return invalid();
                }
                if k < 0.0 {
                    return flat(0.0);
                }
                if p == 1.0 {
                    return outside();
                }
                let m = k.floor() + 1.0;
                (m * (-p).ln_1p(), [-m / (1.0 - p)])
            })
        }
    }

    /// A draw, by inverting the distribution function.
    pub fn sample<G: Rng + ?Sized>(p: f64, rng: &mut G) -> Result<u64, String> {
        require(
            p > 0.0 && p <= 1.0,
            "Geometric::sample",
            "p must be in (0, 1]",
        )?;
        if p == 1.0 {
            return Ok(0);
        }
        let u: f64 = rng.sample(Open01);
        count_draw("Geometric::sample", (u.ln() / (-p).ln_1p()).floor())
    }
}
