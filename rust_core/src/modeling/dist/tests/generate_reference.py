"""Reference values for the `modeling::dist` tests.

Every value is computed with mpmath at 60 significant digits from the
textbook definition of the density or distribution function (written here
independently of the Rust code), then rounded to the nearest f64. Where
scipy has the same function, the script also evaluates scipy and reports
the largest relative disagreement, as a check on the formulas below: the
mpmath and scipy values come from independent implementations, so a
parameterization mistake in either shows up as a large disagreement. Tail
points where scipy itself loses precision are expected to disagree and are
listed so they can be read, not hidden.

Run from the repository root (mpmath 1.4.1, scipy 1.12.0, numpy 1.26.4 were
used for the committed file):

    PYTHONPATH=<dir with mpmath> .venv/bin/python \
        rust_core/src/modeling/dist/tests/generate_reference.py \
        > rust_core/src/modeling/dist/tests/reference_values.rs
    cargo fmt --all

The scipy comparison goes to stderr.
"""

import math
import sys

import mpmath as mp
import numpy as np
import scipy
import scipy.stats as st

mp.mp.dps = 60
INF = mp.inf


def m(x):
    return mp.mpf(x)


# ---------------------------------------------------------------------------
# Tail-safe building blocks. Each distribution function is computed through
# its smaller tail, so log(cdf) and log(sf) both keep full precision.
# ---------------------------------------------------------------------------


def log_from_tails(cdf, sf):
    """(ln cdf, ln sf) from the two tails, each computed directly."""
    lc = mp.log(cdf) if cdf < 0.5 else mp.log1p(-sf)
    ls = mp.log(sf) if sf < 0.5 else mp.log1p(-cdf)
    return lc, ls


def normal_tails(z):
    z = m(z)
    return mp.ncdf(z), mp.ncdf(-z)


# ---------------------------------------------------------------------------
# Densities (natural log), from the definitions.
# ---------------------------------------------------------------------------


def normal_lpdf(x, mu, s):
    z = (m(x) - mu) / s
    return -z * z / 2 - mp.log(s) - mp.log(2 * mp.pi) / 2


def student_t_lpdf(x, nu, mu, s):
    nu, t = m(nu), (m(x) - mu) / s
    return (mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.log(nu * mp.pi) / 2 - mp.log(s)
            - (nu + 1) / 2 * mp.log(1 + t * t / nu))


def cauchy_lpdf(x, mu, s):
    t = (m(x) - mu) / s
    return -mp.log(mp.pi) - mp.log(s) - mp.log(1 + t * t)


def cauchy_tails(t):
    t = m(t)
    # F = 1/2 + atan(t)/pi. Each tail beyond |t| is atan(1/|t|)/pi exactly,
    # which keeps its digits at t = -1e200 where 1/2 + atan(t)/pi cancels.
    if t == 0:
        return mp.mpf(1) / 2, mp.mpf(1) / 2
    tail = mp.atan(1 / abs(t)) / mp.pi
    return (tail, 1 - tail) if t < 0 else (1 - tail, tail)


def laplace_lpdf(x, mu, b):
    return -mp.log(2 * m(b)) - abs(m(x) - mu) / b


def laplace_tails(z):
    z = m(z)
    if z < 0:
        return mp.exp(z) / 2, 1 - mp.exp(z) / 2
    return 1 - mp.exp(-z) / 2, mp.exp(-z) / 2


def logistic_lpdf(x, mu, s):
    z = (m(x) - mu) / s
    return -z - mp.log(s) - 2 * mp.log1p(mp.exp(-z))


def logistic_tails(z):
    z = m(z)
    return 1 / (1 + mp.exp(-z)), 1 / (1 + mp.exp(z))


def gumbel_lpdf(x, mu, b):
    z = (m(x) - mu) / b
    return -mp.log(b) - z - mp.exp(-z)


def gumbel_tails(z):
    w = mp.exp(-m(z))
    return mp.exp(-w), -mp.expm1(-w)


def skew_normal_lpdf(x, xi, omega, alpha):
    z = (m(x) - xi) / omega
    return mp.log(2) + normal_lpdf(z, 0, 1) - mp.log(omega) + mp.log(mp.ncdf(alpha * z))


def half_normal_lpdf(x, s):
    return mp.log(2) + normal_lpdf(x, 0, s)


def half_normal_tails(z):
    z = m(z)
    # P(|Z| <= z) = erf(z / sqrt 2), tail erfc(z / sqrt 2).
    return mp.erf(z / mp.sqrt(2)), mp.erfc(z / mp.sqrt(2))


def half_cauchy_lpdf(x, s):
    return mp.log(2) + cauchy_lpdf(x, 0, s)


def half_cauchy_tails(t):
    t = m(t)
    return 2 * mp.atan(t) / mp.pi, 2 * mp.atan(1 / t) / mp.pi


def half_student_t_lpdf(x, nu, s):
    return mp.log(2) + student_t_lpdf(x, nu, 0, s)


def exponential_lpdf(x, lam):
    return mp.log(lam) - m(lam) * x


def exponential_tails(x, lam):
    u = m(lam) * x
    return -mp.expm1(-u), mp.exp(-u)


def gamma_lpdf(x, a, b):
    a, b, x = m(a), m(b), m(x)
    return a * mp.log(b) - mp.loggamma(a) + (a - 1) * mp.log(x) - b * x


def inverse_gamma_lpdf(x, a, b):
    a, b, x = m(a), m(b), m(x)
    return a * mp.log(b) - mp.loggamma(a) - (a + 1) * mp.log(x) - b / x


def weibull_lpdf(x, a, s):
    a, s, x = m(a), m(s), m(x)
    return mp.log(a / s) + (a - 1) * mp.log(x / s) - (x / s) ** a


def weibull_tails(x, a, s):
    w = (m(x) / s) ** a
    return -mp.expm1(-w), mp.exp(-w)


def lognormal_lpdf(x, mu, s):
    return normal_lpdf(mp.log(x), mu, s) - mp.log(x)


def beta_lpdf(x, a, b):
    a, b, x = m(a), m(b), m(x)
    return ((a - 1) * mp.log(x) + (b - 1) * mp.log1p(-x)
            - (mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)))


def uniform_lpdf(x, lo, hi):
    return -mp.log(m(hi) - lo)


def uniform_tails(x, lo, hi):
    w = m(hi) - lo
    return (m(x) - lo) / w, (m(hi) - x) / w


# ---------------------------------------------------------------------------
# Points. Each table row is the Rust function's arguments in order, then
# the value. Typical points first, then tails and extreme parameters.
# ---------------------------------------------------------------------------

LOCATION_POINTS = [
    # (x, mu, scale)
    (0.3, 0.0, 1.0), (-1.7, 0.5, 2.0), (2.5, -1.0, 0.3), (0.0, 0.0, 1.0),
    (5.0, 0.0, 1.0), (-5.0, 0.0, 1.0), (12.0, 1.0, 1.5), (-30.0, 0.0, 1.0),
    (38.0, 0.0, 1.0), (1e-8, 0.0, 1e-10), (1e6, -3.0, 1e4), (-2e3, 1e3, 1e2),
    (1.0 + 1e-12, 1.0, 1e-9), (3.0, 3.0, 1e10), (-1e8, 0.0, 1.0),
]

CDF_Z = [-40.0, -38.0, -20.0, -10.0, -5.0, -1.5, -0.3, 0.0, 0.2, 1.0, 3.0, 8.0, 12.0, 30.0, 40.0]

STUDENT_T_POINTS = [
    # (x, nu, mu, sigma)
    (0.3, 3.0, 0.0, 1.0), (-2.0, 1.0, 0.5, 2.0), (4.0, 0.5, 0.0, 1.0), (1e3, 2.5, 0.0, 1.0),
    (-1e8, 4.0, 1.0, 3.0), (0.7, 1e3, 0.0, 1.0), (2.0, 1e8, 0.0, 1.0), (-1.0, 1e15, 0.0, 1.0),
    (1.5, 0.01, 0.0, 1.0), (30.0, 30.0, 0.0, 1.0), (1e200, 5.0, 0.0, 1.0),
    (0.0, 7.0, 0.0, 1e-8),
]

SKEW_NORMAL_POINTS = [
    # (x, xi, omega, alpha)
    (0.3, 0.0, 1.0, 0.0), (0.3, 0.0, 1.0, 2.0), (-1.2, 0.5, 2.0, -3.0), (-4.0, 0.0, 1.0, 5.0),
    (4.0, 0.0, 1.0, -8.0), (2.0, 1.0, 0.5, 30.0), (-0.5, 0.0, 1.0, 1e3), (10.0, 0.0, 1.0, 0.5),
]

HALF_POINTS = [
    # (x, scale)
    (0.0, 1.0), (0.3, 1.0), (2.0, 0.5), (1e-9, 1.0), (40.0, 1.0), (7.0, 3.0), (1e-300, 1e-300),
    (1e5, 1e-3), (1.0, 1e8),
]

HALF_STUDENT_T_POINTS = [
    # (x, nu, sigma)
    (0.0, 3.0, 1.0), (0.3, 3.0, 1.0), (5.0, 1.0, 2.0), (1e6, 2.0, 1.0), (0.5, 1e9, 1.0),
    (2.0, 0.2, 1.0),
]

EXPONENTIAL_POINTS = [
    # (x, lambda)
    (0.0, 1.0), (0.5, 2.0), (3.0, 0.1), (1e-12, 1.0), (700.0, 1.0), (1e5, 0.01), (2.0, 1e-300),
    (1e-300, 1e300), (40.0, 1.0),
]

GAMMA_POINTS = [
    # (x, alpha, beta)
    (1.0, 1.0, 1.0), (0.5, 2.0, 3.0), (3.0, 0.5, 1.0), (1e-10, 0.3, 2.0), (1e-10, 4.0, 2.0),
    (50.0, 2.0, 1.0), (1e6, 1e6, 1.0), (1.0005e6, 1e6, 1.0), (2.0, 1e-8, 1.0), (1e4, 1e4, 1.0),
    (0.03, 1e3, 3e4), (1e-300, 0.5, 1.0), (700.0, 1.5, 0.5),
]

INVERSE_GAMMA_POINTS = [
    # (x, alpha, beta)
    (1.0, 1.0, 1.0), (0.5, 2.0, 3.0), (3.0, 0.5, 1.0), (1e-3, 3.0, 1.0), (1e5, 2.5, 4.0),
    (1e-6, 1e6, 1.0), (1.0, 1e6, 1e6), (1e-100, 1.0, 1e-100), (2.0, 1e-8, 1.0),
]

WEIBULL_POINTS = [
    # (x, alpha, sigma)
    (1.0, 1.0, 1.0), (0.5, 2.0, 3.0), (3.0, 0.5, 1.0), (1e-8, 1.5, 1.0), (10.0, 5.0, 2.0),
    (1e-3, 0.2, 10.0), (2.0, 50.0, 1.9), (1e4, 1.0, 1.0), (1.5, 1e-3, 1.0),
]

LOGNORMAL_POINTS = [
    # (x, mu, sigma)
    (1.0, 0.0, 1.0), (0.5, 1.0, 2.0), (10.0, 0.0, 0.25), (1e-30, 0.0, 1.0), (1e30, 2.0, 3.0),
    (2.0, 0.69, 1e-3), (1e-300, 0.0, 30.0), (1e5, 0.0, 1.0),
]

BETA_POINTS = [
    # (x, alpha, beta)
    (0.3, 2.0, 3.0), (0.5, 1.0, 1.0), (0.9, 0.5, 0.5), (1e-10, 0.3, 4.0), (1e-10, 4.0, 2.0),
    (0.999999, 2.0, 0.2), (0.5, 1e6, 1e6), (0.5001, 1e6, 1e6), (0.25, 1e4, 3e4), (1e-5, 1e-6, 1.0),
    (0.4, 30.0, 0.5), (0.6, 2.5, 2.5), (0.01, 1e3, 5.0),
]

UNIFORM_POINTS = [
    # (x, lower, upper)
    (0.3, 0.0, 1.0), (-1.0, -2.0, 5.0), (1e-10, 0.0, 1.0), (0.999999999, 0.0, 1.0), (1e5, -1e6, 1e6),
    (3.0, 3.0 - 1e-9, 3.0 + 1e-9),
]


# ---------------------------------------------------------------------------
# Discrete distributions. Rows are the counts first (k, then n where there
# is one), then the real parameters, then the value.
# ---------------------------------------------------------------------------


def log_choose(n, k):
    n, k = m(n), m(k)
    return mp.loggamma(n + 1) - mp.loggamma(k + 1) - mp.loggamma(n - k + 1)


def xlogy(x, y):
    """x ln y, with 0 ln 0 = 0."""
    return m(0) if x == 0 else m(x) * mp.log(y)


def bernoulli_lpmf(k, p):
    return mp.log(p) if k == 1 else mp.log1p(-m(p))


def bernoulli_logit_lpmf(k, eta):
    eta = m(eta)
    return -mp.log1p(mp.exp(-eta)) if k == 1 else -mp.log1p(mp.exp(eta))


def binomial_lpmf(k, n, p):
    return log_choose(n, k) + xlogy(k, m(p)) + xlogy(n - k, 1 - m(p))


def binomial_logit_lpmf(k, n, eta):
    eta = m(eta)
    p, q = 1 / (1 + mp.exp(-eta)), 1 / (1 + mp.exp(eta))
    return log_choose(n, k) + xlogy(k, p) + xlogy(n - k, q)


def poisson_lpmf(k, lam):
    return xlogy(k, m(lam)) - lam - mp.loggamma(m(k) + 1)


def poisson_log_lpmf(k, eta):
    return m(k) * eta - mp.exp(eta) - mp.loggamma(m(k) + 1)


def negative_binomial_lpmf(k, mu, phi):
    k, mu, phi = m(k), m(mu), m(phi)
    return (mp.loggamma(k + phi) - mp.loggamma(phi) - mp.loggamma(k + 1)
            + phi * mp.log(phi / (mu + phi)) + xlogy(k, mu / (mu + phi)))


def log_beta(a, b):
    return mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(m(a) + b)


def beta_binomial_lpmf(k, n, a, b):
    k, n, a, b = m(k), m(n), m(a), m(b)
    return log_choose(n, k) + log_beta(k + a, n - k + b) - log_beta(a, b)


def geometric_lpmf(k, p):
    return mp.log(p) + xlogy(k, 1 - m(p))


def geometric_tails(k, p):
    survival = (1 - m(p)) ** (m(k) + 1)
    return 1 - survival, survival


def bernoulli_tails(k, p):
    # P(K <= k) for k = 0 is 1 - p; P(K > 0) = p.
    return 1 - m(p), m(p)


def bernoulli_logit_tails(k, eta):
    eta = m(eta)
    return 1 / (1 + mp.exp(eta)), 1 / (1 + mp.exp(-eta))


BERNOULLI_POINTS = [(0, 0.3), (1, 0.3), (1, 1e-12), (0, 1e-12), (1, 0.999999), (0, 0.5)]
BERNOULLI_LOGIT_POINTS = [(0, 0.3), (1, 0.3), (1, -40.0), (0, 40.0), (1, 40.0), (0, -800.0), (1, 800.0)]
BINOMIAL_POINTS = [
    # (k, n, p)
    (3, 10, 0.3), (0, 10, 0.3), (10, 10, 0.3), (0, 5, 0.0), (5, 5, 1.0), (500000, 1000000, 0.5),
    (499000, 1000000, 0.5), (1, 1000, 1e-6), (999, 1000, 0.999999), (7, 40, 0.01), (0, 1000000, 1e-7),
]
BINOMIAL_LOGIT_POINTS = [
    # (k, n, eta)
    (3, 10, -0.8), (0, 10, 2.0), (10, 10, 2.0), (500000, 1000000, 0.0), (1, 1000, -14.0),
    (999, 1000, 14.0), (2, 5, 40.0), (2, 5, -800.0), (0, 7, -800.0),
]
POISSON_POINTS = [
    # (k, lambda)
    (0, 1.0), (3, 2.5), (15, 15.0), (16, 15.0), (1000000, 1000000.0), (1001000, 1000000.0),
    (0, 1e-300), (5, 1e-10), (100, 3.0), (0, 0.0), (2, 1e-200), (40, 1e3),
]
POISSON_LOG_POINTS = [
    # (k, eta)
    (0, 0.0), (3, 0.9), (15, 2.70805020110221), (1000000, 13.815510557964274), (5, -30.0),
    (2, -800.0), (0, -800.0), (100, 1.0), (40, 7.0),
]
NEGATIVE_BINOMIAL_POINTS = [
    # (k, mu, phi)
    (0, 2.0, 1.0), (3, 2.0, 0.5), (10, 3.5, 7.0), (1000, 1000.0, 1e6), (1000, 1e3, 1e-3),
    (0, 1e-8, 2.0), (50, 3.0, 1e12), (100000, 99000.0, 50.0), (5, 1e6, 0.1), (2, 1e-3, 1e-3),
]
BETA_BINOMIAL_POINTS = [
    # (k, n, alpha, beta)
    (3, 10, 2.0, 3.0), (0, 10, 0.5, 0.5), (10, 10, 0.5, 0.5), (500, 1000, 1e6, 1e6),
    (1, 1000, 1e-3, 2.0), (40, 100, 30.0, 70.0), (0, 0, 2.0, 3.0), (7, 7, 1e4, 1.0),
    (900, 1000, 1e6, 1e6), (20, 100, 20.0, 30.0), (15, 40, 1e3, 2e3), (300, 1000, 50.0, 100.0),
    (50000, 100000, 1e5, 1e5), (300000, 1000000, 3.0, 7.0), (3, 50, 16.0, 1e8),
]
GEOMETRIC_POINTS = [(0, 0.3), (5, 0.3), (0, 1.0), (1000, 1e-3), (3, 1e-12), (50, 0.9), (10**7, 1e-6)]


def location_cdf_rows(tails_of, extra_points=None):
    rows_c, rows_s = [], []
    for z in CDF_Z:
        for mu, s in [(0.0, 1.0), (1.5, 2.0)]:
            x = mu + s * z
            c, sf = tails_of((m(x) - mu) / s)
            lc, ls = log_from_tails(c, sf)
            rows_c.append((x, mu, s, lc))
            rows_s.append((x, mu, s, ls))
    return rows_c, rows_s


def tables():
    t = {}

    def add(name, rows):
        t[name] = rows

    add("NORMAL_LPDF", [p + (normal_lpdf(*p),) for p in LOCATION_POINTS])
    c, s = location_cdf_rows(normal_tails)
    add("NORMAL_LCDF", c)
    add("NORMAL_LCCDF", s)

    add("STUDENT_T_LPDF", [p + (student_t_lpdf(*p),) for p in STUDENT_T_POINTS])

    add("CAUCHY_LPDF", [p + (cauchy_lpdf(*p),) for p in LOCATION_POINTS])
    c, s = location_cdf_rows(cauchy_tails)
    big = [(-1e10, 0.0, 1.0), (1e10, 0.0, 1.0), (-1e200, 0.0, 1.0), (1e200, 0.0, 1.0)]
    for p in big:
        lc, ls = log_from_tails(*cauchy_tails((m(p[0]) - p[1]) / p[2]))
        c.append(p + (lc,))
        s.append(p + (ls,))
    add("CAUCHY_LCDF", c)
    add("CAUCHY_LCCDF", s)

    add("LAPLACE_LPDF", [p + (laplace_lpdf(*p),) for p in LOCATION_POINTS])
    c, s = location_cdf_rows(laplace_tails)
    add("LAPLACE_LCDF", c)
    add("LAPLACE_LCCDF", s)

    add("LOGISTIC_LPDF", [p + (logistic_lpdf(*p),) for p in LOCATION_POINTS])
    c, s = location_cdf_rows(logistic_tails)
    add("LOGISTIC_LCDF", c)
    add("LOGISTIC_LCCDF", s)

    gumbel_points = [p for p in LOCATION_POINTS if (m(p[0]) - p[1]) / p[2] > -500]
    add("GUMBEL_LPDF", [p + (gumbel_lpdf(*p),) for p in gumbel_points])
    c, s = location_cdf_rows(gumbel_tails)
    for p in [(-3.0, 0.0, 1.0), (-6.0, 0.0, 1.0), (50.0, 0.0, 1.0), (700.0, 0.0, 1.0)]:
        lc, ls = log_from_tails(*gumbel_tails((m(p[0]) - p[1]) / p[2]))
        c.append(p + (lc,))
        s.append(p + (ls,))
    add("GUMBEL_LCDF", c)
    add("GUMBEL_LCCDF", s)

    add("SKEW_NORMAL_LPDF", [p + (skew_normal_lpdf(*p),) for p in SKEW_NORMAL_POINTS])

    add("HALF_NORMAL_LPDF", [p + (half_normal_lpdf(*p),) for p in HALF_POINTS])
    c, s = [], []
    for p in HALF_POINTS:
        if p[0] > 0:
            lc, ls = log_from_tails(*half_normal_tails(m(p[0]) / p[1]))
            c.append(p + (lc,))
            s.append(p + (ls,))
    add("HALF_NORMAL_LCDF", c)
    add("HALF_NORMAL_LCCDF", s)

    add("HALF_CAUCHY_LPDF", [p + (half_cauchy_lpdf(*p),) for p in HALF_POINTS])
    c, s = [], []
    for p in HALF_POINTS + [(1e10, 1.0), (1e200, 1.0)]:
        if p[0] > 0:
            lc, ls = log_from_tails(*half_cauchy_tails(m(p[0]) / p[1]))
            c.append(p + (lc,))
            s.append(p + (ls,))
    add("HALF_CAUCHY_LCDF", c)
    add("HALF_CAUCHY_LCCDF", s)

    add("HALF_STUDENT_T_LPDF", [p + (half_student_t_lpdf(*p),) for p in HALF_STUDENT_T_POINTS])

    add("EXPONENTIAL_LPDF", [p + (exponential_lpdf(*p),) for p in EXPONENTIAL_POINTS])
    c, s = [], []
    for p in EXPONENTIAL_POINTS:
        if p[0] > 0:
            lc, ls = log_from_tails(*exponential_tails(*p))
            c.append(p + (lc,))
            s.append(p + (ls,))
    add("EXPONENTIAL_LCDF", c)
    add("EXPONENTIAL_LCCDF", s)

    add("GAMMA_LPDF", [p + (gamma_lpdf(*p),) for p in GAMMA_POINTS])
    add("INVERSE_GAMMA_LPDF", [p + (inverse_gamma_lpdf(*p),) for p in INVERSE_GAMMA_POINTS])

    add("WEIBULL_LPDF", [p + (weibull_lpdf(*p),) for p in WEIBULL_POINTS])
    c, s = [], []
    for p in WEIBULL_POINTS:
        lc, ls = log_from_tails(*weibull_tails(*p))
        c.append(p + (lc,))
        s.append(p + (ls,))
    add("WEIBULL_LCDF", c)
    add("WEIBULL_LCCDF", s)

    add("LOGNORMAL_LPDF", [p + (lognormal_lpdf(*p),) for p in LOGNORMAL_POINTS])
    c, s = [], []
    for p in LOGNORMAL_POINTS:
        lc, ls = log_from_tails(*normal_tails((mp.log(p[0]) - p[1]) / p[2]))
        c.append(p + (lc,))
        s.append(p + (ls,))
    add("LOGNORMAL_LCDF", c)
    add("LOGNORMAL_LCCDF", s)

    add("BETA_LPDF", [p + (beta_lpdf(*p),) for p in BETA_POINTS])

    add("UNIFORM_LPDF", [p + (uniform_lpdf(*p),) for p in UNIFORM_POINTS])
    c, s = [], []
    for p in UNIFORM_POINTS:
        lc, ls = log_from_tails(*uniform_tails(*p))
        c.append(p + (lc,))
        s.append(p + (ls,))
    add("UNIFORM_LCDF", c)
    add("UNIFORM_LCCDF", s)
    add("BERNOULLI_LPMF", [p + (bernoulli_lpmf(*p),) for p in BERNOULLI_POINTS])
    add("BERNOULLI_LCDF", [p + (mp.log(bernoulli_tails(*p)[0]),) for p in BERNOULLI_POINTS if p[0] == 0])
    add("BERNOULLI_LCCDF", [p + (mp.log(bernoulli_tails(*p)[1]),) for p in BERNOULLI_POINTS if p[0] == 0])
    add("BERNOULLI_LOGIT_LPMF", [p + (bernoulli_logit_lpmf(*p),) for p in BERNOULLI_LOGIT_POINTS])
    add("BERNOULLI_LOGIT_LCDF",
        [p + (mp.log(bernoulli_logit_tails(*p)[0]),) for p in BERNOULLI_LOGIT_POINTS if p[0] == 0])
    add("BERNOULLI_LOGIT_LCCDF",
        [p + (mp.log(bernoulli_logit_tails(*p)[1]),) for p in BERNOULLI_LOGIT_POINTS if p[0] == 0])
    add("BINOMIAL_LPMF", [p + (binomial_lpmf(*p),) for p in BINOMIAL_POINTS])
    add("BINOMIAL_LOGIT_LPMF", [p + (binomial_logit_lpmf(*p),) for p in BINOMIAL_LOGIT_POINTS])
    add("POISSON_LPMF", [p + (poisson_lpmf(*p),) for p in POISSON_POINTS])
    add("POISSON_LOG_LPMF", [p + (poisson_log_lpmf(*p),) for p in POISSON_LOG_POINTS])
    add("NEGATIVE_BINOMIAL_LPMF", [p + (negative_binomial_lpmf(*p),) for p in NEGATIVE_BINOMIAL_POINTS])
    add("BETA_BINOMIAL_LPMF", [p + (beta_binomial_lpmf(*p),) for p in BETA_BINOMIAL_POINTS])
    add("GEOMETRIC_LPMF", [p + (geometric_lpmf(*p),) for p in GEOMETRIC_POINTS])
    c, s = [], []
    for p in GEOMETRIC_POINTS:
        lc, ls = log_from_tails(*geometric_tails(*p))
        c.append(p + (lc,))
        s.append(p + (ls,))
    add("GEOMETRIC_LCDF", c)
    add("GEOMETRIC_LCCDF", [r for r in s if r[1] < 1.0])
    return t


# ---------------------------------------------------------------------------
# scipy, for the cross-check only.
# ---------------------------------------------------------------------------


DISCRETE = {"BERNOULLI", "BERNOULLI_LOGIT", "BINOMIAL", "BINOMIAL_LOGIT", "POISSON", "POISSON_LOG",
            "NEGATIVE_BINOMIAL", "BETA_BINOMIAL", "GEOMETRIC"}


def scipy_value(name, row):
    a = row[:-1]
    kind = name.rsplit("_", 1)[1]
    method = {"LPDF": "logpdf", "LPMF": "logpdf", "LCDF": "logcdf", "LCCDF": "logsf"}[kind]
    base = name.rsplit("_", 1)[0]
    x = a[0]
    if base == "NORMAL":
        d = st.norm(a[1], a[2])
    elif base == "STUDENT_T":
        d = st.t(a[1], a[2], a[3])
    elif base == "CAUCHY":
        d = st.cauchy(a[1], a[2])
    elif base == "LAPLACE":
        d = st.laplace(a[1], a[2])
    elif base == "LOGISTIC":
        d = st.logistic(a[1], a[2])
    elif base == "GUMBEL":
        d = st.gumbel_r(a[1], a[2])
    elif base == "SKEW_NORMAL":
        d = st.skewnorm(a[3], a[1], a[2])
    elif base == "HALF_NORMAL":
        d = st.halfnorm(scale=a[1])
    elif base == "HALF_CAUCHY":
        d = st.halfcauchy(scale=a[1])
    elif base == "HALF_STUDENT_T":
        return math.log(2) + st.t(a[1], 0, a[2]).logpdf(x)
    elif base == "EXPONENTIAL":
        d = st.expon(scale=1 / a[1])
    elif base == "GAMMA":
        d = st.gamma(a[1], scale=1 / a[2])
    elif base == "INVERSE_GAMMA":
        d = st.invgamma(a[1], scale=a[2])
    elif base == "WEIBULL":
        d = st.weibull_min(a[1], scale=a[2])
    elif base == "LOGNORMAL":
        d = st.lognorm(a[2], scale=math.exp(a[1]))
    elif base == "BETA":
        d = st.beta(a[1], a[2])
    elif base == "UNIFORM":
        d = st.uniform(a[1], a[2] - a[1])
    elif base == "BERNOULLI":
        d = st.bernoulli(a[1])
    elif base == "BERNOULLI_LOGIT":
        d = st.bernoulli(1 / (1 + math.exp(-a[1]))) if abs(a[1]) < 700 else None
        if d is None:
            return None
    elif base == "BINOMIAL":
        d = st.binom(a[1], a[2])
    elif base == "BINOMIAL_LOGIT":
        if abs(a[2]) > 700:
            return None
        d = st.binom(a[1], 1 / (1 + math.exp(-a[2])))
    elif base == "POISSON":
        d = st.poisson(a[1])
    elif base == "POISSON_LOG":
        d = st.poisson(math.exp(a[1]))
    elif base == "NEGATIVE_BINOMIAL":
        d = st.nbinom(a[2], a[2] / (a[1] + a[2]))
    elif base == "BETA_BINOMIAL":
        d = st.betabinom(a[1], a[2], a[3])
    elif base == "GEOMETRIC":
        d = st.geom(a[1])
        x = a[0] + 1
    else:
        return None
    method = method.replace("logpdf", "logpmf") if base in DISCRETE else method
    with np.errstate(all="ignore"):
        return float(getattr(d, method)(x))


def rust_float(v):
    v = float(v)
    if v == math.inf:
        return "f64::INFINITY"
    if v == -math.inf:
        return "f64::NEG_INFINITY"
    r = repr(v)
    if "e" not in r and "." not in r and "inf" not in r:
        r += ".0"
    return r


def main():
    t = tables()
    out = [
        "//! Reference values for the `modeling::dist` tests, generated by",
        "//! `generate_reference.py` in this directory with mpmath "
        + mp.__version__ + " at 60 significant",
        "//! digits (cross-checked against scipy " + scipy.__version__ + ") and rounded to the",
        "//! nearest f64. Each row is the Rust function's arguments in order,",
        "//! then the value. Do not edit by hand; rerun the script.",
        "#![allow(clippy::approx_constant)]",
        "",
    ]
    worst = []
    for name, rows in t.items():
        width = len(rows[0])
        out.append(f"pub(super) const {name}: &[[f64; {width}]] = &[")
        for row in rows:
            out.append("    [" + ", ".join(rust_float(v) for v in row) + "],")
            ref = float(row[-1])
            sv = scipy_value(name, row)
            if sv is not None and math.isfinite(ref):
                err = abs(sv - ref) / max(abs(ref), 1e-300)
                worst.append((err, name, row[:-1], sv, ref))
        out.append("];")
        out.append("")
    print("\n".join(out))
    worst.sort(key=lambda w: -w[0] if math.isfinite(w[0]) else -1e300)
    print("largest scipy disagreements (relative):", file=sys.stderr)
    for err, name, args, sv, ref in worst[:40]:
        print(f"  {err:.3e} {name} {tuple(float(a) for a in args)} scipy {sv!r} mpmath {ref!r}",
              file=sys.stderr)
    by_name = {}
    for err, name, *_ in worst:
        by_name[name] = max(by_name.get(name, 0.0), err if math.isfinite(err) else math.inf)
    print("worst per table:", file=sys.stderr)
    for name, err in by_name.items():
        print(f"  {name}: {err:.3e}", file=sys.stderr)


if __name__ == "__main__":
    main()
