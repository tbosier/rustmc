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
from mpmath.libmp import NoConvergence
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
    incomplete_tables(add)
    return t


# ---------------------------------------------------------------------------
# Distribution functions through the regularized incomplete gamma and beta
# functions (mpmath's gammainc and betainc), and their partials. Every value
# here is computed at 60 and again at 100 digits and the two must agree to
# 40 digits, so a slowly converging mpmath evaluation cannot pass unnoticed.
# The partials are mpmath's numerical derivatives (mp.diff) of the same
# functions, at 60 and 100 digits, which must agree to 30 significant
# digits. Poisson and binomial values at small
# counts are also checked against direct sums of the mass function.
# ---------------------------------------------------------------------------


def stable(f, *args):
    """f(*args) at 60 digits, after checking it against 100 digits."""
    with mp.workdps(100):
        hi = f(*args)
    lo = f(*args)
    if mp.isinf(hi) or mp.isinf(lo):
        assert hi == lo, (f.__name__, args, lo, hi)
        return lo
    scale = max(abs(hi), mp.mpf(10) ** -300)
    assert abs(lo - hi) <= mp.mpf(10) ** -40 * scale, (f.__name__, args, lo, hi)
    return lo


def gamma_tails(a, z):
    a, z = m(a), m(z)
    try:
        return (mp.gammainc(a, 0, z, regularized=True), mp.gammainc(a, z, INF, regularized=True))
    except NoConvergence:
        pass
    # mpmath's gammainc does not pass maxterms on, and its series gives up
    # at shapes near 1e6. Kummer's series instead, P(a, z) = z^a e^-z /
    # Gamma(a + 1) 1F1(1; a + 1; z), with Q = 1 - P at a working precision
    # raised by the digits Q can lose (Q is at least about the prefactor).
    # a ln z cancels against z and ln Gamma(a + 1), so the prefactor also
    # needs the digits of a ln z.
    with mp.workdps(30):
        rough = a * mp.log(z) - z - mp.loggamma(a + 1)
        extra = int(max(0, -rough) / mp.log(10) + mp.log10(abs(a * mp.log(z)) + 1)) + 20
    with mp.workdps(mp.mp.dps + extra):
        log_front = a * mp.log(z) - z - mp.loggamma(a + 1)
        lower = mp.exp(log_front) * mp.hyp1f1(1, a + 1, z, maxterms=10**7)
        upper = 1 - lower
    return +lower, +upper


def series_steps(p, q, u):
    """Steps through beta_series(p, q, u) in floats, yielding until the
    terms are negligible (1e-74 of the sum)."""
    log_term, log_sum, n = 0.0, 0.0, 0
    while log_term > log_sum - 170.0:
        log_term += math.log((p + q + n) * u / (p + 1 + n))
        log_sum = max(log_sum, log_term) + math.log1p(math.exp(-abs(log_sum - log_term)))
        n += 1
        yield


def lower_series_is_shorter(a, b, x, y):
    """Whether the series for I_x(a, b) converges in fewer terms than the
    one for I_y(b, a): both are stepped together, and the first to finish
    wins, so a slow one is never run to the end."""
    lower, upper = series_steps(a, b, x), series_steps(b, a, y)
    while True:
        if next(lower, "end") == "end":
            return True
        if next(upper, "end") == "end":
            return False


def beta_series(p, q, u, v):
    """I_u(p, q) by the series of positive terms (A&S 26.5.23 with 15.1.1):
    u^p v^q / (p B(p, q)) * sum_n (p + q)_n / (p + 1)_n u^n, with v = 1 - u."""
    tol = mp.mpf(10) ** -(mp.mp.dps + 5)
    term = total = mp.mpf(1)
    n = 0
    while True:
        term *= (p + q + n) * u / (p + 1 + n)
        total += term
        n += 1
        if term < tol * total:
            break
    log_front = (p * mp.log(u) + q * mp.log(v) - mp.log(p)
                 - mp.loggamma(p) - mp.loggamma(q) + mp.loggamma(p + q))
    return mp.exp(log_front) * total


def beta_tails_by_series(a, b, x, y=None):
    """Both tails of I_x(a, b) from the series, summing whichever tail needs
    fewer terms and taking the other as its complement, with the working
    precision raised until the smaller tail keeps every digit."""
    a, b, x = m(a), m(b), m(x)
    y = 1 - x if y is None else m(y)
    if float(x) == 0 or float(y) == 0:
        # A variable that underflows a double (the step estimate below
        # works in doubles): its own series converges at once.
        direct_lower = float(x) == 0
    else:
        direct_lower = lower_series_is_shorter(float(a), float(b), float(x), float(y))
    base = mp.mp.dps
    # The log-gammas grow like the shapes, and cancel to that many digits
    # (19 at a shape of 5e19).
    extra = 20 + max(0, int(mp.log10(max(a, b))))
    # The smaller of x and y is taken as given (to the 60 digits it was
    # computed with) and the larger as 1 minus it at each working
    # precision: the series assumes y = 1 - x exactly, and a y that misses
    # by 1e-60 puts an error of b * 1e-60 into a sum the complement may
    # need to 1e-200.
    given_is_x = x <= y
    given = x if given_is_x else y
    while True:
        with mp.workdps(base + extra):
            x, y = (given, 1 - given) if given_is_x else (1 - given, given)
            if direct_lower:
                lower = beta_series(a, b, x, y)
                upper = 1 - lower
            else:
                upper = beta_series(b, a, y, x)
                lower = 1 - upper
        # Only the tail taken as a complement needs the extra precision; the
        # summed one keeps its relative precision however small.
        small = upper if direct_lower else lower
        if small > mp.mpf(10) ** -(extra - 15):
            return +lower, +upper
        extra = 2 * extra + (int(-mp.log10(small)) if small > 0 else base)
        assert extra < 20000, ("the beta series did not settle", a, b, x)


def beta_tails(a, b, x, y=None):
    """Both tails of the regularized incomplete beta function: mpmath's
    betainc for shapes up to 1e3, and above that the positive series (where
    betainc's alternating hypergeometric sum takes minutes per value).

    y = 1 - x can be given when the caller has it more precisely than 1 - x
    (x = w = t^2 / (nu + t^2) for a Student's t, whose complement z = nu /
    (nu + t^2) is near 1 for small t and loses the variation in t to
    rounding if it is formed as 1 - w)."""
    a, b, x = m(a), m(b), m(x)
    y = 1 - x if y is None else m(y)
    if max(a, b) > 1000:
        return beta_tails_by_series(a, b, x, y)
    # betainc(a, b, x, 1) is 1 minus the lower tail, which keeps only a few
    # digits of a tail like 1e-54; the upper tail is the lower tail of the
    # reflected function, I_y(b, a), which mpmath sums directly. Its
    # hypergeometric sum is slow with the variable near 1 (minutes at 1 -
    # 1e-400), so a tail whose variable is above 0.9 is the complement of
    # the other, unless that leaves it with fewer than 30 of the 60 digits.
    lower = upper = None
    if x <= 0.9:
        lower = mp.betainc(a, b, 0, x, regularized=True)
    if y <= 0.9:
        upper = mp.betainc(b, a, 0, y, regularized=True)
    if lower is None:
        lower = 1 - upper
        if lower < mp.mpf(10) ** -30:
            lower = mp.betainc(a, b, 0, x, regularized=True)
    if upper is None:
        upper = 1 - lower
        if upper < mp.mpf(10) ** -30:
            upper = mp.betainc(b, a, 0, y, regularized=True)
    return lower, upper


def check_beta_series():
    """The series route agrees with mpmath's betainc where both are quick."""
    for a, b, x in [(500.0, 700.0, 0.4), (300.5, 0.5, 0.999), (2.5, 900.0, 0.001), (40.0, 60.0, 0.45),
                    (0.5, 800.0, 0.01)]:
        lo, up = beta_tails_by_series(a, b, x)
        ref_lo = mp.betainc(m(a), m(b), 0, m(x), regularized=True)
        ref_up = mp.betainc(m(b), m(a), 0, 1 - m(x), regularized=True)
        for got, ref in [(lo, ref_lo), (up, ref_up)]:
            assert abs(got - ref) <= mp.mpf(10) ** -40 * ref, (a, b, x, got, ref)


def student_t_tails_std(t, nu):
    """P(T <= t), P(T > t) for a standard t: the far tail is I_z(nu/2, 1/2) / 2."""
    t, nu = m(t), m(nu)
    # P(|T| <= |t|) = I_w(1/2, nu/2) and P(|T| > |t|) = I_z(nu/2, 1/2), with
    # w and z each formed directly, and the far tail taken from whichever of
    # the two is the smaller (so its variation in t is not rounded away).
    w, z = t * t / (nu + t * t), nu / (nu + t * t)
    inner, outer = beta_tails(mp.mpf(1) / 2, nu / 2, w, z)
    far = outer / 2 if outer < inner else (1 - inner) / 2
    near = (1 + inner) / 2 if inner < outer else 1 - outer / 2
    return (far, near) if t <= 0 else (near, far)


def log_tail(tails, which):
    lc, ls = log_from_tails(*tails)
    return lc if which == "lcdf" else ls


def gamma_ltail(x, a, b, which):
    return log_tail(gamma_tails(a, m(b) * m(x)), which)


def inverse_gamma_ltail(x, a, b, which):
    lower, upper = gamma_tails(a, m(b) / m(x))
    return log_tail((upper, lower), which)


def beta_ltail(x, a, b, which):
    return log_tail(beta_tails(a, b, x), which)


def student_t_ltail(x, nu, mu, s, which):
    return log_tail(student_t_tails_std((m(x) - mu) / s, nu), which)


def half_student_t_ltail(x, nu, s, which):
    t, nu = m(x) / s, m(nu)
    # P(|T| <= t) = I_w(1/2, nu/2) and P(|T| > t) = I_z(nu/2, 1/2), with w
    # and z each formed directly.
    w, z = t * t / (nu + t * t), nu / (nu + t * t)
    lower, upper = beta_tails(mp.mpf(1) / 2, nu / 2, w, z)
    return log_tail((lower, upper), which)


def poisson_ltail(k, lam, which):
    lower, upper = gamma_tails(k + 1, lam)
    return log_tail((upper, lower), which)


def poisson_log_ltail(k, eta, which):
    return poisson_ltail(k, mp.exp(m(eta)), which)


def binomial_ltail(k, n, p, which):
    p = m(p)
    return log_tail(beta_tails(n - k, k + 1, 1 - p, p), which)


def binomial_logit_ltail(k, n, eta, which):
    eta = m(eta)
    p, q = 1 / (1 + mp.exp(-eta)), 1 / (1 + mp.exp(eta))
    return log_tail(beta_tails(n - k, k + 1, q, p), which)


def negative_binomial_ltail(k, mu, phi, which):
    mu, phi = m(mu), m(phi)
    x, y = phi / (mu + phi), mu / (mu + phi)
    return log_tail(beta_tails(phi, k + 1, x, y), which)


def direct_check(name, rows, mass, n_counts):
    """Compares a cdf table with direct sums of the mass function."""
    for row in rows:
        counts, params, value = row[:n_counts], row[n_counts:-1], row[-1]
        k = counts[0]
        if k > 2000:
            continue
        lower = mp.fsum(mp.exp(mass(j, *counts[1:], *params)) for j in range(int(k) + 1))
        ref = mp.log(lower) if name.endswith("LCDF") else mp.log1p(-lower)
        if mp.isinf(ref) or (name.endswith("LCCDF") and lower > 1 - mp.mpf(10) ** -40):
            continue
        assert abs(ref - value) <= mp.mpf(10) ** -30 * max(abs(value), 1), (name, row, ref)


GAMMA_CDF_POINTS = [
    # (x, alpha, beta)
    (1.0, 1.0, 1.0), (0.5, 2.0, 3.0), (3.0, 0.5, 1.0), (1e-10, 0.3, 2.0), (1e-10, 4.0, 2.0),
    (50.0, 2.0, 1.0), (1e6, 1e6, 1.0), (1.0005e6, 1e6, 1.0), (0.99e6, 1e6, 1.0), (1.02e6, 1e6, 1.0),
    (1e4, 1e4, 1.0), (0.03, 1e3, 3e4), (700.0, 1.5, 0.5), (30.0, 3.0, 1.0), (0.2, 0.2, 1.0),
    (0.5, 0.1, 1.0), (0.9, 0.01, 1.0), (0.5, 1e-3, 1.0), (2.0, 1e-3, 1.0), (1e-300, 0.5, 1.0),
    (4.0, 5.0, 1.0), (6.0, 5.0, 1.0), (1e-200, 1.0, 1e-200), (1e-200, 2.5, 3.0),
    (1e-310, 1e-3, 1.0), (2.0 ** -511, 8.0, 2.0 ** -511),
]

INVERSE_GAMMA_CDF_POINTS = [
    # (x, alpha, beta)
    (1.0, 1.0, 1.0), (0.5, 2.0, 3.0), (3.0, 0.5, 1.0), (1e-3, 3.0, 1.0), (1e5, 2.5, 4.0),
    (1e-6, 1e6, 1.0), (1.0, 1e6, 1e6), (1.001, 1e6, 1e6), (2.0, 0.1, 1.0), (0.3, 4.0, 2.0),
    (1e-200, 1.0, 1e-200), (1e200, 2.5, 1e-120),
]

BETA_CDF_POINTS = [
    # (x, alpha, beta)
    (0.3, 2.0, 3.0), (0.5, 1.0, 1.0), (0.9, 0.5, 0.5), (1e-10, 0.3, 4.0), (1e-10, 4.0, 2.0),
    (0.999999, 2.0, 0.2), (0.5, 1e6, 1e6), (0.5001, 1e6, 1e6), (0.25, 1e4, 3e4), (0.26, 1e4, 3e4),
    (1e-5, 1e-3, 1.0), (0.4, 30.0, 0.5), (0.6, 2.5, 2.5), (0.01, 1e3, 5.0), (0.5, 0.05, 0.05),
    (0.3, 0.1, 1.0), (0.7, 0.5, 30.0), (0.999, 50.0, 2.0), (1e-3, 2.0, 1e3), (0.2, 3.0, 3.0),
    (0.9999999999, 1e6, 1e-3), (1e-310, 1.0, 1.0), (0.3, 1e15, 2.5), (5e-324, 0.1, 0.1),
]

STUDENT_T_CDF_POINTS = [
    # (x, nu, mu, sigma)
    (0.3, 3.0, 0.0, 1.0), (-2.0, 1.0, 0.5, 2.0), (4.0, 0.5, 0.0, 1.0), (1e3, 2.5, 0.0, 1.0),
    (-1e8, 4.0, 1.0, 3.0), (0.7, 1e3, 0.0, 1.0), (-5.0, 30.0, 0.0, 1.0), (0.0, 7.0, 0.0, 1.0),
    (1.5, 0.1, 0.0, 1.0), (2.0, 1e6, 0.0, 1.0), (-30.0, 1e4, 0.0, 1.0), (1e200, 5.0, 0.0, 1.0),
    (-1e-10, 3.0, 0.0, 1.0), (12.0, 2.0, 2.0, 0.5), (1.0, 1e20, 0.0, 1.0), (0.1, 1e20, 0.0, 1.0),
    (-40.0, 1e16, 0.0, 1.0), (8.0, 1e20, 0.0, 1.0), (1e10, 1e20, 0.0, 1.0),
    (1.0, 1.0, 0.0, 1e-120), (1e200, 1.0, 1.0, 1.0),
]

HALF_STUDENT_T_CDF_POINTS = [
    # (x, nu, sigma)
    (0.3, 3.0, 1.0), (5.0, 1.0, 2.0), (1e6, 2.0, 1.0), (0.5, 1e5, 1.0), (2.0, 0.2, 1.0),
    (1e-8, 3.0, 1.0), (40.0, 4.0, 0.5), (1e-200, 1.0, 1.0), (1e-20, 1e-6, 1.0),
    (7e-9, 1.0, 1.0), (1.0, 1.0, 1e-120),
    (1e-150, 1e20, 1.0), (0.01, 1.0, 1e308), (1e-200, 1.0, 1e200),
]

POISSON_CDF_POINTS = [
    # (k, lambda)
    (0, 1.0), (3, 2.5), (15, 15.0), (16, 15.0), (1000000, 1000000.0), (1001000, 1000000.0),
    (999000, 1000000.0), (5, 1e-10), (100, 3.0), (2, 1e-200), (40, 1e3), (0, 800.0), (20, 0.5),
    (0, 1e-310),
]

POISSON_LOG_CDF_POINTS = [
    # (k, eta)
    (0, 0.0), (3, 0.9), (15, 2.70805020110221), (1000000, 13.815510557964274), (5, -30.0),
    (100, 1.0), (40, 7.0), (2, -650.0), (1000000, -700.0), (3, -45.0), (3, -35.0),
]

BINOMIAL_CDF_POINTS = [
    # (k, n, p)
    (3, 10, 0.3), (0, 10, 0.3), (9, 10, 0.3), (500000, 1000000, 0.5), (499000, 1000000, 0.5),
    (1, 1000, 1e-6), (998, 1000, 0.999999), (7, 40, 0.01), (0, 1000000, 1e-7), (30, 40, 0.01),
    (2, 50, 0.9),
]

BINOMIAL_LOGIT_CDF_POINTS = [
    # (k, n, eta)
    (3, 10, -0.8), (0, 10, 2.0), (500000, 1000000, 0.0), (1, 1000, -14.0), (998, 1000, 14.0),
    (2, 5, 40.0), (2, 5, -40.0), (0, 1, 1000.0), (0, 1, -1000.0), (3, 7, 800.0), (3, 7, -800.0),
    (0, 10, 708.0), (0, 10, -708.0), (3, 7, 42.0), (3, 7, -42.0),
]

NEGATIVE_BINOMIAL_CDF_POINTS = [
    # (k, mu, phi)
    (0, 2.0, 1.0), (3, 2.0, 0.5), (10, 3.5, 7.0), (1000, 1000.0, 1e6), (1000, 1e3, 1e-3),
    (0, 1e-8, 2.0), (50, 3.0, 1e8), (100000, 99000.0, 50.0), (5, 1e6, 0.1), (2, 1e-3, 1e-3),
    (40, 5.0, 2.0), (0, 0.01, 1e16), (0, 0.1, 1e8), (3, 3.0, 1e12), (7, 3.0, 1e12),
    (0, 20.0, 1e20),
]

# Each entry: table prefix, points, tail function, number of leading count
# arguments, and whether the gradient table is wanted.
INCOMPLETE = [
    ("GAMMA", GAMMA_CDF_POINTS, gamma_ltail, 0),
    ("INVERSE_GAMMA", INVERSE_GAMMA_CDF_POINTS, inverse_gamma_ltail, 0),
    ("BETA", BETA_CDF_POINTS, beta_ltail, 0),
    ("STUDENT_T", STUDENT_T_CDF_POINTS, student_t_ltail, 0),
    ("HALF_STUDENT_T", HALF_STUDENT_T_CDF_POINTS, half_student_t_ltail, 0),
    ("POISSON", POISSON_CDF_POINTS, poisson_ltail, 1),
    ("POISSON_LOG", POISSON_LOG_CDF_POINTS, poisson_log_ltail, 1),
    ("BINOMIAL", BINOMIAL_CDF_POINTS, binomial_ltail, 2),
    ("BINOMIAL_LOGIT", BINOMIAL_LOGIT_CDF_POINTS, binomial_logit_ltail, 2),
    ("NEGATIVE_BINOMIAL", NEGATIVE_BINOMIAL_CDF_POINTS, negative_binomial_ltail, 1),
]


def partials(f, point, n_counts, which):
    """mp.diff of f with respect to each real argument, at 60 digits.

    A positive argument is differentiated on the log scale, df/dx =
    (df/d ln x) / x, so the numerical steps stay inside the support however
    small the argument (at x = 1e-300 a plain step would cross zero)."""
    counts, reals = point[:n_counts], [m(v) for v in point[n_counts:]]
    out = []
    for i in range(len(reals)):
        def g(v, i=i):
            args = list(reals)
            args[i] = v
            return f(*counts, *args, which)
        large = max([abs(v) for v in reals] + [mp.mpf(1)])
        if reals[i] > 0:
            # With the precision raised by the digits between the largest
            # argument and this one, so a step in mu = 1 still moves
            # x - mu at x = 1e200.
            extra = 40 + max(0, int(mp.log10(large / reals[i])))
            with mp.workdps(mp.mp.dps + extra):
                out.append(mp.diff(lambda u: g(mp.exp(u)), mp.log(reals[i])) / reals[i])
        else:
            # mp.diff's own step at 0 is too small to move x - mu when x is
            # 1e200. This step is a fraction of the smallest nonzero
            # argument (a scale of 1e-30 sets how fast the function varies)
            # that shrinks with the precision, 10^-(dps / 2): the central
            # differences at 60 and 100 digits differ in their O(h^2)
            # errors, so the agreement check below catches a step too wide
            # for the function (at t = 1e10, where it varies on a scale of
            # 1e-10, 10^-(dps / 3) failed it). The working precision is
            # raised by the digits between the largest argument and the
            # step.
            small = min([abs(v) for v in reals if v != 0] + [mp.mpf(1)])
            h = small * mp.mpf(10) ** -(mp.mp.dps // 2)
            with mp.workdps(mp.mp.dps + 40 + int(mp.log10(large / h))):
                out.append(mp.diff(g, reals[i], h=h))
    return out


def stable_partials(f, point, n_counts, which):
    with mp.workdps(100):
        hi = partials(f, point, n_counts, which)
    lo = partials(f, point, n_counts, which)
    # Each partial to 30 significant digits (relative, so a tiny partial
    # is held to its own size), or, where the partial is zero to 100
    # digits, below 1e-50.
    for a, b in zip(lo, hi):
        bound = mp.mpf(10) ** -30 * abs(b) if b != 0 else mp.mpf(10) ** -50
        assert abs(a - b) <= bound, (f.__name__, point, which, lo, hi)
    return lo


def incomplete_tables(add):
    for prefix, points, f, n_counts in INCOMPLETE:
        for which in ("lcdf", "lccdf"):
            name = f"{prefix}_{which.upper()}"
            print(f"computing {name}", file=sys.stderr, flush=True)
            rows, grads = [], []
            for p in points:
                v = stable(f, *p, which)
                if mp.isinf(v):
                    # A tail that is exactly 0 (outside the support); listed
                    # so that a wrong infinity cannot drop a point unseen.
                    print(f"skipped {name} {p}: {v}", file=sys.stderr, flush=True)
                    continue
                rows.append(p + (v,))
                grads.append(p + tuple(stable_partials(f, p, n_counts, which)))
            add(name, rows)
            add(name + "_GRAD", grads)
            if prefix == "POISSON":
                direct_check(name, rows, poisson_lpmf, 1)
            if prefix == "BINOMIAL":
                direct_check(name, rows, binomial_lpmf, 2)

# ---------------------------------------------------------------------------
# scipy, for the cross-check only.
# ---------------------------------------------------------------------------


DISCRETE = {"BERNOULLI", "BERNOULLI_LOGIT", "BINOMIAL", "BINOMIAL_LOGIT", "POISSON", "POISSON_LOG",
            "NEGATIVE_BINOMIAL", "BETA_BINOMIAL", "GEOMETRIC"}


def scipy_value(name, row):
    if name.endswith("_GRAD"):
        return None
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
        if kind == "LCDF":
            return None
        if kind == "LCCDF":
            return math.log(2) + st.t(a[1], 0, a[2]).logsf(x)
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
    check_beta_series()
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
    # scipy takes the log of a cdf that has underflowed or rounded to 1 at
    # many tail points (giving -inf or 0); those say nothing about the
    # formulas here. Where scipy returns a finite, nonzero value, it should
    # agree to many digits.
    print("agreement with scipy where scipy is finite and nonzero:", file=sys.stderr)
    counts = {}
    for err, name, args, sv, ref in worst:
        if math.isfinite(sv) and sv != 0.0:
            agree, total = counts.get(name, (0, 0))
            counts[name] = (agree + (err <= 1e-8), total + 1)
            if err > 1e-8:
                print(f"  disagrees: {err:.3e} {name} {tuple(float(a) for a in args)} scipy {sv!r} "
                      f"mpmath {ref!r}", file=sys.stderr)
    for name, (agree, total) in counts.items():
        print(f"  {name}: {agree}/{total} within 1e-8", file=sys.stderr)


if __name__ == "__main__":
    main()
