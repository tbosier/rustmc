"""Mixing and cost of the dynamic GLM sampler at its default chain settings.

Each case simulates three groups (200 in one case, whose counts are mostly zero) from
the model it then fits (group effects with standard deviation 0.5, random walks with
the default process_sd 0.1, one missing value per group) and fits it with the default 4
chains of 1000 warmup and 1000 kept draws. It prints the worst R-hat and the smallest
bulk and tail ESS over `fit.diagnostics()` (coefficients and terminal states), the wall
and CPU seconds of the fit, and the smallest bulk ESS per CPU second. CPU time is the
one to compare on a busy machine.

The model is told the simulated level: `initial_mean` is its log, except in the
"default mean" rows, which leave it at the default 0. "two x" adds two standard normal
predictors with coefficients 0.3 and -0.2, "sixty x" adds 58 more with coefficients 0,
which is more predictors than the 57 observations, and "shared" sets shared_process_sd
to 0.1. The slopes are the same in every group, and hurdle amounts are positive with
probability 0.6 throughout.

Run: python -m benchmarks.dynamic_glm_mixing [case substring]...  (with the build to
measure on PYTHONPATH). A full run takes about ten seconds on 4 threads, and took about
two and a half minutes with the sampler rustmc 0.16.0 has.
"""
import sys
import time

import numpy as np
import rustmc as rmc

FAMILIES = {
    "poisson": rmc.BayesianDynamicPoisson,
    "negative_binomial": rmc.BayesianDynamicNegativeBinomial,
    "gaussian": rmc.BayesianHierarchicalDynamicRegression,
    "hurdle": rmc.BayesianDynamicHurdleLogNormal,
}
DISPERSION = 5.0


def cases():
    """(name, family, groups, level, length, features, model options)"""
    for family in ("poisson", "negative_binomial"):
        for level in (1, 10, 100, 1000, 10000):
            for length in (50, 300):
                for features in (0, 2):
                    if length == 300 and features and level in (10, 1000):
                        continue  # keeps the run under two minutes
                    name = f"{family} {level} T={length}" + (" two x" if features else "")
                    yield name, family, 3, level, length, features, {}
        yield f"{family} 1 T=10", family, 3, 1, 10, 0, {}
        for level in (1, 1000):
            yield (f"{family} {level} T=50 shared", family, 3, level, 50, 0,
                   {"shared_process_sd": 0.1})
        yield f"{family} 100 T=50 default mean", family, 3, 100, 50, 0, {"initial_mean": 0.0}
    for family in ("gaussian", "hurdle"):
        for length in (50, 300):
            for features in (0, 2):
                name = f"{family} T={length}" + (" two x" if features else "")
                yield name, family, 3, 1, length, features, {}
    yield "poisson 1 T=20 sixty x", "poisson", 3, 1, 20, 60, {}
    yield "poisson 0.1 T=28 200 groups", "poisson", 200, 0.1, 28, 0, {}
    for family in ("poisson", "negative_binomial"):  # last, to keep the seeds of the others
        for level, length in ((100, 10), (100, 300), (1000, 10), (1000, 50), (1000, 300)):
            yield (f"{family} {level} T={length} default mean", family, 3, level, length, 0,
                   {"initial_mean": 0.0})


def simulate(family, groups, level, length, features, shared, seed):
    rng = np.random.default_rng(seed)
    beta = np.log(level) + 0.5 * rng.standard_normal(groups)
    walk = np.cumsum(0.1 * rng.standard_normal((groups, length)), axis=1)
    walk += np.cumsum(shared * rng.standard_normal(length))
    x = rng.standard_normal((groups, length, features))
    slopes = np.zeros(features)
    slopes[:2] = np.array([0.3, -0.2])[:features]
    eta = beta[:, None] + walk + x @ slopes
    if family == "poisson":
        y = rng.poisson(np.exp(eta)).astype(float)
    elif family == "negative_binomial":
        y = rng.poisson(np.exp(eta) * rng.gamma(DISPERSION, 1 / DISPERSION, eta.shape)).astype(float)
    elif family == "gaussian":
        y = eta + rng.standard_normal(eta.shape)
    else:
        y = np.exp(eta + rng.standard_normal(eta.shape)) * (rng.random(eta.shape) < 0.6)
    y[np.arange(groups), rng.integers(length, size=groups)] = np.nan
    return y, (x if features else None)


def main():
    print(f"rustmc {rmc.__version__} ({rmc.__file__})")
    print(f"{'case':42s} {'R-hat':>7s} {'bulk':>6s} {'tail':>6s} {'wall s':>7s} {'CPU s':>7s} {'ESS/CPU s':>10s}")
    for number, (name, family, groups, level, length, features, options) in enumerate(cases()):
        if sys.argv[1:] and not any(text in name for text in sys.argv[1:]):
            continue
        shared = options.get("shared_process_sd", 0.0)
        y, x = simulate(family, groups, level, length, features, shared, number)
        model = FAMILIES[family](**{"initial_mean": float(np.log(level)), **options})
        wall, cpu = time.perf_counter(), time.process_time()
        fit = model.fit(y, exog=x, seed=100 + number)
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
        rows = fit.diagnostics()
        bulk = min(row["ess_bulk"] for row in rows)
        print(f"{name:42s} {max(row['r_hat'] for row in rows):7.3f} {bulk:6.0f} "
              f"{min(row['ess_tail'] for row in rows):6.0f} {wall:7.2f} {cpu:7.2f} {bulk / cpu:10.1f}",
              flush=True)


if __name__ == "__main__":
    sys.exit(main())
