"""Worst split R-hat and ESS of the state variances of the Gibbs forecasting fits.

Same protocol as benchmarks/llt_variance_mixing.py (commit e9039d8): five regimes,
series of 200 and 1000 points, three data seeds (sampler seed 100 + s), 4 chains,
300 warmup, 500 draws, the same inverse-gamma priors. Each model is fitted to data
simulated from its own process. For every model, setting (regime, length) and
variance it prints the worst R-hat and the smallest bulk ESS over the seeds, then each
variance's range of those worst values over the ten settings, and the wall time of the
model's 30 fits. A model with one state variance simulates the same series in its
"balanced" and "near-zero second variance" regimes. The seasonal model with MA(1)
noise is simulated with coefficient 0.4 and also reports its observation variance and
coefficient. The hurdle's amounts are the exponential of a local level, with 30% zeros.

Run: python -m benchmarks.state_variance_mixing [model name]...  (with the build to
measure on PYTHONPATH). With no names every model runs. Wall times mean something only
on an idle machine, and models can be run in separate processes otherwise.
"""
import sys
import time

import numpy as np
import rustmc as rmc

CHAINS, WARMUP, DRAWS = 4, 300, 500
LENGTHS = (200, 1000)
SEEDS = (0, 1, 2)
PERIOD = 4
# (first state variance, second state variance, observation variance)
REGIMES = {
    "balanced": (0.05, 0.005, 0.3),
    "near-zero second variance": (0.05, 1e-6, 0.3),
    "near-zero first variance": (1e-6, 0.002, 0.3),
    "low signal-to-noise": (0.005, 0.0005, 1.0),
    "near-zero observation variance": (0.05, 0.005, 1e-4),
}
PRIORS = {"level": (2.0, 0.01), "slope": (2.0, 0.001), "observation": (2.0, 0.1)}


def ig(name):
    return rmc.InverseGammaPrior(*PRIORS[name])


def vp(name):
    return rmc.VarianceParameter.inverse_gamma(*PRIORS[name])


def simulate_trend(v, n, rng, damping=1.0):
    sd = np.sqrt(v)
    level, slope, y = 0.0, 0.02, np.empty(n)
    for t in range(n):
        level += damping * slope + rng.normal(0.0, sd[0])
        slope = damping * slope + rng.normal(0.0, sd[1])
        y[t] = level + rng.normal(0.0, sd[2])
    return y


def simulate_level(v, n, rng):
    sd = np.sqrt(v)
    level, y = 0.0, np.empty(n)
    for t in range(n):
        level += rng.normal(0.0, sd[0])
        y[t] = level + rng.normal(0.0, sd[2])
    return y


def simulate_seasonal(v, n, rng):
    """Local level plus a dummy seasonal of period 4; a cycle's effects sum to its innovation."""
    sd = np.sqrt(v)
    level, effects, y = 0.0, [0.5, -0.2, -0.4], np.empty(n)
    for t in range(n):
        level += rng.normal(0.0, sd[0])
        new = -sum(effects) + rng.normal(0.0, sd[1])
        effects = [new] + effects[:-1]
        y[t] = level + new + rng.normal(0.0, sd[2])
    return y


MA_COEFFICIENT = 0.4


def simulate_seasonal_ma1(v, n, rng):
    """simulate_seasonal with MA(1) errors eps[t] + 0.4 eps[t - 1], Var(eps) = v[2]."""
    sd = np.sqrt(v)
    level, effects, y = 0.0, [0.5, -0.2, -0.4], np.empty(n)
    previous = rng.normal(0.0, sd[2])
    for t in range(n):
        level += rng.normal(0.0, sd[0])
        new = -sum(effects) + rng.normal(0.0, sd[1])
        effects = [new] + effects[:-1]
        innovation = rng.normal(0.0, sd[2])
        y[t] = level + new + innovation + MA_COEFFICIENT * previous
        previous = innovation
    return y


def simulate_harmonics(v, n, rng):
    """Local level plus two harmonics of period 12, all four rotating states drifting."""
    sd = np.sqrt(v)
    level, y = 0.0, np.empty(n)
    states = np.array([[0.5, -0.2], [0.3, 0.1]])
    angles = 2.0 * np.pi * np.array([1.0, 2.0]) / 12.0
    cos, sin = np.cos(angles), np.sin(angles)
    for t in range(n):
        level += rng.normal(0.0, sd[0])
        a, b = states[:, 0].copy(), states[:, 1].copy()
        states = np.column_stack([cos * a + sin * b, cos * b - sin * a])
        states += rng.normal(0.0, sd[1], size=(2, 2))
        y[t] = level + states[:, 0].sum() + rng.normal(0.0, sd[2])
    return y


def regressor(n):
    return np.sin(np.arange(n) * 0.37)[:, None]


def simulate_dynamic_regression(v, n, rng):
    """Local level plus one regressor whose coefficient follows a random walk."""
    sd = np.sqrt(v)
    level = np.cumsum(rng.normal(0.0, sd[0], n))
    coefficient = 0.5 + np.cumsum(rng.normal(0.0, sd[1], n))
    return level + coefficient * regressor(n)[:, 0] + rng.normal(0.0, sd[2], n)


STUDENT_DF = 5.0


def simulate_student_trend(v, n, rng):
    """simulate_trend with Student-t observation errors of scale sqrt(v[2])."""
    states = simulate_trend((v[0], v[1], 0.0), n, rng)
    return states + np.sqrt(v[2]) * rng.standard_t(STUDENT_DF, n)


def simulate_hurdle(v, n, rng):
    amounts = np.exp(simulate_level(v, n, rng))
    return np.where(rng.random(n) < 0.3, 0.0, amounts)


def exog(n):
    return dict(exog=np.linspace(-1.0, 1.0, n)[:, None],
                coefficient_prior=rmc.GaussianCoefficientPrior([0.0], [[1.0]]))


def structural_trend(y, damping, **options):
    return rmc.StructuralModel(
        [rmc.StructuralComponent.trend(
            "trend", vp("level"), vp("slope"), initial_mean=[float(y[0]), 0.0],
            initial_covariance=[[10.0, 0.0], [0.0, 1.0]], damping=damping)],
        observation_variance=vp("observation"), **options)


def structural_level(y, *components, **options):
    """A level with inferred variance plus `components`."""
    return rmc.StructuralModel(
        [rmc.StructuralComponent.level("level", vp("level"), float(y[0]), 10.0), *components],
        observation_variance=vp("observation"), **options)


def hurdle(y):
    return rmc.BayesianHurdleLogNormal(
        process_variance_prior=ig("level"), observation_variance_prior=ig("observation"),
        initial_log_level=0.0, initial_variance=10.0)


def llt(y):
    return rmc.BayesianLocalLinearTrend(
        level_variance_prior=ig("level"), slope_variance_prior=ig("slope"),
        observation_variance_prior=ig("observation"), initial_level=float(y[0]),
        initial_slope=0.0, initial_level_variance=10.0, initial_slope_variance=1.0)


def seasonal(y, **noise):
    return rmc.BayesianSeasonalLocalLevel(
        period=PERIOD, level_variance_prior=ig("level"), seasonal_variance_prior=ig("slope"),
        observation_variance_prior=ig("observation"), initial_level=float(y[0]),
        initial_level_variance=10.0, **noise)


def local_level(y):
    return rmc.BayesianLocalLevel(
        process_variance_prior=ig("level"), observation_variance_prior=ig("observation"),
        initial_mean=float(y[0]), initial_variance=10.0)


S = dict(chains=CHAINS, warmup=WARMUP, draws=DRAWS)
# name: (simulate(v, n, rng), fit(y, seed), state-variance names)
MODELS = {
    "BayesianLocalLinearTrend": (simulate_trend, lambda y, s: llt(y).fit(y, seed=s, **S),
                                 ("level_variance", "slope_variance")),
    "BayesianLocalLinearTrend with exog": (
        simulate_trend, lambda y, s: llt(y).fit(y, seed=s, **S, **exog(y.size)),
        ("level_variance", "slope_variance")),
    "StructuralModel trend": (
        simulate_trend, lambda y, s: structural_trend(y, 1.0).fit(y, seed=s, **S),
        ("trend.innovation[0]", "trend.innovation[1]")),
    "StructuralModel trend, damping 0.9": (
        lambda v, n, rng: simulate_trend(v, n, rng, 0.9),
        lambda y, s: structural_trend(y, 0.9).fit(y, seed=s, **S),
        ("trend.innovation[0]", "trend.innovation[1]")),
    "BayesianSeasonalLocalLevel": (
        simulate_seasonal, lambda y, s: seasonal(y).fit(y, seed=s, **S),
        ("level_variance", "seasonal_variance")),
    "BayesianSeasonalLocalLevel with exog": (
        simulate_seasonal, lambda y, s: seasonal(y).fit(y, seed=s, **S, **exog(y.size)),
        ("level_variance", "seasonal_variance")),
    "BayesianSeasonalLocalLevel, ma1 noise": (
        simulate_seasonal_ma1,
        lambda y, s: seasonal(y, observation_noise="ma1").fit(y, seed=s, **S),
        ("level_variance", "seasonal_variance", "observation_variance", "ma_coefficient")),
    "BayesianLocalLevel": (simulate_level, lambda y, s: local_level(y).fit(y, seed=s, **S),
                           ("process_variance",)),
    "BayesianLocalLevel with exog": (
        simulate_level, lambda y, s: local_level(y).fit(y, seed=s, **S, **exog(y.size)),
        ("process_variance",)),
    "BayesianHurdleLogNormal": (
        simulate_hurdle, lambda y, s: hurdle(y).fit(y, seed=s, **S), ("process_variance",)),
    "StructuralModel level": (
        simulate_level, lambda y, s: structural_level(y).fit(y, seed=s, **S),
        ("level.innovation[0]",)),
    "StructuralModel trend, Student-t": (
        simulate_student_trend,
        lambda y, s: structural_trend(y, 1.0, student_df=STUDENT_DF).fit(y, seed=s, **S),
        ("trend.innovation[0]", "trend.innovation[1]")),
    "StructuralModel level and harmonics": (
        simulate_harmonics,
        lambda y, s: structural_level(y, rmc.StructuralComponent.seasonal(
            "season", 12.0, 2, vp("slope"), 1.0)).fit(y, seed=s, **S),
        ("level.innovation[0]", *(f"season.innovation[{i}]" for i in range(4)))),
    "StructuralModel dynamic regression": (
        simulate_dynamic_regression,
        lambda y, s: structural_level(y, rmc.StructuralComponent.regression(
            "x", [0.0], [[1.0]], innovations=[vp("slope")])).fit(
                y, seed=s, exog=regressor(y.size), **S),
        ("level.innovation[0]", "x.innovation[0]")),
}


def main():
    print(f"rustmc {rmc.__version__} ({rmc.__file__})")
    print(f"chains={CHAINS} warmup={WARMUP} draws={DRAWS} lengths={LENGTHS} seeds={SEEDS} "
          f"(sampler seed 100 + s) priors={PRIORS}")
    summary, seconds = {}, {}
    chosen = sys.argv[1:] or list(MODELS)
    unknown = sorted(set(chosen) - set(MODELS))
    if unknown:
        raise SystemExit(f"unknown models {unknown}; choose from {list(MODELS)}")
    for model, (simulate, fit, names) in MODELS.items():
        if model not in chosen:
            continue
        for regime, truths in REGIMES.items():
            for n in LENGTHS:
                worst = {name: (0.0, np.inf) for name in names}
                for seed in SEEDS:
                    y = simulate(np.array(truths), n, np.random.default_rng(seed))
                    start = time.perf_counter()
                    result = fit(y, 100 + seed)
                    seconds[model] = seconds.get(model, 0.0) + time.perf_counter() - start
                    rows = {row["name"]: row for row in result.diagnostics()}
                    for name in names:
                        r_hat, ess = worst[name]
                        worst[name] = (max(r_hat, rows[name]["r_hat"]),
                                       min(ess, rows[name]["ess_bulk"]))
                for name in names:
                    summary.setdefault((model, name), []).append(worst[name])
                    r_hat, ess = worst[name]
                    print(f"{model:38s} {regime:31s} {n:5d} {name:20s} {r_hat:6.3f} {ess:7.0f}",
                          flush=True)
    print("\nover the ten settings: range of the worst R-hat over seeds, smallest bulk ESS")
    for (model, name), values in summary.items():
        r_hats, sizes = zip(*values)
        print(f"{model:38s} {name:20s} {min(r_hats):6.3f} to {max(r_hats):6.3f} {min(sizes):7.0f}")
    for model, total in seconds.items():
        print(f"{model:38s} {total:.1f} s for {len(REGIMES) * len(LENGTHS) * len(SEEDS)} fits")

if __name__ == "__main__":
    sys.exit(main())
