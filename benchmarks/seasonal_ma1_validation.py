"""Validate BayesianSeasonalLocalLevel(observation_noise="ma1") on simulated series.

Every series is a period-4 seasonal local level whose observation error is the MA(1)
process eps[t] + theta * eps[t - 1], simulated from that definition. Each series has
its own random stream, keyed by its check, theta, length and seed, so no two series
share shocks and a shorter series is not a prefix of a longer one. Four checks:

recovery   For theta in (-0.6, 0, 0.4, 0.8), lengths 200 and 1000 and data seeds 0-2,
           fit with the schedule and priors of benchmarks/state_variance_mixing.py
           (4 chains, 300 warmup, 500 draws). Prints whether each 90% central
           interval covers the truth, and R-hat and bulk ESS for theta and the three
           variances. The same series is also fitted with observation_noise="iid", and
           its variances' R-hat and bulk ESS are printed beside the MA(1) fit's.

calibration  For theta in (0.8, -0.6, 0.4), REPLICATES series of 120 points each, fit
           both noise options on the first 116 and check whether each of the last
           four values falls in the pointwise 90% posterior-predictive interval.
           Coverage at each horizon with its Monte Carlo standard error
           sqrt(p (1 - p) / REPLICATES).

prior      The same coverage check for the MA(1) option alone, with every parameter,
           theta and the initial state drawn from the fitted model's own prior, where
           exact coverage is the nominal level.

backtest   One 300-point series with theta 0.8, rolling origins from 200 every 4
           steps, horizon 4: rmc.backtest of both options and compare_backtests.

Run: python -m benchmarks.seasonal_ma1_validation [recovery|calibration|prior|backtest]...
(with the build to measure on PYTHONPATH). With no argument all four run.
"""
import sys

import numpy as np
import rustmc as rmc

PERIOD = 4
VARIANCES = (0.05, 0.005, 0.3)
PRIORS = {"level": (2.0, 0.01), "seasonal": (2.0, 0.001), "observation": (2.0, 0.1)}
SCHEDULE = dict(chains=4, warmup=300, draws=500)
NAMES = ("level_variance", "seasonal_variance", "observation_variance")


def simulate(n, theta, rng, variances=VARIANCES):
    """Level plus a sum-to-zero dummy seasonal of period 4 plus MA(1) noise."""
    sd = np.sqrt(variances)
    level, effects, y = 0.0, [0.5, -0.2, -0.4], np.empty(n)
    previous = rng.normal(0.0, sd[2])
    for t in range(n):
        level += rng.normal(0.0, sd[0])
        new = -sum(effects) + rng.normal(0.0, sd[1])
        effects = [new] + effects[:-1]
        innovation = rng.normal(0.0, sd[2])
        y[t] = level + new + innovation + theta * previous
        previous = innovation
    return y


def model(y, noise):
    ig = rmc.InverseGammaPrior
    return rmc.BayesianSeasonalLocalLevel(
        period=PERIOD, level_variance_prior=ig(*PRIORS["level"]),
        seasonal_variance_prior=ig(*PRIORS["seasonal"]),
        observation_variance_prior=ig(*PRIORS["observation"]),
        initial_level=float(y[0]), initial_level_variance=10.0, observation_noise=noise)


def stream(theta):
    """A non-negative integer for theta, to key a random stream."""
    return round(10 * theta) + 10


def recovery():
    print(f"recovery: {SCHEDULE}, variances {VARIANCES}, priors {PRIORS}")
    print("theta     n seed | theta mean [90% interval] covers | R-hat / bulk ESS: "
          "theta, level, seasonal, observation | iid fit: level, seasonal, observation")
    covered = {name: 0 for name in ("theta",) + NAMES}
    total = 0
    worst = {"ma1": {}, "iid": {}}
    for theta in (-0.6, 0.0, 0.4, 0.8):
        for n in (200, 1000):
            for seed in (0, 1, 2):
                y = simulate(n, theta, np.random.default_rng([1, seed, n, stream(theta)]))
                ma1 = model(y, "ma1").fit(y, seed=100 + seed, **SCHEDULE)
                iid = model(y, "iid").fit(y, seed=100 + seed, **SCHEDULE)
                samples = ma1.get_samples_2d()
                truth = dict(zip(NAMES, VARIANCES), theta=theta)
                draws = dict(theta=samples["ma_coefficient"],
                             **{name: samples[name] for name in NAMES})
                total += 1
                for name, values in draws.items():
                    low, high = np.quantile(values, [0.05, 0.95])
                    covered[name] += bool(low <= truth[name] <= high)
                rows = {row["name"]: row for row in ma1.diagnostics()}
                iid_rows = {row["name"]: row for row in iid.diagnostics()}
                low, high = np.quantile(draws["theta"], [0.05, 0.95])
                cells = []
                for name in ("ma_coefficient",) + NAMES:
                    r = rows[name]
                    cells.append(f"{r['r_hat']:.3f}/{r['ess_bulk']:5.0f}")
                    worst["ma1"].setdefault(name, []).append((r["r_hat"], r["ess_bulk"]))
                iid_cells = []
                for name in NAMES:
                    r = iid_rows[name]
                    iid_cells.append(f"{r['r_hat']:.3f}/{r['ess_bulk']:5.0f}")
                    worst["iid"].setdefault(name, []).append((r["r_hat"], r["ess_bulk"]))
                print(f"{theta:5.2f} {n:5d} {seed:4d} | {draws['theta'].mean():6.3f} "
                      f"[{low:6.3f}, {high:6.3f}] {str(bool(low <= theta <= high)):5s} | "
                      f"{' '.join(cells)} | {' '.join(iid_cells)}", flush=True)
    print(f"\n90% intervals covering the truth, of {total} fits: "
          + ", ".join(f"{name} {count}" for name, count in covered.items()))
    for option, table in worst.items():
        for name, values in table.items():
            r_hats = [value[0] for value in values]
            ess = [value[1] for value in values]
            print(f"{option} {name:22s} R-hat {min(r_hats):.3f} to {max(r_hats):.3f}, "
                  f"bulk ESS {min(ess):.0f} to {max(ess):.0f} over {len(values)} fits")


REPLICATES = 400
CALIBRATION = dict(chains=2, warmup=300, draws=500)


def calibration():
    print(f"\ncalibration: {REPLICATES} series of 120 points per theta, fit on 116, "
          f"forecast 4, {CALIBRATION}; pointwise 90% interval coverage (MCSE)")
    for theta in (0.8, -0.6, 0.4):
        hits = {"ma1": np.zeros(4), "iid": np.zeros(4)}
        widths = {"ma1": np.zeros(4), "iid": np.zeros(4)}
        for replicate in range(REPLICATES):
            y = simulate(120, theta, np.random.default_rng([2, replicate, stream(theta)]))
            train, future = y[:116], y[116:]
            for noise in hits:
                fit = model(train, noise).fit(train, seed=replicate, **CALIBRATION)
                lower, upper = fit.forecast(4, seed=replicate).interval(0.9)
                hits[noise] += (lower <= future) & (future <= upper)
                widths[noise] += upper - lower
        for noise, count in hits.items():
            coverage = count / REPLICATES
            mcse = np.sqrt(coverage * (1 - coverage) / REPLICATES)
            cells = " ".join(f"{c:.3f} ({s:.3f})" for c, s in zip(coverage, mcse))
            width = " ".join(f"{w:.3f}" for w in widths[noise] / REPLICATES)
            print(f"theta {theta:5.2f} {noise}: coverage h=1..4 {cells}; mean width {width}",
                  flush=True)


PRIOR_REPLICATES = 600
#: Shape-4 priors with means 0.05, 0.005 and 0.3, so the simulated series stay in
#: the range of the fixed-parameter checks above.
CALIBRATION_PRIORS = {"level": (4.0, 0.15), "seasonal": (4.0, 0.015),
                      "observation": (4.0, 0.9)}


def prior_calibration():
    """Coverage when the parameters and initial state are drawn from the model's prior.

    Averaged over the prior, a pointwise 90% posterior-predictive interval covers the
    future value with probability exactly 0.9 when the posterior is exact, so a
    shortfall beyond Monte Carlo error is a bug, not a prior that disagrees with a
    fixed truth.
    """
    print(f"\nprior calibration: {PRIOR_REPLICATES} series of 120 points, parameters, "
          f"theta and initial state drawn from the prior {CALIBRATION_PRIORS}, theta "
          f"~ ShiftedBetaPrior(2, 2), level and three seasonal states ~ N(0, 1); fit on "
          f"116, forecast 4, {CALIBRATION}")
    ig = rmc.InverseGammaPrior
    model = rmc.BayesianSeasonalLocalLevel(
        period=PERIOD, level_variance_prior=ig(*CALIBRATION_PRIORS["level"]),
        seasonal_variance_prior=ig(*CALIBRATION_PRIORS["seasonal"]),
        observation_variance_prior=ig(*CALIBRATION_PRIORS["observation"]),
        initial_level=0.0, initial_seasonal_effects=np.zeros(PERIOD),
        initial_level_variance=1.0, initial_seasonal_variance=1.0, observation_noise="ma1")
    hits = {level: np.zeros(4) for level in (0.5, 0.9)}
    for replicate in range(PRIOR_REPLICATES):
        rng = np.random.default_rng(20_000 + replicate)
        variances = [scale / rng.gamma(shape) for shape, scale in CALIBRATION_PRIORS.values()]
        theta = 2.0 * rng.beta(2.0, 2.0) - 1.0
        sd = np.sqrt(variances)
        level, effects = rng.normal(), list(rng.normal(size=PERIOD - 1))
        previous, y = rng.normal(0.0, sd[2]), np.empty(120)
        for t in range(120):
            level += rng.normal(0.0, sd[0])
            new = -sum(effects) + rng.normal(0.0, sd[1])
            effects = [new] + effects[:-1]
            innovation = rng.normal(0.0, sd[2])
            y[t] = level + new + innovation + theta * previous
            previous = innovation
        fit = model.fit(y[:116], seed=replicate, **CALIBRATION)
        forecast = fit.forecast(4, seed=replicate)
        for level_, count in hits.items():
            lower, upper = forecast.interval(level_)
            count += (lower <= y[116:]) & (y[116:] <= upper)
    for level_, count in hits.items():
        coverage = count / PRIOR_REPLICATES
        mcse = np.sqrt(level_ * (1 - level_) / PRIOR_REPLICATES)
        cells = " ".join(f"{c:.3f}" for c in coverage)
        print(f"nominal {level_}: coverage h=1..4 {cells} (MCSE at nominal {mcse:.3f})",
              flush=True)


def rolling_origin():
    print("\nbacktest: theta 0.8, 300 points, origins 200, 204, ..., horizon 4, "
          f"{CALIBRATION}")
    y = simulate(300, 0.8, np.random.default_rng(7))
    results = {}
    for noise in ("ma1", "iid"):
        results[noise] = rmc.backtest(model(y, noise), y, horizon=4, initial=200, step=4,
                                      fit_kwargs=CALIBRATION, levels=(0.5, 0.9),
                                      baseline_period=PERIOD)
    comparison = rmc.compare_backtests(
        {"ma1": results["ma1"], "iid": results["iid"],
         "seasonal naive": results["ma1"].baseline()},
        levels=(0.5, 0.9), period=PERIOD, by_horizon=True)
    print(comparison)


def main():
    print(f"rustmc {rmc.__version__} ({rmc.__file__})")
    chosen = sys.argv[1:] or ["recovery", "calibration", "prior", "backtest"]
    runs = {"recovery": recovery, "calibration": calibration, "prior": prior_calibration,
            "backtest": rolling_origin}
    for name in chosen:
        runs[name]()


if __name__ == "__main__":
    sys.exit(main())
