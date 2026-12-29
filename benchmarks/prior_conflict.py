"""False alarms and detections of the `prior_conflict` warning.

False alarms: series simulated from each model's own prior, with the initial state, the
coefficients and the variances drawn from it. Any failed `prior_conflict` is a false
alarm. The hurdle's first amount is made positive, and later ones are with probability
0.6 rather than one drawn from its prior.

Detections: the initial level sits 5, 10 or 20 prior standard deviations from
`initial_mean`, the other initial states and the coefficients are at their prior means,
and each variance is at its prior mode. In "structural, ar" the first state of the
autoregression is moved instead of the level.

The variance priors are inverse gamma. "3, 1" is the one the documentation uses, and
"0.5, 0.5" has no mean, so some of its series are dominated by one enormous variance.
The initial variance of the level is 100, the constructors' default, except in "level,
variance 1" and in the hurdle, whose default is 1. The hurdle's prior truncates its
process variance at 1 and its observation variance at 4, so those are redrawn until they
fall below.

Run with the build to measure on PYTHONPATH:
RAYON_NUM_THREADS=1 python -m benchmarks.prior_conflict [series per cell]
"""
import sys
from multiprocessing import Pool

import numpy as np
import rustmc as rmc

C, V = rmc.StructuralComponent, rmc.VarianceParameter
MODELS = ("level", "level, variance 1", "level, exog", "trend", "trend, exog", "seasonal",
          "seasonal, ma1", "hurdle", "structural", "structural, t", "structural, ar")
PRIORS = {"3, 1": (3.0, 1.0), "1, 0.1": (1.0, 0.1), "0.5, 0.5": (0.5, 0.5)}
# The check is separate from the fit, which can be as short as the API allows.
FIT = dict(chains=1, draws=1, warmup=0)


def simulate(transition, loading, initial_sd, process, noise, rng, shift, moved=0):
    """A series of `len(noise)` points; `shift` moves state `moved` from a mean of 0."""
    state = initial_sd * rng.standard_normal(len(initial_sd))
    if shift is not None:
        state = np.zeros(len(initial_sd))
        state[moved] = shift * initial_sd[moved]
    y = np.empty(len(noise))
    for t, error in enumerate(noise):
        state = transition @ state + np.sqrt(process) * rng.standard_normal(len(state))
        y[t] = loading[t] @ state + error
    return y


def case(name, prior, length, shift, rng):
    """(model, series, fit options) of one cell of the tables."""
    shape, scale = PRIORS[prior]
    ig, iv = rmc.InverseGammaPrior(shape, scale), V.inverse_gamma(shape, scale)

    def variances(n, upper=np.inf):
        if shift is not None:
            return np.full(n, scale / (shape + 1))
        while True:
            draw = scale / rng.gamma(shape, size=n)
            if np.all(draw < upper):
                return draw

    kind, _, option = name.partition(", ")
    noise = np.sqrt(variances(1, 4.0 if kind == "hurdle" else np.inf)) * rng.standard_normal(length)
    fit = {}
    if kind in ("level", "hurdle"):
        transition, h = np.eye(1), [1.0]
        initial = [1.0 if kind == "hurdle" or option == "variance 1" else 10.0]
        process = variances(1, 1.0 if kind == "hurdle" else np.inf)
        model = (rmc.BayesianHurdleLogNormal(ig, ig) if kind == "hurdle" else
                 rmc.BayesianLocalLevel(ig, ig, initial_variance=initial[0] ** 2))
    elif kind == "trend":
        transition, h, initial = np.array([[1.0, 1.0], [0.0, 1.0]]), [1.0, 0.0], [10.0, 10.0**0.5]
        process, model = variances(2), rmc.BayesianLocalLinearTrend(ig, ig, ig)
    elif kind == "seasonal":
        transition = np.array([[1.0, 0, 0, 0], [0, -1, -1, -1], [0, 1, 0, 0], [0, 0, 1, 0]])
        h, initial = [1.0, 1.0, 0.0, 0.0], [10.0] + [10.0**0.5] * 3
        process, options = np.r_[variances(2), 0.0, 0.0], {}
        if option == "ma1":
            theta = 2.0 * rng.beta(2.0, 2.0) - 1.0
            eps = np.sqrt(variances(1)) * rng.standard_normal(length + 1)
            noise = eps[1:] + theta * eps[:-1]
            options = dict(observation_noise="ma1",
                           ma_coefficient_prior=rmc.ShiftedBetaPrior(2.0, 2.0))
        model = rmc.BayesianSeasonalLocalLevel(4, ig, ig, ig, **options)
    else:
        # A damped trend, one weekly harmonic and an autoregression.
        cos, sin = np.cos(2 * np.pi / 7), np.sin(2 * np.pi / 7)
        transition = np.zeros((5, 5))
        transition[:2, :2] = [[1.0, 0.9], [0.0, 0.9]]
        transition[2:4, 2:4] = [[cos, sin], [-sin, cos]]
        transition[4, 4] = 0.6
        h, initial, process = [1.0, 0.0, 1.0, 0.0, 1.0], [10.0, 1.0, 2.0, 2.0, 1.0], variances(5)
        parts = [C.trend("trend", iv, iv, [0.0, 0.0], [[100.0, 0.0], [0.0, 1.0]], damping=0.9),
                 C.seasonal("week", 7.0, 1, iv, 4.0), C.ar("ar", [0.6], iv, [0.0], [[1.0]])]
        if option == "t":
            noise = np.sqrt(variances(1)) * rng.standard_t(3.0, size=length)
        model = rmc.StructuralModel(parts, observation_variance=iv,
                                    student_df=3.0 if option == "t" else None)
    loading = np.tile(h, (length, 1))
    if option == "exog":
        x, d = rng.standard_normal((length, 2)), len(transition)
        transition = np.block([[transition, np.zeros((d, 2))], [np.zeros((2, d)), np.eye(2)]])
        loading, initial = np.hstack([loading, x]), initial + [1.0, 1.0]
        process = np.r_[process, 0.0, 0.0]
        fit = dict(exog=x, coefficient_prior=rmc.GaussianCoefficientPrior([0.0, 0.0], np.eye(2)))
    moved = 4 if option == "ar" else 0
    y = simulate(transition, loading, np.array(initial), process, noise, rng, shift, moved)
    if kind == "hurdle":
        # The first amount is positive, so that there is always one.
        y = np.exp(y) * np.r_[True, rng.random(length - 1) < 0.6]
    return model, y, fit


def status(job):
    name, prior, length, shift, seed = job
    rng = np.random.default_rng([seed, length, MODELS.index(name), list(PRIORS).index(prior),
                                 shift or 0])
    model, y, options = case(name, prior, length, shift, rng)
    records = model.fit(y, seed=seed, **FIT, **options).warnings()
    return next((w["status"] for w in records if w["code"] == "prior_conflict"), "pass")


def main():
    count = int(sys.argv[1]) if sys.argv[1:] else 2000
    print(f"rustmc {rmc.__version__} ({rmc.__file__})")
    with Pool(6) as pool:
        def rate(name, prior, length, shift, n):
            jobs = [(name, prior, length, shift, seed) for seed in range(n)]
            found = pool.map(status, jobs, chunksize=10)
            unavailable = found.count("unavailable")
            note = f" ({unavailable} unavailable)" if unavailable else ""
            return f"{100 * found.count('fail') / n:.4g}{note}"

        lengths = (6, 40)
        print(f"\nfalse alarms, percent of {count} series, at {lengths} points")
        for name in MODELS[:-1]:
            cells = [f"IG({prior}): {', '.join(rate(name, prior, n, None, count) for n in lengths)}"
                     for prior in PRIORS]
            print(f"  {name:18s} " + "   ".join(cells), flush=True)
        shifted = max(1, count // 10)
        print(f"\ndetections, percent of {shifted} series, 5, 10 and 20 prior sds away")
        for name in MODELS:
            for prior in ("3, 1", "0.5, 0.5"):
                cells = [f"T={n}: {', '.join(rate(name, prior, n, k, shifted) for k in (5, 10, 20))}"
                         for n in lengths]
                print(f"  {name:18s} IG({prior}) " + "   ".join(cells), flush=True)


if __name__ == "__main__":
    sys.exit(main())
