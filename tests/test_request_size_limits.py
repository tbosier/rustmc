"""Requests too large to hold raise instead of aborting the interpreter.

A failed Rust allocation aborts the process, so each of these calls used to
take Python down with "memory allocation ... failed", or ran a warmup that
could not finish.
"""

import json
import subprocess
import sys

import numpy as np
import pytest
import rustmc as r

HUGE = 10**12
DATA = {"y": np.array([0.3, -0.2, 0.9])}


def model():
    b = r.ModelBuilder()
    mu = b.normal_prior("mu", 0.0, 1.0)
    b.normal_likelihood("obs", mu, 1.0, "y")
    return b


@pytest.mark.parametrize("option", ["draws", "warmup", "chains"])
def test_oversized_fits_raise(option):
    options = dict(draws=10, warmup=10, chains=1, show_progress=False)
    options[option] = HUGE
    with pytest.raises(ValueError, match="safety limit"):
        r.sample(model().build(), data=DATA, **options)
    with pytest.raises(ValueError, match="safety limit"):
        model().compile().sample(DATA, **options)


def test_too_many_threads_raise(capfd):
    """Starting them takes longer the more there are: 10**6 never returned."""
    options = dict(draws=10, warmup=10, chains=1, show_progress=True, threads=4_097)
    compiled = model().compile()
    prior = r.InverseGammaPrior(3.0, 1.0)
    calls = [
        lambda: r.sample(model().build(), data=DATA, **options),
        lambda: compiled.sample(DATA, **options),
        lambda: compiled.sample_batch([DATA], **options),
        lambda: list(compiled.sample_iter([("a", DATA)], **options)),
        lambda: compiled.pathfinder(DATA, threads=4_097),
        lambda: r.BayesianLocalLevel(prior, prior).fit_batch([DATA["y"]], ["a"], threads=4_097),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="4097 threads is above the safety limit of 4096"):
            call()
        assert capfd.readouterr().err == ""  # no progress bar was started


def test_oversized_prior_predictive_raises():
    with pytest.raises(ValueError, match="safety limit"):
        r.sample_prior_predictive(model().build(), DATA, HUGE)
    assert r.sample_prior_predictive(model().build(), DATA, 5)["obs"].shape == (5, 3)


def test_oversized_prediction_raises():
    fit = r.sample(model().build(), data=DATA, chains=2, draws=20, warmup=50,
                   show_progress=False)
    with pytest.raises(ValueError, match="safety limit"):
        fit.predict(sizes={"obs": HUGE})
    assert fit.predict(sizes={"obs": 4})["obs"].shape == (2, 20, 4)


def test_a_prediction_from_some_draws_is_limited_by_those():
    fit = model().compile().sample(DATA, draws=1000, warmup=10, chains=4, show_progress=False)
    # 4,000 draws of this many observations are over the limit of 10**9 values.
    sizes = {"obs": 250_001}
    with pytest.raises(ValueError, match="safety limit"):
        fit.posterior_predictive(sizes=sizes)
    with pytest.raises(ValueError, match="safety limit"):
        fit.posterior_predictive(n_samples=3999, sizes={"obs": 250_063})
    # A posterior draw is used once, however many are asked for.
    assert fit.posterior_predictive(n_samples=HUGE, sizes={"obs": 2})["obs"].shape == (4000, 2)
    for size in (sizes, {"obs": 2}):
        assert fit.posterior_predictive(n_samples=2, sizes=size)["obs"].shape == (2, size["obs"])
    with pytest.raises(ValueError, match="safety limit"):
        fit.posterior_predictive(n_samples=1, sizes={"obs": HUGE})


# Without its guard each call below aborts, panics, never returns, or fills
# memory first, so it runs in a child with a time limit and, where the system
# can set one, a memory cap. A call that could fill memory is skipped without it.
CHILD = """
import numpy as np, rustmc as r
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2**33, 2**33))
except (ImportError, OSError, ValueError):
    if FILLS_MEMORY:
        raise SystemExit("no memory cap")
ig = r.InverseGammaPrior(3.0, 1.0)
y = [1.0, 2.0, 3.0, 2.0, 1.0, 2.5, 3.0, 2.0]
V = r.VarianceParameter
level = r.StructuralComponent.level("l", V.inverse_gamma(3.0, 1.0), initial_mean=0.0,
                                    initial_variance=4.0)
def vector_model(n):
    b = r.ModelBuilder()
    beta = b.vector_normal_prior("beta", n)
    b.normal_likelihood("obs", beta @ "x", 1.0, "y")
    return b
def fit(model, *data, **options):
    return model.fit(*data, **{**dict(chains=2, draws=5, warmup=5), **options})
try:
    CALL
except ValueError as error:
    print(type(error).__name__, error)
"""


def refusal(call, fills_memory=False):
    """The type and message of the ValueError that `call` raises in a child."""
    script = CHILD.replace("CALL", call).replace("FILLS_MEMORY", str(fills_memory))
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    if done.stderr.strip() == "no memory cap":
        pytest.skip("this system cannot cap the memory of the child process")
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout


@pytest.mark.parametrize("period", ["10**13", "2**62", "2**63"])
def test_oversized_seasonal_periods_raise(period):
    message = refusal(f"r.BayesianSeasonalLocalLevel({period}, ig, ig, ig)", fills_memory=True)
    assert message.startswith("InferenceError") and "safety limit" in message
    message = refusal(f"r.LinearGaussianStateSpace.seasonal_local_level({period}, 1.0, 1.0, 1.0)", fills_memory=True)
    assert message.startswith("StateSpaceError") and "safety limit" in message


@pytest.mark.parametrize("use", [
    "vector_model(10**13).compile()",
    "r.sample(vector_model(10**13).build(), data={'x': np.ones((8, 1)), 'y': y})",
    "r.sample_prior_predictive(vector_model(10**13).build(), {'x': np.ones((8, 1)), 'y': y}, 3)",
])
def test_oversized_vector_priors_raise(use):
    assert "safety limit" in refusal(use, fills_memory=True)


SCHEDULED = {
    "local_level": "fit(r.BayesianLocalLevel(ig, ig), y, {})",
    "trend": "fit(r.BayesianLocalLinearTrend(ig, ig, ig), y, {})",
    "seasonal": "fit(r.BayesianSeasonalLocalLevel(3, ig, ig, ig), y, {})",
    "seasonal_ma1": "fit(r.BayesianSeasonalLocalLevel(3, ig, ig, ig, observation_noise='ma1'), y, {})",
    "regression": "fit(r.BayesianLocalLevel(ig, ig), y, exog=np.arange(8.0).reshape(-1, 1), "
                  "coefficient_prior=r.GaussianCoefficientPrior([0.0], [[1.0]]), {})",
    "hurdle": "fit(r.BayesianHurdleLogNormal(ig, ig), y, {})",
    "hierarchical": "fit(r.BayesianHierarchicalMean(ig, ig, ig), [y, y], [0, 1], {})",
    "structural": "fit(r.StructuralModel([level], observation_variance=V.inverse_gamma(3.0, 1.0)), y, {})",
    "dynamic_poisson": "fit(r.BayesianDynamicPoisson(), [[1.0, 2.0]], {})",
    "dynamic_hurdle": "fit(r.BayesianDynamicHurdleLogNormal(), [[1.0, 2.0]], {})",
    "forecast_batch": "r.BayesianLocalLevel(ig, ig).fit_batch([y], ['a'], {})",
    "runoff": "fit(r.DirichletMultinomialRunoff([1.0, 1.0]), np.array([[1.0, np.nan]]), [0], 0, {})",
}


@pytest.mark.parametrize("sampler,option", [
    (sampler, option) for option in ("warmup=2**63", "thin=10**13") for sampler in SCHEDULED
    if (sampler, option) != ("runoff", "thin=10**13")  # it has no thinning
])
def test_schedules_that_cannot_finish_raise(sampler, option):
    assert "safety limit" in refusal(SCHEDULED[sampler].format(option))


@pytest.mark.parametrize("sampler", ["local_level", "dynamic_poisson", "runoff"])
def test_the_schedule_limit_is_over_all_chains(sampler):
    # Each chain alone is under the limit of 25 million.
    assert "safety limit" in refusal(SCHEDULED[sampler].format("chains=5, warmup=5_000_000"))


@pytest.mark.parametrize("sampler", [name for name in SCHEDULED if name != "runoff"])
def test_the_schedule_limit_multiplies_draws_by_thinning(sampler):
    # 40 million iterations; adding `thin` to the draws would make it under 50,000.
    assert "safety limit" in refusal(SCHEDULED[sampler].format("chains=4, draws=1000, thin=10_000"))


RUNOFF_KNOWN = ("fit(r.DirichletMultinomialRunoff([1.0, 1.0]), np.array([[1.0, np.nan]]), [0], 0, [3], {})")
ALL_ZERO = "fit(r.BayesianHurdleLogNormal(ig, ig), [0.0, np.nan, 0.0], {})"


@pytest.mark.parametrize("call", [
    # Both are sampled exactly, one iteration per draw. docs/runoff.md says warmup is ignored.
    RUNOFF_KNOWN.format("warmup=10**13"),
    ALL_ZERO.format("warmup=10**13"),
    ALL_ZERO.format("thin=10**13"),
    "r.BayesianHurdleLogNormal(ig, ig).fit_batch([[0.0, 0.0]], ['a'], chains=1, draws=5, warmup=10**13)",
])
def test_the_schedule_limit_counts_only_iterations_that_run(call):
    assert refusal(call) == ""


def test_the_schedule_limit_is_a_cell_error_when_a_batch_collects():
    collected = refusal("print(r.BayesianLocalLevel(ig, ig).fit_batch([[1.0, 2.0, 3.0]], ['a'], chains=1, "
                        "draws=5, warmup=10**13, errors='collect').errors)")
    assert collected.startswith("{'a':") and "safety limit" in collected


def test_oversized_leapfrog_counts_raise():
    message = refusal("vector_model(1).compile().sample({'x': np.ones((8, 1)), 'y': y}, chains=1, draws=1, warmup=1, "
                      "sampler='hmc', step_size=1e-9, num_leapfrog_steps=10**13, show_progress=False)")
    assert "num_leapfrog_steps must be between 1 and 25 million" in message


def test_the_schedule_limit_does_not_apply_to_saved_fits():
    fit = r.BayesianDynamicPoisson().fit([[1.0, 2.0]], chains=1, draws=2, warmup=5)
    saved = json.loads(fit.to_json())
    saved["posterior"]["config"]["warmup"] = 10**9
    assert r.DynamicGLMFit.from_json(json.dumps(saved)).draws == 2
