"""Requests too large to hold raise instead of aborting the interpreter.

A failed Rust allocation aborts the process, so each of these calls used to
take Python down with "memory allocation ... failed".
"""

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
