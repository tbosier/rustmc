"""A NumPy mask marks values that are not data, and NumPy's float conversion drops it.

The native binding refuses such arrays. The Python layer converts some
arguments itself, so it has to refuse them in the same words.
"""
from collections import UserList, deque
from types import SimpleNamespace

import numpy as np
import pytest

import rustmc as r

Y = np.arange(1., 9.)
X = np.column_stack([np.arange(8.), np.ones(8)])


def masked(values):
    """``values`` with one entry set to 1000 and masked."""
    values = np.ma.masked_array(np.array(values, dtype=float))
    values[(-1,) * values.ndim] = 1000.
    values[(-1,) * values.ndim] = np.ma.masked
    return values


class Model:
    """Accepts anything, so only the Python layer can refuse a mask."""
    def fit(self, y, **kwargs):
        return SimpleNamespace(forecast=lambda steps, **kw: SimpleNamespace(observation_samples=np.ones((1, 5, steps))))


def session():
    return r.ForecastSession(Model(), Y, exog=X, exposure=Y)


DRAWS = np.ones((1, 5, 8))
CALLS = {
    "NamedDesign": lambda m: r.NamedDesign(m(X), ("a", "b")),
    "ForecastSession observations": lambda m: r.ForecastSession(Model(), m(Y)),
    "ForecastSession exog": lambda m: r.ForecastSession(Model(), Y, exog=m(X)),
    "ForecastSession exposure": lambda m: r.ForecastSession(Model(), Y, exposure=m(Y)),
    "update observations": lambda m: session().update(m(Y), exog=X, exposure=Y),
    "update exog": lambda m: session().update(Y, exog=m(X), exposure=Y),
    "update exposure": lambda m: session().update(Y, exog=X, exposure=m(Y)),
    "forecast exog": lambda m: session().forecast(8, exog=m(X)),
    "forecast exposure": lambda m: session().forecast(8, exog=X, exposure=m(Y)),
    "forecast_scenarios session": lambda m: r.forecast_scenarios(session(), {"base": m(X)}),
    "forecast_scenarios fit": lambda m: r.forecast_scenarios(session().fit, {"base": m(X)}),
    "forecast_scenarios session exposure": lambda m: r.forecast_scenarios(session(), {"base": X}, exposure=m(Y)),
    "forecast_scenarios fit exposure": lambda m: r.forecast_scenarios(session().fit, {"base": X}, exposure=m(Y)),
    "backtest observations": lambda m: r.backtest(Model(), m(Y), horizon=2, origins=[4]),
    "backtest exog": lambda m: r.backtest(Model(), Y, exog=m(X), horizon=2, origins=[4]),
    "backtest exposure": lambda m: r.backtest(Model(), Y, exposure=m(Y), horizon=2, origins=[4]),
    "naive_forecast": lambda m: r.naive_forecast(m(Y), 2),
    "ForecastDraws observations": lambda m: r.ForecastDraws(m(DRAWS)),
    "ForecastDraws means": lambda m: r.ForecastDraws(DRAWS, m(DRAWS)),
    "aggregate weights": lambda m: r.ForecastDraws(np.ones((1, 5, 8, 2))).aggregate(weights=m(Y)),
    "crps samples": lambda m: r.crps(m(DRAWS), Y),
    "crps actual": lambda m: r.crps(DRAWS, m(Y)),
    "score_forecast actual": lambda m: r.score_forecast(DRAWS, m(Y)),
    "weighted_interval_score levels": lambda m: r.weighted_interval_score(DRAWS, Y, levels=m([.5, .8])),
    "pit actual": lambda m: r.pit(DRAWS, m(Y)),
    "interval_score actual": lambda m: r.interval_score(m(Y), Y, Y),
    "interval_score lower": lambda m: r.interval_score(Y, m(Y) * 0, Y + 1),
    "interval_score upper": lambda m: r.interval_score(Y, Y, m(Y)),
}


@pytest.mark.parametrize("call", CALLS)
def test_masked_entries_are_refused(call):
    with pytest.raises(ValueError, match="is a masked array with masked entries, and the mask would be ignored"):
        CALLS[call](masked)


def test_the_refusal_reads_like_the_native_one():
    prior = r.InverseGammaPrior(3., 1.)
    with pytest.raises(ValueError) as native:
        r.BayesianLocalLevel(prior, prior).fit(masked(Y))
    with pytest.raises(ValueError) as python:
        r.ForecastSession(Model(), masked(Y))
    assert str(python.value) == str(native.value)


def test_masks_inside_a_list_are_refused():
    for rows in ([*masked(X)], [[0., 1.]] * 7 + [[0., np.ma.masked]], [(0., 1.)] * 7 + [masked([0., 1.])]):
        with pytest.raises(ValueError, match="exog is a masked array"):
            r.ForecastSession(Model(), Y, exog=rows)


@pytest.mark.parametrize("sequence", [deque, UserList, lambda rows: [deque(rows)]])
def test_masks_inside_any_sequence_are_refused(sequence):
    panel, plain = sequence([masked(Y), Y]), sequence([Y, Y])
    for call in (lambda y: r.ForecastSession(Model(), y), lambda y: r.crps(np.ones((5,) + np.shape(plain)), y)):
        call(plain)
        with pytest.raises(ValueError, match="is a masked array with masked entries"):
            call(panel)
    # The native conversion has a check of its own.
    with pytest.raises(ValueError, match="is a masked array with masked entries"):
        r.BayesianDynamicPoisson().fit(panel, chains=1, draws=2, warmup=2)
    r.BayesianDynamicPoisson().fit(deque([Y, Y]), chains=1, draws=2, warmup=2)
    # Sequences that hold no arrays are not searched, however long they are.
    assert r.ForecastSession(Model(), range(3)).observations.tolist() == [0., 1., 2.]
    assert r.ForecastSession(Model(), memoryview(X)).observations.shape == X.shape


COPIES = {
    "NamedDesign": lambda x: r.NamedDesign(x, ("a", "b")).values,
    "ForecastDraws observations": lambda x: r.ForecastDraws(x).observation_samples,
    "ForecastDraws means": lambda x: r.ForecastDraws(x, x).mean_samples,
    "ForecastSession observations": lambda x: r.ForecastSession(Model(), x).observations,
    "ForecastSession exog": lambda x: r.ForecastSession(Model(), Y, exog=x).exog,
    "ForecastSession exposure": lambda x: r.ForecastSession(Model(), Y, exposure=x).exposure,
}


@pytest.mark.parametrize("copied", COPIES)
def test_a_copy_keeps_the_memory_order(copied):
    """NumPy adds in memory order, so another order gives sums that round differently."""
    draws = np.arange(48.).reshape(2, 12, 2)
    for x in (np.asfortranarray(draws), draws, draws.transpose(1, 0, 2)):
        kept = COPIES[copied](x)
        np.testing.assert_array_equal(kept, x)
        assert kept.strides == x.strides and not np.shares_memory(kept, x)


def test_the_mean_of_column_major_draws_rounds_as_it_did():
    path = [1e16, 0., 1., 1., -1e16, 0., 0., 0.]
    draws = np.asfortranarray(np.array([path, path]).T[np.newaxis])
    np.testing.assert_array_equal(r.ForecastDraws(draws).observation_mean, [.25, .25])


def test_backtest_reports_a_model_that_returns_masked_draws():
    class Masked(Model):
        def fit(self, y, **kwargs):
            return SimpleNamespace(forecast=lambda steps, **kw: SimpleNamespace(
                observation_samples=masked(np.ones((1, 5, steps)))))
    result = r.backtest(Masked(), Y, horizon=2, origins=[4], errors="collect")
    assert "samples is a masked array" in result.errors[4]


def test_backtest_scores_the_draws_it_keeps():
    class Lazy:
        """Draws that are made on conversion, and differ each time."""
        made = 0.

        def __array__(self, dtype=None, copy=None):
            self.made += 1.
            return np.full((1, 5, 2), self.made)
    class LazyModel(Model):
        def fit(self, y, **kwargs):
            return SimpleNamespace(forecast=lambda steps, **kw: SimpleNamespace(observation_samples=Lazy()))
    fold, = r.backtest(LazyModel(), np.zeros(6), horizon=2, origins=[4]).folds
    np.testing.assert_array_equal(fold.scores["bias"], fold.samples.mean(axis=(0, 1)))


@pytest.mark.parametrize("call", CALLS)
def test_a_mask_that_hides_nothing_is_accepted(call):
    CALLS[call](lambda values: np.ma.masked_array(np.array(values, dtype=float), mask=False))
