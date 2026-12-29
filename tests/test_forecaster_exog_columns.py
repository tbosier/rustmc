"""Column names of a DataFrame `exog`, from a forecaster's own fit to its forecast.

A coefficient belongs to a position in the design, so a forecast from the training
columns in another order used to give each column another column's coefficient, and
no error. `tests/test_matrix_columns.py` covers the same rule for graph models, and
`tests/test_forecast_workflow.py` for `ForecastSession`.
"""
import json
import re
from collections import deque
from pathlib import Path

import numpy as np
import pytest

import rustmc as mc

FIXTURES = Path(__file__).resolve().parents[1] / "rust_core" / "tests" / "fixtures"
SMALL = dict(chains=1, draws=60, warmup=60, seed=3)
rng = np.random.default_rng(8)
COLUMNS = {"price": rng.normal(size=40), "holiday": rng.normal(size=40)}
FUTURE = {"price": np.array([1.0, 0.0]), "holiday": np.array([0.0, 1.0])}
ORDER, SWAPPED = ("price", "holiday"), ("holiday", "price")
ETA = 1.0 + COLUMNS["price"] - COLUMNS["holiday"]
Y = 5.0 * ETA + 0.1 * rng.normal(size=40)
COUNTS = rng.poisson(np.exp(ETA)).astype(float)

VARIANCE = mc.InverseGammaPrior(3.0, 0.1)
PRIOR = mc.GaussianCoefficientPrior([0.0, 0.0], 100.0 * np.eye(2))
FIXED = mc.VarianceParameter.fixed(0.01)


class Frame:
    """The parts of a pandas or polars DataFrame that a forecaster reads."""
    dtypes = None

    def __init__(self, data, labels=None):
        self.columns = list(data) if labels is None else labels
        self.values = np.column_stack(list(data.values()))

    def to_numpy(self):
        return self.values

    def __array__(self, dtype=None, copy=None):
        return self.values.astype(dtype or float)


@pytest.fixture(params=["stand-in", "pandas", "polars"])
def frame(request):
    return Frame if request.param == "stand-in" else pytest.importorskip(request.param).DataFrame


def design(columns, order=ORDER):
    return {name: columns[name] for name in order}


def array(columns, order=ORDER):
    return np.column_stack([columns[name] for name in order])


def regression(model):
    def train(exog):
        fit = model.fit(Y, exog=exog, coefficient_prior=PRIOR, **SMALL)
        return lambda future: fit.forecast(2, exog=future).observation_samples
    return train


def batch_cell(exog):
    batch = regression_batch([exog], ["cell"])
    return lambda future: batch.forecast(2, exog=[future])["cell"].observation_samples


def fit_of_a_batch(exog):
    fit = regression_batch([exog], ["cell"])["cell"]
    return lambda future: fit.forecast(2, exog=future).observation_samples


def regression_batch(designs, ids, **options):
    count = len(ids)
    return mc.BayesianLocalLevel(VARIANCE, VARIANCE).fit_batch(
        [Y] * count, ids, exog=designs, coefficient_priors=[PRIOR] * count, **SMALL, **options)


def structural_fit(exog):
    return mc.StructuralModel([
        mc.StructuralComponent.level("level", FIXED, 5.0, 1.0),
        mc.StructuralComponent.regression("x", [0.0, 0.0], 100.0 * np.eye(2)),
    ], FIXED).fit(Y, exog=exog, **SMALL)


def glm_fit(make, observations, exog):
    return make(coefficient_sd=5.0).fit([observations], exog=[exog], **SMALL)


def structural(reload=False):
    def train(exog):
        fit = structural_fit(exog)
        fit = mc.StructuralFit.from_json(fit.to_json()) if reload else fit
        return lambda future: fit.forecast(2, exog=future).observation_samples
    return train


def glm(make, observations, reload=False):
    def train(exog):
        fit = glm_fit(make, observations, exog)
        fit = mc.DynamicGLMFit.from_json(fit.to_json()) if reload else fit
        return lambda future: fit.forecast(2, exog=[future]).observation_samples
    return train


# Every way to train a forecaster on a design and forecast from another one, with the
# name the error gives the second.
ROUTES = {
    "local level": (regression(mc.BayesianLocalLevel(VARIANCE, VARIANCE)), "exog"),
    "seasonal": (regression(mc.BayesianSeasonalLocalLevel(4, *[VARIANCE] * 3)), "exog"),
    "trend": (regression(mc.BayesianLocalLinearTrend(*[VARIANCE] * 3)), "exog"),
    "batch": (batch_cell, "exog"),
    "fit of a batch": (fit_of_a_batch, "exog"),
    "structural": (structural(), "exog"),
    "structural, loaded": (structural(reload=True), "exog"),
    "Poisson": (glm(mc.BayesianDynamicPoisson, COUNTS), "exog[0]"),
    "Poisson, loaded": (glm(mc.BayesianDynamicPoisson, COUNTS, reload=True), "exog[0]"),
    "negative binomial": (glm(mc.BayesianDynamicNegativeBinomial, COUNTS), "exog[0]"),
    "dynamic hurdle": (glm(mc.BayesianDynamicHurdleLogNormal, COUNTS), "exog[0]"),
    "hierarchical regression": (glm(mc.BayesianHierarchicalDynamicRegression, Y), "exog[0]"),
}


@pytest.fixture(params=list(ROUTES))
def route(request):
    return ROUTES[request.param]


def refused(name="exog", trained=ORDER, given=SWAPPED):
    """The error names the design and shows both lists, in the words of the graph check."""
    def shown(names):
        return "[" + ", ".join(f'"{name}"' for name in names) + "]"
    return pytest.raises(ValueError, match=re.escape(
        f"matrix '{name}': future features {shown(given)} must match training order {shown(trained)}"))


def test_a_forecast_from_reordered_columns_is_refused(route, frame):
    train, name = route
    forecast = train(frame(design(COLUMNS)))
    # The same columns are used as an array of them is, before and after a refusal.
    expected = forecast(array(FUTURE))
    np.testing.assert_array_equal(forecast(frame(design(FUTURE))), expected)
    with refused(name):
        forecast(frame(design(FUTURE, SWAPPED)))
    np.testing.assert_array_equal(forecast(frame(design(FUTURE))), expected)


def test_other_names_and_other_counts_are_refused_with_both_lists(route):
    train, name = route
    forecast = train(Frame(design(COLUMNS)))
    column = np.ones(2)
    with refused(name, given=("price", "rain")):
        forecast(Frame({"price": column, "rain": column}))
    with refused(name, given=("price", "holiday", "rain")):
        forecast(Frame({"price": column, "holiday": column, "rain": column}))


def test_names_on_one_side_only_are_not_compared(route):
    train, _ = route
    trained_on_array = train(array(COLUMNS))
    trained_on_frame = train(Frame(design(COLUMNS)))
    numbered = Frame(design(FUTURE, SWAPPED), labels=[0, 1])
    repeated = Frame(design(FUTURE, SWAPPED), labels=["a", "a"])
    expected = trained_on_array(array(FUTURE, SWAPPED))
    for forecast, future in [
        (trained_on_array, Frame(design(FUTURE, SWAPPED))),
        (trained_on_array, repeated),
        (trained_on_frame, array(FUTURE, SWAPPED)),
        (trained_on_frame, numbered),
        (train(Frame(design(COLUMNS), labels=[0, 1])), Frame(design(FUTURE, SWAPPED))),
    ]:
        np.testing.assert_array_equal(forecast(future), expected)


def test_repeated_names_are_refused_at_training(route):
    train, name = route
    with pytest.raises(ValueError, match=re.escape(
            f"matrix '{name}': DataFrame column names must be unique to be checked; "
            'got ["price", "price"]')):
        train(Frame(design(COLUMNS), labels=["price", "price"]))


def test_a_frame_needs_one_name_per_column():
    with pytest.raises(ValueError, match="matrix 'exog' has 2 columns but 3 column names"):
        structural_fit(Frame(design(COLUMNS), labels=["price", "holiday", "rain"]))


def test_every_series_of_a_panel_has_the_same_columns():
    model = mc.BayesianHierarchicalDynamicRegression(coefficient_sd=5.0)
    named, swapped = Frame(design(COLUMNS)), Frame(design(COLUMNS, SWAPPED))

    def train(*designs):
        return model.fit([Y, Y], exog=list(designs), **SMALL)

    for designs in [(named, swapped), (named, array(COLUMNS)), (array(COLUMNS), named)]:
        with pytest.raises(ValueError, match="every design of a panel must have the same column names"):
            train(*designs)
        with pytest.raises(ValueError, match="every design of a panel must have the same column names"):
            model.prior_predictive(40, groups=2, exog=list(designs), draws=2)
    fit = train(named, named)
    good, bad, plain = Frame(design(FUTURE)), Frame(design(FUTURE, SWAPPED)), array(FUTURE)
    expected = fit.forecast(2, exog=[plain, plain]).mean
    np.testing.assert_array_equal(fit.forecast(2, exog=(good, good)).mean, expected)
    with refused("exog[1]"):
        fit.forecast(2, exog=[good, bad])
    # Checked before the conversion, which only reports a panel of uneven widths.
    with refused("exog[1]", given=("price",)):
        fit.forecast(2, exog=[good, Frame({"price": np.ones(2)})])
    # The series must agree with each other whether or not the fit has names.
    unnamed = train(array(COLUMNS), array(COLUMNS))
    for trained, designs in [(fit, [good, plain]), (unnamed, [good, bad]), (unnamed, [plain, good])]:
        with pytest.raises(ValueError, match="every design of a panel must have the same column names"):
            trained.forecast(2, exog=designs)
    unnamed.forecast(2, exog=[bad, bad])


def test_each_batch_cell_is_checked_against_its_own_training_frame():
    ids = ["a", "b", "array", "c"]
    batch = regression_batch(
        [Frame(design(COLUMNS)), Frame(design(COLUMNS, SWAPPED)), array(COLUMNS), Frame(design(COLUMNS))], ids)
    good, bad = Frame(design(FUTURE)), Frame(design(FUTURE, SWAPPED))
    forecast = batch.forecast(2, exog=[good, bad, bad, good])
    # Cells a and b hold the same columns in different orders, each forecast in its own.
    np.testing.assert_allclose(
        forecast["a"].observation_mean, forecast["b"].observation_mean, atol=0.5)
    with pytest.raises(ValueError, match='cell "b": .*must match training order'):
        batch.forecast(2, exog=[good, good, bad, good])
    collected = batch.forecast(2, exog=[bad, bad, bad, good], errors="collect")
    assert list(collected.errors) == ["a"]
    assert "matrix 'exog': future features" in collected.errors["a"]
    np.testing.assert_array_equal(
        collected["c"].observation_samples, forecast["c"].observation_samples)


def test_a_batch_cell_with_repeated_names_fails_alone():
    repeated = Frame(design(COLUMNS), labels=["price", "price"])
    batch = regression_batch([repeated, Frame(design(COLUMNS))], ["bad", "good"], errors="collect")
    assert list(batch.errors) == ["bad"]
    assert "column names must be unique" in batch.errors["bad"]


SAVED = {
    "structural": (structural_fit, mc.StructuralFit, 3),
    "dynamic GLM": (lambda exog: glm_fit(mc.BayesianDynamicPoisson, COUNTS, exog), mc.DynamicGLMFit, 2),
}


@pytest.mark.parametrize("train,loader,version", SAVED.values(), ids=SAVED)
def test_only_a_fit_with_names_saves_them(train, loader, version):
    named, unnamed = train(Frame(design(COLUMNS))).to_json(), train(array(COLUMNS)).to_json()
    assert loader.from_json(named).to_json() == named
    artifact = json.loads(named)
    assert artifact["version"] == version
    assert artifact["posterior"].pop("exog_columns") == list(ORDER)
    # Without them the artifact is the one a design without names has always had.
    assert artifact == json.loads(unnamed)
    assert loader.from_json(unnamed).to_json() == unnamed


@pytest.mark.parametrize("file,loader,wrap", [
    ("structural_v1_frame.json", mc.StructuralFit, lambda x: x),
    ("dynamic_glm_v1_frame.json", mc.DynamicGLMFit, lambda x: [x]),
])
def test_a_fit_saved_by_an_earlier_version_has_no_names(file, loader, wrap):
    # Trained on a pandas frame (price, holiday) by the 0.16.0 wheel on PyPI.
    saved = (FIXTURES / file).read_text()
    fit = loader.from_json(saved)
    np.testing.assert_array_equal(
        fit.forecast(2, exog=wrap(Frame(design(FUTURE, SWAPPED)))).observation_samples,
        fit.forecast(2, exog=wrap(array(FUTURE, SWAPPED))).observation_samples)
    assert fit.to_json() == saved


def test_state_space_rows_are_checked_against_those_of_the_model(frame):
    # A regression with known variances: the states are the coefficients, one per column.
    model = mc.LinearGaussianStateSpace(
        np.eye(2), [1.0, 0.0], 1e-9 * np.eye(2), 0.01, [0.0, 0.0], 100.0 * np.eye(2))

    def rows(columns, order=ORDER):
        return frame(design(columns, order))

    named, unnamed = (model.with_observation_rows(x) for x in (rows(COLUMNS), array(COLUMNS)))

    def forecast(trained, future):
        return trained.forecast(Y - 5.0, 2, future_observation_rows=future).observation_means

    expected = forecast(unnamed, array(FUTURE))
    np.testing.assert_allclose(expected, [5.0, -5.0], atol=0.2)
    np.testing.assert_array_equal(forecast(named, rows(FUTURE)), expected)
    with refused("future_observation_rows"):
        forecast(named, rows(FUTURE, SWAPPED))
    # Names on one side only are not compared.
    np.testing.assert_array_equal(forecast(named, array(FUTURE)), expected)
    np.testing.assert_array_equal(forecast(unnamed, rows(FUTURE, SWAPPED)), expected[::-1])
    with pytest.raises(ValueError, match="matrix 'observation_rows': DataFrame column names must be unique"):
        model.with_observation_rows(Frame(design(COLUMNS), labels=["price", "price"]))
    # A model of no observations yet has names too.
    empty = {name: np.empty(0) for name in ORDER}
    with refused("future_observation_rows"):
        model.with_observation_rows(frame(empty)).forecast(
            [], 2, future_observation_rows=rows(FUTURE, SWAPPED))
    with pytest.raises(ValueError, match="matrix 'observation_rows': DataFrame column names must be unique"):
        model.with_observation_rows(Frame(empty, labels=["price", "price"]))


def test_a_backtest_refuses_a_panel_whose_frames_differ(frame):
    """Its folds are arrays, so the model cannot see that the columns changed places."""
    rng = np.random.default_rng(0)
    y = rng.poisson(3.0, (2, 12))
    price, holiday = rng.normal(size=(2, 12))
    ordered = frame({"price": price, "holiday": holiday})
    reordered = frame({"holiday": holiday, "price": price})
    options = dict(horizon=2, origins=[10], fit_kwargs=dict(chains=1, draws=5, warmup=5))
    model = mc.BayesianDynamicPoisson()
    mc.backtest(model, y, exog=[ordered, ordered], **options)
    mc.backtest(model, y, exog=np.zeros((2, 12, 2)).tolist(), **options)
    for panel in ([ordered, reordered], deque([ordered, np.zeros((12, 2))]), [ordered, frame({"price": price})]):
        with pytest.raises(ValueError, match="every design of a panel must have the same column names"):
            mc.backtest(model, y, exog=panel, **options)


def test_a_row_with_an_entry_called_columns_is_not_a_frame():
    """A pandas Series gives its entries as attributes, so this one has ``columns`` too."""
    class Row:
        ndim, dtypes, columns, to_numpy = 1, None, 2.0, None

        def __array__(self, dtype=None, copy=None):
            return np.array([self.columns, 1.0], dtype=dtype)

    model = mc.BayesianLocalLevel(VARIANCE, VARIANCE)
    options = dict(coefficient_prior=PRIOR, chains=1, draws=5, warmup=5)
    result = mc.backtest(model, Y, exog=[Row()] * len(Y), horizon=2, origins=[len(Y) - 2], fit_kwargs=options)
    assert len(result.folds) == 1
