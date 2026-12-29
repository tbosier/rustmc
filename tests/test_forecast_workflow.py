"""Forecast workflow contracts: proper scores, temporal splits, paths and artifacts."""
from collections import deque
import datetime
import re
from types import SimpleNamespace

import numpy as np
import pytest

import rustmc as r
from rustmc.forecasting import _feature_names


def test_scores_match_pairwise_crps_and_deterministic_absolute_error():
    rng = np.random.default_rng(501)
    samples = rng.normal(size=(2, 15, 4))
    actual = np.array([1., 2., -1., 0.])
    flat = samples.reshape(-1, 4)
    reference = np.abs(flat - actual).mean(axis=0) - np.abs(flat[:, None] - flat[None]).mean(axis=(0, 1))/2
    np.testing.assert_allclose(r.crps(samples, actual), reference, atol=1e-14)
    np.testing.assert_allclose(r.weighted_interval_score(np.zeros((20, 1)), [1.], levels=(.8, .95)), 1.)
    np.testing.assert_allclose(r.crps(np.zeros((20, 1)), [1.]), 1.)
    np.testing.assert_allclose(r.crps([0., 1.], .5), .25)
    assert np.isnan(r.score_forecast(samples, [1., np.nan, 0., 2.])["wis"][1])
    with pytest.raises(ValueError, match="unique"):
        r.weighted_interval_score(samples, actual, levels=(.9, .9))


def test_naive_preserves_panel_dependence_and_seasonal_recursion():
    y = np.array([0., 1., 0., 2., 0., 4., 0., 5.])
    np.testing.assert_array_equal(r.seasonal_naive(y, 5, period=2), [0., 5., 0., 5., 0.])
    samples = r.naive_forecast(np.stack([y, 2*y]), 8, period=2, draws=100, seed=9)
    assert samples.shape == (1, 100, 2, 8)
    np.testing.assert_allclose(samples[:, :, 1], 2*samples[:, :, 0])
    with pytest.raises(ValueError, match="difference"):
        r.naive_forecast([1.], 3)


def test_backtest_only_exposes_training_data_and_slices_future_design():
    calls = []
    class Model:
        def fit(self, y, exog, seed):
            calls.append((y.copy(), exog.copy(), seed))
            terminal = y[-1]
            class Fit:
                def forecast(self, steps, exog, seed):
                    np.testing.assert_array_equal(exog[:, 0], np.arange(len(y), len(y)+steps))
                    return SimpleNamespace(observation_samples=np.full((2, 3, steps), terminal))
                def diagnostics(self):
                    return [{"name": "test", "r_hat": 1.0}]
            return Fit()
    factory_inputs = []
    def factory(train):
        factory_inputs.append(train.copy())
        return Model()
    y = np.arange(10, dtype=float)
    first = r.backtest(factory, y, horizon=2, origins=[4, 6], exog=y[:, None])
    repeat = r.backtest(factory, y, horizon=2, origins=[6, 4], exog=y[:, None])
    assert [len(v) for v in factory_inputs] == [4, 6, 6, 4]
    assert calls[0][2] == calls[3][2]
    np.testing.assert_array_equal(first.folds[0].samples, repeat.folds[1].samples)
    np.testing.assert_array_equal(first.summary()["bias"], [-1., -2.])
    assert first.folds[0].diagnostics[0]["r_hat"] == 1.


def test_backtest_collects_failures_and_rejects_leaky_kwargs():
    class Bad:
        def fit(self, y, **kwargs):
            raise ValueError("deliberate failure")
    result = r.backtest(Bad(), np.arange(8.), horizon=2, origins=[3, 5], errors="collect")
    assert set(result.errors) == {3, 5}
    assert result.summary() == {}
    with pytest.raises(ValueError, match="sliced"):
        r.backtest(Bad(), np.arange(8.), horizon=2, origins=[3], fit_kwargs={"exog": np.ones((8, 1))})


def test_draw_archive_and_aggregation_preserve_joint_dependence(tmp_path):
    rng = np.random.default_rng(78)
    x = rng.normal(size=(2, 20, 4))
    panel = np.stack([x, -x], axis=2)
    f = r.ForecastDraws(panel, panel/2, dates=("a", "b", "c", "d"), series=("one", "two"))
    total = f.aggregate()
    np.testing.assert_allclose(total.observation_samples, 0.)
    np.testing.assert_allclose(total.interval(cumulative=True), 0.)
    path = tmp_path / "forecast.npz"
    f.save(path)
    restored = r.ForecastDraws.load(path)
    np.testing.assert_array_equal(restored.observation_samples, panel)
    assert restored.dates == f.dates
    assert restored.series == f.series
    assert not restored.observation_samples.flags.writeable
    with pytest.raises(ValueError, match="conditional mean"):
        r.ForecastDraws(x).interval(kind="mean")


def test_scenarios_mix_whole_paths_and_validate_weights():
    low = r.ForecastDraws(np.ones((1, 10, 3)))
    high = r.ForecastDraws(np.full((1, 10, 3), 10.))
    mix = r.ScenarioForecast({"low": low, "high": high}, {"low": .7, "high": .3}).mixture(draws=10000, seed=67)
    samples = mix.observation_samples
    assert (samples == samples[..., :1]).all()
    assert abs((samples[..., 0] == 10.).mean() - .3) < .02
    with pytest.raises(ValueError, match="sum"):
        r.ScenarioForecast({"a": low}, {"a": .5}).mixture()


def test_session_feature_validation_and_transactional_refit():
    class Model:
        def fit(self, y, exog, **kwargs):
            if not np.isfinite(y).all():
                raise ValueError("bad data")
            return SimpleNamespace(forecast=lambda steps, **kw: SimpleNamespace(
                observation_samples=np.full((1, 5, steps), y.mean())))
    design = r.NamedDesign(np.ones((3, 2)), ("price", "holiday"))
    session = r.ForecastSession(Model(), [1., 2., 3.], exog=design)
    with pytest.raises(ValueError, match="training order"):
        session.forecast(2, exog=r.NamedDesign(np.ones((2, 2)), ("holiday", "price")))
    session.update([4.], exog=r.NamedDesign(np.ones((1, 2)), design.features))
    assert len(session.observations) == 4
    with pytest.raises(ValueError, match="bad data"):
        session.update([np.inf], exog=r.NamedDesign(np.ones((1, 2)), design.features))
    assert len(session.observations) == 4
    f = session.forecast(2, exog=r.NamedDesign(np.ones((2, 2)), design.features), dates=("Jan", "Feb"))
    np.testing.assert_allclose(f.observation_mean, [2.5, 2.5])
    scenarios = r.forecast_scenarios(session, {"base": r.NamedDesign(np.ones((2, 2)), design.features)})
    assert scenarios.forecasts["base"].observation_samples.shape == (1, 5, 2)
    with pytest.raises(ValueError, match="directly"):
        r.ForecastSession(Model(), [1., 2.], fit_kwargs={"exog": np.ones((2, 1))})


def test_unnamed_session_refuses_names_it_cannot_check():
    class Model:
        def fit(self, y, exog, **kwargs):
            return SimpleNamespace(forecast=lambda steps, exog, **kw: SimpleNamespace(
                observation_samples=np.broadcast_to(exog[:, 0], (1, 5, steps))))
    session = r.ForecastSession(Model(), [1., 2., 3.], exog=np.ones((3, 2)))
    future = np.array([[1., 2.], [3., 4.]])
    named = r.NamedDesign(future, ("price", "holiday"))
    for call in (lambda: session.forecast(2, exog=named), lambda: session.update([4., 5.], exog=named),
                 lambda: r.forecast_scenarios(session, {"base": named})):
        with pytest.raises(ValueError, match="trained without feature names.*NamedDesign.*training order"):
            call()
    assert len(session.observations) == 3
    np.testing.assert_array_equal(session.forecast(2, exog=named.values).observation_mean, [1., 3.])
    session.update([4., 5.], exog=future)
    assert len(session.observations) == 5


class Frame:
    """The parts of a pandas or polars DataFrame that a session reads."""
    def __init__(self, data):
        self.columns = list(data)
        self.dtypes = [np.asarray(column).dtype for column in data.values()]
        self.data = data

    def to_numpy(self):
        return np.column_stack([self.data[name] for name in self.columns])

    def __array__(self, dtype=None, copy=None):
        return self.to_numpy().astype(dtype or float)


@pytest.fixture(params=["stand-in", "pandas"])
def frame(request):
    return Frame if request.param == "stand-in" else pytest.importorskip("pandas").DataFrame


class FirstColumnModel:
    """Forecasts the first design column, so a reordered design shows in the output."""
    def fit(self, y, exog=None, **kwargs):
        return SimpleNamespace(forecast=lambda steps, exog=None, **kw: SimpleNamespace(
            observation_samples=np.broadcast_to(np.asarray(exog)[:, 0], (1, 5, steps))))


def test_data_frame_columns_are_checked_like_named_features(frame):
    price, holiday = [20., 21., 22.], [0., 1., 0.]
    session = r.ForecastSession(FirstColumnModel(), [1., 2., 3.], exog=frame({"price": price, "holiday": holiday}))
    assert session.features == ("price", "holiday")
    ordered, reordered = frame({"price": price, "holiday": holiday}), frame({"holiday": holiday, "price": price})
    other = frame({"price": price, "promotion": holiday})
    for design, message in ((reordered, "training order"), (other, "training order"),
                            (r.NamedDesign(np.ones((3, 2)), ("holiday", "price")), "training order"),
                            (np.ones((3, 2)), "NamedDesign or a DataFrame")):
        for call in (lambda: session.forecast(3, exog=design), lambda: session.update([4., 5., 6.], exog=design),
                     lambda: r.forecast_scenarios(session, {"base": design})):
            with pytest.raises(ValueError, match=message):
                call()
    assert len(session.observations) == 3
    for design in (ordered, r.NamedDesign(np.column_stack([price, holiday]), ("price", "holiday"))):
        np.testing.assert_array_equal(session.forecast(3, exog=design).observation_mean, price)
        scenario = r.forecast_scenarios(session, {"base": design}).forecasts["base"]
        np.testing.assert_array_equal(scenario.observation_mean, price)
    session.update([4., 5., 6.], exog=ordered)
    assert session.exog.shape == (6, 2)


def test_named_session_accepts_a_matching_data_frame(frame):
    design = r.NamedDesign(np.ones((3, 2)), ("price", "holiday"))
    session = r.ForecastSession(FirstColumnModel(), [1., 2., 3.], exog=design)
    np.testing.assert_array_equal(
        session.forecast(2, exog=frame({"price": [7., 8.], "holiday": [0., 1.]})).observation_mean, [7., 8.])
    with pytest.raises(ValueError, match="training order"):
        session.forecast(2, exog=frame({"holiday": [0., 1.], "price": [7., 8.]}))


def test_data_frame_names_need_a_named_session(frame):
    named = frame({"price": [7., 8.], "holiday": [0., 1.]})
    session = r.ForecastSession(FirstColumnModel(), [1., 2., 3.], exog=np.ones((3, 2)))
    with pytest.raises(ValueError, match="trained without feature names"):
        session.forecast(2, exog=named)
    with pytest.raises(ValueError, match="require a ForecastSession"):
        r.forecast_scenarios(session.fit, {"base": named})
    # Columns labeled 0, 1, ... are what a frame made from an array has: no names.
    unnamed = frame({0: [7., 8.], 1: [0., 1.]})
    np.testing.assert_array_equal(session.forecast(2, exog=unnamed).observation_mean, [7., 8.])
    assert r.ForecastSession(FirstColumnModel(), [1., 2.], exog=unnamed).features is None
    with pytest.raises(ValueError, match="trained without feature names"):
        session.forecast(2, exog=frame({1: [0., 1.], 0: [7., 8.]}))


def test_a_panel_of_data_frames_is_checked(frame):
    class PanelModel:
        def fit(self, y, exog, **kwargs):
            return SimpleNamespace(forecast=lambda steps, exog, **kw: SimpleNamespace(
                observation_samples=np.broadcast_to(exog[..., 0], (1, 5, len(y), steps))))
    one, other = {"price": [7., 8.], "holiday": [0., 1.]}, {"holiday": [0., 1.], "price": [7., 8.]}
    session = r.ForecastSession(PanelModel(), np.ones((2, 2)), exog=[frame(one), frame(one)])
    assert session.features == ("price", "holiday")
    np.testing.assert_array_equal(session.forecast(2, exog=[frame(one)] * 2).observation_mean, [[7., 8.]] * 2)
    with pytest.raises(ValueError, match="training order"):
        session.forecast(2, exog=[frame(other)] * 2)
    for mixed in ([frame(one), frame(other)], (frame(one), np.ones((2, 2)))):
        for call in (lambda: session.forecast(2, exog=mixed), lambda: session.update(np.ones((2, 2)), exog=mixed),
                     lambda: r.forecast_scenarios(session, {"base": mixed}),
                     lambda: r.forecast_scenarios(session.fit, {"base": mixed}),
                     lambda: r.ForecastSession(PanelModel(), np.ones((2, 2)), exog=mixed)):
            with pytest.raises(ValueError, match="every design of a panel"):
                call()


def test_a_named_design_refuses_a_data_frame_with_other_columns(frame):
    """Its own names would hide that the columns of the frame are in another order."""
    features = ("price", "holiday")
    ordered, reordered = frame({"price": [7.], "holiday": [1.]}), frame({"holiday": [1.], "price": [7.]})
    for design in (reordered, [reordered] * 2, frame({"price": [7.], "promotion": [1.]})):
        with pytest.raises(ValueError, match="columns .* do not match the features .*price.*holiday"):
            r.NamedDesign(design, features)
    np.testing.assert_array_equal(r.NamedDesign(ordered, features).values, [[7., 1.]])
    assert r.NamedDesign([ordered] * 2, features).values.shape == (2, 1, 2)
    # A frame made from an array has no names to compare.
    np.testing.assert_array_equal(r.NamedDesign(frame({0: [7.], 1: [1.]}), features).values, [[7., 1.]])


def test_whole_number_columns_are_one_name_as_integers_or_floats(frame):
    """Dummies of one variable are labeled 1.0 where its data had a missing value, and 1 where not."""
    for integers, floats in (((1, 2), (1., 2.)), ((0, 1), (0., 1.))):
        first, second = [frame(dict(zip(labels, ([7., 8.], [0., 1.])))) for labels in (integers, floats)]
        for training, future in ((first, second), (second, first)):
            session = r.ForecastSession(FirstColumnModel(), [1., 2.], exog=training)
            np.testing.assert_array_equal(session.forecast(2, exog=future).observation_mean, [7., 8.])
    # The text of the labels is as good a name for them.
    labels = (1., 2.)
    named = r.NamedDesign(frame({label: [7.] for label in labels}), tuple(map(str, labels)))
    assert named.features == ("1.0", "2.0")
    halves = frame({1.5: [7., 8.], 2: [0., 1.]})
    session = r.ForecastSession(FirstColumnModel(), [1., 2.], exog=halves)
    with pytest.raises(ValueError, match="training order"):
        session.forecast(2, exog=frame({1: [7., 8.], 2: [0., 1.]}))


def test_only_whole_numbers_that_count_the_columns_are_no_names():
    for labels in ([0, 1], [0., 1.], [np.int8(0), np.float32(1)], [-0., 1]):
        assert _feature_names(Frame({label: [7.] for label in labels})) is None
    # These equal 0 and 1, but someone chose them.
    for labels in ([False, True], [np.timedelta64(0, "D"), np.timedelta64(1, "D")], [0j, 1 + 0j]):
        assert _feature_names(Frame({label: [7.] for label in labels})) == tuple(map(str, labels))
    assert _feature_names(Frame({float("nan"): [7.], float("inf"): [7.], 2.**60: [7.]})) == ("nan", "inf", str(2**60))


@pytest.mark.parametrize("source", ["stand-in", "xarray"])
def test_an_array_with_a_columns_dimension_is_not_a_data_frame(source):
    """An xarray DataArray has a `columns` attribute when a dimension is called that."""
    values = np.array([[7., 1.], [8., 0.]])
    if source == "xarray":
        design = pytest.importorskip("xarray").DataArray(values, dims=("time", "columns"))
    else:
        design = type("Array", (), {"columns": [object(), object()], "to_numpy": lambda self: values,
                                    "__array__": lambda self, dtype=None, copy=None: values})()
    session = r.ForecastSession(FirstColumnModel(), [1., 2.], exog=values)
    np.testing.assert_array_equal(session.forecast(2, exog=design).observation_mean, [7., 8.])
    assert r.ForecastSession(FirstColumnModel(), [1., 2.], exog=design).features is None
    np.testing.assert_array_equal(r.NamedDesign(design, ("price", "holiday")).values, values)


def test_a_panel_of_data_frames_is_checked_in_any_sequence(frame):
    ordered, reordered = [frame({name: [value] for name, value in columns}) for columns in
                          ((("price", 7.), ("holiday", 1.)), (("holiday", 1.), ("price", 7.)))]
    with pytest.raises(ValueError, match="do not match the features"):
        r.NamedDesign(deque([reordered]), ("price", "holiday"))
    session = r.ForecastSession(FirstColumnModel(), [1.], exog=deque([ordered]))
    assert session.features == ("price", "holiday")
    with pytest.raises(ValueError, match="training order"):
        session.forecast(1, exog=deque([reordered]))
    # NumPy reads a memoryview as an array, and it cannot be iterated in two dimensions.
    plain = memoryview(np.array([[7., 1.]]))
    assert r.ForecastSession(FirstColumnModel(), [1.], exog=plain).features is None


def test_repeated_data_frame_columns_are_refused():
    pandas = pytest.importorskip("pandas")
    repeated = pandas.DataFrame([[7., 0.], [8., 1.]], columns=["price", "price"])
    with pytest.raises(ValueError, match="column names must be unique"):
        r.ForecastSession(FirstColumnModel(), [1., 2.], exog=repeated)


def test_data_frame_columns_need_not_be_strings():
    pandas = pytest.importorskip("pandas")
    # get_dummies labels its columns with the values it found: here numbers and NaN, then booleans.
    def dummies(values):
        return pandas.get_dummies(pandas.Series(values), dummy_na=None in values, dtype=float)
    for values in ([1.5, 2.5, None], [False, True]):
        session = r.ForecastSession(FirstColumnModel(), [1.] * len(values), exog=dummies(values))
        design = dummies(values)
        np.testing.assert_array_equal(
            session.forecast(len(values), exog=design).observation_mean, [1.] + [0.] * (len(values) - 1))
        with pytest.raises(ValueError, match="training order"):
            session.forecast(len(values), exog=design.iloc[:, ::-1])
        with pytest.raises(ValueError, match="NamedDesign or a DataFrame"):
            session.forecast(len(values), exog=design.to_numpy())
    missing = pandas.DataFrame([[7.], [8.]], columns=pandas.Index([pandas.NA], dtype=object))
    session = r.ForecastSession(FirstColumnModel(), [1., 2.], exog=missing)
    np.testing.assert_array_equal(session.forecast(2, exog=missing).observation_mean, [7., 8.])


def test_session_without_a_design_still_takes_one_with_no_columns():
    fixed = r.VarianceParameter.fixed
    model = r.StructuralModel([r.StructuralComponent.level("level", fixed(.1), 0., 1.)], fixed(.2))
    session = r.ForecastSession(model, [1., 2., 3.], fit_kwargs=dict(chains=1, draws=4, warmup=1))
    empty = r.NamedDesign(np.empty((2, 0)), ())
    assert session.forecast(2, exog=empty).observation_samples.shape == (1, 4, 2)
    assert r.forecast_scenarios(session, {"base": empty}).forecasts["base"].observation_samples.shape == (1, 4, 2)
    with pytest.raises(r.InferenceError, match="total regression features"):
        session.forecast(2, exog=r.NamedDesign(np.ones((2, 1)), ("price",)))


def test_missing_baseline_does_not_discard_model_fold():
    class Model:
        def fit(self, y, **kwargs):
            return SimpleNamespace(forecast=lambda steps, **kw: SimpleNamespace(
                observation_samples=np.zeros((1, 3, steps))))
    result = r.backtest(Model(), [0., 1., np.nan, 2., 3.], horizon=2, origins=[3])
    assert result.errors == {}
    assert 3 in result.baseline_errors
    assert "crps" in result.summary()


def test_forecast_arithmetic_checks_range():
    f = r.ForecastDraws(np.full((2, 20, 3), 1e308))
    np.testing.assert_allclose(f.observation_mean, 1e308)
    with pytest.raises(ValueError, match="floating-point"):
        _ = f.cumulative_observation_samples


@pytest.mark.parametrize("series", [
    [("east", 1), ("east", 2)],
    [("east", (1, "a")), ("east", (1, "b"))],
    list(np.array([1, 2])),
    [("east", np.int64(1)), ("east", np.int64(2))],
    [np.float32(0.1), np.float32(0.2)],
    [True, np.bool_(False)],
    [None, ("east", None)],
])
def test_series_labels_survive_save_and_load(tmp_path, series):
    forecast = r.ForecastDraws(np.ones((1, 3, 2, 4)), series=series)
    forecast.save(tmp_path / "forecast.npz")
    loaded = r.ForecastDraws.load(tmp_path / "forecast.npz")
    assert loaded.series == forecast.series
    assert {label: i for i, label in enumerate(loaded.series)} == {label: i for i, label in enumerate(series)}
    assert [type(label) for label in loaded.series] == [
        type(label.item() if isinstance(label, np.generic) else label) for label in series]


def test_multiindex_labels_survive_save_and_load(tmp_path):
    pd = pytest.importorskip("pandas")
    index = pd.MultiIndex.from_product([["east", "west"], [1, 2]])
    forecast = r.ForecastDraws(np.ones((1, 3, 4, 2)), series=index)
    forecast.save(tmp_path / "forecast.npz")
    assert r.ForecastDraws.load(tmp_path / "forecast.npz").series == tuple(index)


def test_a_tuple_labeled_forecast_saved_by_0_16_loads(tmp_path):
    # What 0.16.0 wrote for these labels, and then could not read back.
    path = tmp_path / "forecast.npz"
    np.savez_compressed(path, observations=np.ones((1, 3, 2, 4)), metadata=np.array(
        '{"format": "rustmc.forecast", "version": 1, "dates": null, '
        '"series": [["east", 1], ["east", 2]], "metadata": {}, "has_mean": false}'))
    assert r.ForecastDraws.load(path).series == (("east", 1), ("east", 2))


@pytest.mark.parametrize("label", [
    np.datetime64("2026-01-01T00", "ns"), np.timedelta64(1, "ns"), datetime.date(2026, 1, 1), 1 + 2j,
    float("nan"), float("inf"), np.float32("nan"), ("east", float("nan")), ("east", ("a", datetime.date(2026, 1, 1))),
])
def test_save_refuses_and_names_any_other_label(tmp_path, label):
    path = tmp_path / "forecast.npz"
    with pytest.raises(TypeError, match=re.escape(f"cannot save {label!r} as a series label")):
        r.ForecastDraws(np.ones((1, 3, 1, 4)), series=[label]).save(path)
    assert not path.exists()


def test_mixtures_draw_the_same_scenario_whatever_order_it_is_listed_in():
    def forecast(value, source=None):
        return r.ForecastDraws(np.full((1, 4, 2, 1), float(value)), metadata={} if source is None else {"source": source})

    # One event moves both series, so their total is 0 or 200 and never 100.
    weights = {"high": .3, "low": .7}
    first = r.ScenarioForecast({"high": forecast(100), "low": forecast(0)}, weights).mixture(draws=2000, seed=3)
    second = r.ScenarioForecast({"low": forecast(0), "high": forecast(100)}, weights).mixture(draws=2000, seed=3)
    np.testing.assert_array_equal(first.observation_samples, second.observation_samples)
    assert abs((first.observation_samples == 100).mean() - .3) < .05
    assert first.metadata == second.metadata
    assert dict(zip(first.metadata["scenario_labels"], first.metadata["probabilities"])) == weights

    # A scenario of probability 0 that is listed first leaves no marker.
    mixed = r.ScenarioForecast({"z": forecast(1, "ReconciledForecast"), "a": forecast(1)}, {"z": 0., "a": 1.})
    assert "source" not in mixed.mixture(draws=8).metadata
