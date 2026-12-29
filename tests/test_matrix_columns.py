"""Column names of a DataFrame matrix, from training to prediction.

A matrix product multiplies columns by position, so a prediction frame with the
training columns in another order used to give each column another column's
coefficient, and no error.
"""
import json
import re
from pathlib import Path

import numpy as np
import pytest

import rustmc

FIXTURES = Path(__file__).resolve().parents[1] / "rust_core" / "tests" / "fixtures"
# Trained on a pandas frame (price, temp) by the 0.16.0 wheel on PyPI.
V4 = (FIXTURES / "graph_fit_v4_frame.json").read_text()
QUICK = dict(chains=1, draws=20, warmup=50, seed=3, show_progress=False)
rng = np.random.default_rng(6)
PRICE, TEMP = rng.normal(size=(2, 30))
Y = PRICE - 2.0 * TEMP + 0.1 * rng.normal(size=30)


class Frame:
    """The parts of a pandas or polars DataFrame that a model reads."""
    dtypes = None

    def __init__(self, data):
        self.columns = list(data)
        self.data = data

    def to_numpy(self):
        return np.column_stack([self.data[name] for name in self.columns])

    def __array__(self, dtype=None, copy=None):
        return self.to_numpy().astype(dtype or float)


class Labeled(Frame):
    """A frame whose labels need not be as many or as distinct as its columns."""
    def __init__(self, labels, *columns):
        self.columns = labels
        self.data = np.column_stack(columns)

    def to_numpy(self):
        return self.data


@pytest.fixture(params=["stand-in", "pandas", "polars"])
def frame(request):
    return Frame if request.param == "stand-in" else pytest.importorskip(request.param).DataFrame


def training(make=Frame, order=("price", "temp")):
    columns = {"price": PRICE, "temp": TEMP}
    return {"X": make({name: columns[name] for name in order}), "y": Y}


def future(make=Frame, order=("price", "temp")):
    columns = {"price": np.array([1.0, 0.0]), "temp": np.array([0.0, 1.0])}
    return {"X": make({name: columns[name] for name in order})}


REVERSED = ("temp", "price")


def builder(data=None):
    m = rustmc.ModelBuilder(data)
    beta = m.vector_normal_prior("beta", 2, 0.0, 5.0)
    m.normal_likelihood("obs", beta @ "X", 0.1, "y")
    m.deterministic("mean", beta @ "X")
    return m


@pytest.fixture(scope="module")
def compiled():
    return builder(training()).compile()


def refused(trained=("price", "temp"), given=REVERSED):
    """The error names the matrix and shows both lists, in their own order."""
    def shown(names):
        return "[" + ", ".join(f'"{name}"' for name in names) + "]"
    return pytest.raises(ValueError, match=re.escape(
        f"matrix 'X': future features {shown(given)} must match training order {shown(trained)}"))


def assert_checked(fit):
    """`fit` remembers that it was trained on (price, temp)."""
    expected = fit.predict(future(), expected=True)["obs"].mean((0, 1))
    np.testing.assert_allclose(expected, [1.0, -2.0], atol=0.2)
    with refused():
        fit.predict(future(order=REVERSED))


def test_every_prediction_call_refuses_reordered_columns(frame):
    fit = builder().compile().sample(training(frame), **QUICK)
    assert_checked(fit)
    for call in [fit.predict, fit.deterministics, fit.posterior_predictive]:
        call(data=future(frame))
        with refused():
            call(data=future(frame, REVERSED))
    # Nothing is reordered or changed by a refused call.
    np.testing.assert_array_equal(
        fit.predict(future(frame), seed=1)["obs"],
        fit.predict({"X": np.eye(2)}, seed=1)["obs"],
    )


def test_other_names_and_other_counts_are_refused_with_both_lists():
    fit = builder().compile().sample(training(), **QUICK)
    column = np.ones(2)
    with refused(given=("price", "rain")):
        fit.predict({"X": Frame({"price": column, "rain": column})})
    with refused(given=("price", "temp", "rain")):
        fit.predict({"X": Frame({"price": column, "temp": column, "rain": column})})


def test_names_reach_the_fit_from_every_way_of_giving_the_data(compiled):
    named, unnamed = training(), {"X": np.column_stack([PRICE, TEMP]), "y": Y}
    bare = builder().compile()
    fits = {
        "rmc.sample, builder data": rustmc.sample(builder(named).build(), **QUICK),
        "rmc.sample, call data": rustmc.sample(builder().build(), named, **QUICK),
        "rmc.sample, frame over array": rustmc.sample(builder(unnamed).build(), named, **QUICK),
        "batch_sample, builder data":
            rustmc.batch_sample([(builder(named).build(), {})], **QUICK)[0],
        "batch_sample, call data": rustmc.batch_sample([(builder().build(), named)], **QUICK)[0],
        "sample, builder defaults": compiled.sample({}, **QUICK),
        "sample, call data": bare.sample(named, **QUICK),
        "bind": bare.sample(bare.bind(named), **QUICK),
        "bind, builder defaults": compiled.sample(compiled.bind({"y": Y}), **QUICK),
        "sample_batch": bare.sample_batch([named], **QUICK)[0],
        "sample_batch, defaults": compiled.sample_batch([{"y": Y}], **QUICK)[0],
        "sample_batch, shared":
            bare.sample_batch([{"y": Y}], shared={"X": named["X"]}, **QUICK)[0],
        "sample_batch, BoundModel": bare.sample_batch([bare.bind(named)], **QUICK)[0],
        "sample_iter": next(bare.sample_iter([("a", named)], **QUICK)).fit,
        "sample_iter, shared":
            next(bare.sample_iter([("a", {"y": Y})], shared={"X": named["X"]}, **QUICK)).fit,
    }
    fits["BatchResult.fit"] = fits["sample_batch"].fit
    fits["fit.model defaults"] = fits["bind"].model.sample({}, **QUICK)
    for label, fit in fits.items():
        print(label)
        assert_checked(fit)


def test_an_unnamed_override_drops_the_names_it_replaces(compiled):
    """The names belong to one matrix, not to its key."""
    array = {"X": np.column_stack([TEMP, PRICE]), "y": Y}
    for fit in [
        compiled.sample(array, **QUICK),
        compiled.sample(compiled.bind(array), **QUICK),
        compiled.sample_batch([array], **QUICK)[0],
        compiled.sample_batch([{"y": Y}], shared={"X": array["X"]}, **QUICK)[0],
        rustmc.sample(builder(training()).build(), array, **QUICK),
    ]:
        fit.predict(future())
        fit.predict(future(order=REVERSED))


def test_names_on_one_side_only_are_accepted():
    named = builder().compile().sample(training(), **QUICK)
    unnamed = builder().compile().sample({"X": np.column_stack([PRICE, TEMP]), "y": Y}, **QUICK)
    np.testing.assert_array_equal(
        named.predict({"X": np.eye(2)})["obs"], unnamed.predict(future())["obs"])
    # Nor are the names of the one side held to any rule: nothing reads them.
    for fit in [unnamed, rustmc.FitResult.from_json(V4)]:
        for given in [future(order=REVERSED)["X"], Labeled(["price", "price"], [1, 0], [0, 1]),
                      Labeled(["price"], [1, 0], [0, 1])]:
            for call in [fit.predict, fit.posterior_predictive, fit.deterministics]:
                call(data={"X": given})


def test_a_second_dataset_may_order_its_columns_its_own_way(compiled):
    """bind() takes a new dataset; each fit is checked against its own."""
    swapped = compiled.sample(training(order=REVERSED), **QUICK)
    np.testing.assert_allclose(swapped.mean()["beta[0]"], -2.0, atol=0.2)
    swapped.predict(future(order=REVERSED))
    with refused(trained=REVERSED, given=("price", "temp")):
        swapped.predict(future())
    batch = compiled.sample_batch([training(), training(order=REVERSED)], **QUICK)
    assert_checked(batch[0])
    bound = compiled.sample(compiled.bind(training(order=REVERSED)), **QUICK)
    for fit in [batch[1], bound]:
        fit.predict(future(order=REVERSED))
        with refused(trained=REVERSED, given=("price", "temp")):
            fit.predict(future())
    # The model a fit gives back takes another dataset in the same way.
    swapped.model.sample(training(), **QUICK).predict(future())


def test_positions_are_not_names():
    """Columns labeled 0, 1, ... say nothing about what they hold."""
    def positions(labels):
        return {"X": Frame(dict(zip(labels, [PRICE, TEMP]))), "y": Y}

    for labels in [(0, 1), (np.int64(0), np.int64(1)), (0.0, 1.0), (np.float32(0), np.float32(1))]:
        fit = builder().compile().sample(positions(labels), **QUICK)
        assert json.loads(fit.to_json())["version"] == 4
        fit.predict(future(order=REVERSED))
    # Any other labels are names, booleans and shifted integers among them, and
    # time offsets, which NumPy counts as integers equal to their positions.
    hours = np.timedelta64(0, "h"), np.timedelta64(1, "h")
    for labels, shown in [((1, 0), ("1", "0")), ((False, True), ("False", "True")),
                          (hours, ("0 hours", "1 hours")),
                          (("0", "1"), ("0", "1")), ((0.5, 1.0), ("0.5", "1"))]:
        fit = builder().compile().sample(positions(labels), **QUICK)
        with refused(trained=shown, given=("price", "temp")):
            fit.predict(future())


def test_pandas_default_columns_are_not_names():
    pd = pytest.importorskip("pandas")
    data = {"X": pd.DataFrame(np.column_stack([PRICE, TEMP])), "y": Y}
    fit = builder().compile().sample(data, **QUICK)
    fit.predict(future(order=REVERSED))


def test_an_array_with_a_columns_attribute_is_not_a_data_frame():
    """xarray reads a dimension or coordinate called columns as an attribute."""
    xr = pytest.importorskip("xarray")
    values = np.column_stack([PRICE, TEMP])
    for design in [
        xr.DataArray(values, dims=("columns", "feature")),
        xr.DataArray(values, dims=("row", "columns")),
        xr.DataArray(values, coords={"columns": 3}, dims=("row", "feature")),
    ]:
        fit = builder().compile().sample({"X": design, "y": Y}, **QUICK)
        assert json.loads(fit.to_json())["version"] == 4
        fit.predict(future())


def test_a_missing_label_matches_itself():
    """NaN != NaN, so a comparison of the labels themselves would never match."""
    labels = [0.0, float("nan")]
    fit = builder().compile().sample({"X": Labeled(labels, PRICE, TEMP), "y": Y}, **QUICK)
    fit.predict({"X": Labeled([0.0, float("nan")], np.ones(2), np.ones(2))})
    with refused(trained=("0", "nan"), given=("price", "temp")):
        fit.predict(future())


def test_a_whole_number_is_one_name_as_an_int_or_a_float():
    """pandas turns integer labels into floats, for one when a frame gains a missing label."""
    two = np.ones(2)
    fit = builder().compile().sample({"X": Labeled([1, 2], PRICE, TEMP), "y": Y}, **QUICK)
    for labels in [(1, 2), (1.0, 2.0), (np.float32(1), np.int8(2))]:
        fit.predict({"X": Labeled(labels, two, two)})
    for labels, shown in [((2.0, 1.0), ("2", "1")), ((1.5, 2), ("1.5", "2")), ((1, np.inf), ("1", "inf"))]:
        with refused(trained=("1", "2"), given=shown):
            fit.predict({"X": Labeled(labels, two, two)})


def test_repeated_names_are_refused_where_they_would_be_checked():
    labels = ["price", "price"]
    repeated = {"X": Labeled(labels, PRICE, TEMP), "y": Y}
    bare = builder().compile()
    trained = bare.sample(training(), **QUICK)
    with refused(given=labels):
        trained.predict({"X": Labeled(labels, np.ones(2), np.ones(2))})
    for call in [
        lambda: bare.bind(repeated),
        lambda: bare.sample(repeated, **QUICK),
        lambda: rustmc.sample(builder(repeated).build(), **QUICK),
        lambda: rustmc.batch_sample([(builder().build(), repeated)], **QUICK),
        lambda: rustmc.FitResult.from_json(json.dumps(with_columns({"X": labels}))),
    ]:
        with pytest.raises(ValueError, match=re.escape(
            "matrix 'X': DataFrame column names must be unique to be checked; "
            'got ["price", "price"]'
        )):
            call()


def test_there_must_be_a_name_for_every_column():
    short = Labeled(["price"], PRICE, TEMP)
    with pytest.raises(ValueError, match="matrix 'X' has 2 columns but 1 column names"):
        builder().compile().bind({"X": short, "y": Y})


# ── saved fits ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def saved():
    return builder().compile().sample(training(), **QUICK).to_json()


def with_columns(columns, version=5):
    """The version 4 fixture as a later version would hold it, with `columns`."""
    artifact = json.loads(V4)
    artifact["version"] = version
    artifact["training"]["columns"] = columns
    return artifact


def test_a_saved_fit_keeps_its_names(saved):
    artifact = json.loads(saved)
    assert artifact["version"] == 5
    assert artifact["training"]["columns"] == {"X": ["price", "temp"]}
    restored = rustmc.FitResult.from_json(saved)
    assert_checked(restored)
    assert restored.to_json() == saved
    assert_checked(restored.model.sample({}, **QUICK))


def test_a_version_5_fit_must_hold_valid_names():
    def load(artifact):
        return rustmc.FitResult.from_json(json.dumps(artifact))

    assert_checked(load(with_columns({"X": ["price", "temp"]})))
    for columns, version, message in [
        ({"X": ["price", "temp"]}, 4, "column names need artifact version 5"),
        ({}, 5, "version 5 stores the column names of at least one matrix"),
        ({"Z": ["price", "temp"]}, 5, "column names of 'Z', which is not a training matrix"),
        ({"X": ["price"]}, 5, "matrix 'X' has 2 columns but 1 column names"),
        ({"X": ["price", 1]}, 5, "invalid type"),
    ]:
        with pytest.raises(ValueError, match=message):
            load(with_columns(columns, version))


def test_a_fit_without_names_is_saved_as_before():
    data = {"X": np.column_stack([PRICE, TEMP]), "y": Y}
    artifact = json.loads(builder().compile().sample(data, **QUICK).to_json())
    assert artifact["version"] == 4
    assert set(artifact["training"]) == {"vectors", "matrices"}


def test_a_fit_saved_by_0_16_0_from_a_frame_has_no_names():
    """0.16.0 did not keep the names, so there is nothing to check."""
    fit = rustmc.FitResult.from_json(V4)
    beta = np.array([[draw[0], draw[1]] for chain in json.loads(V4)["posterior"]["samples"]
                     for draw in chain])
    for order in [("price", "temp"), REVERSED]:
        design = future(order=order)["X"].to_numpy()
        np.testing.assert_allclose(
            fit.predict(future(order=order), expected=True)["obs"].reshape(-1, 2),
            beta @ design.T, rtol=1e-12)
    assert fit.to_json() == V4
