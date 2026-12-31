"""Models whose expressions nest deeply, as a sum built in a loop does.

``mu = mu + b * "x"`` nests one operation per term. Anything here that could
overflow the native stack runs in its own process, so that a crash is a failed
test and not the end of the test run.
"""
import os
import subprocess
import sys

import numpy as np
import pytest
import rustmc

LIMIT = 12_000


def _loop_model(terms):
    rng = np.random.default_rng(terms)
    data = {f"x{i}": rng.normal(size=20) for i in range(terms)}
    data["y"] = rng.normal(size=20)
    builder = rustmc.ModelBuilder()
    mu = curved = builder.normal_prior("a", 0.0, 1.0)
    for i in range(terms):
        term = builder.normal_prior(f"b{i}", 0.0, 1.0) * f"x{i}"
        mu = mu + term
        curved = curved + term.tanh()
    scale = builder.half_normal_prior("s", 1.0)
    # A sum of plain products compiles to one operation, however many it has.
    builder.normal_likelihood("obs", mu, scale, "y")
    # A function of each product keeps every addition an operation of its own.
    builder.deterministic("curved", curved)
    return builder.compile(), data


@pytest.mark.parametrize("terms", [61, 200])
def test_a_model_with_many_added_terms_round_trips_exactly(terms):
    """61 terms and up used to save and then fail to load."""
    compiled, data = _loop_model(terms)
    text = compiled.to_json()
    loaded = rustmc.CompiledModel.from_json(text)
    assert loaded.to_json() == text
    position = np.linspace(-0.4, 0.4, len(compiled.param_names))
    value, gradient = compiled.log_density(data, position)
    loaded_value, loaded_gradient = loaded.log_density(data, position)
    assert loaded_value == value
    np.testing.assert_array_equal(loaded_gradient, gradient)

    options = dict(chains=2, draws=5, warmup=5, seed=3, show_progress=False)
    fit = compiled.sample(data, **options)
    draws = fit.get_samples_2d()
    curved = draws["a"][..., None] + sum(
        np.tanh(draws[f"b{i}"][..., None] * data[f"x{i}"]) for i in range(terms)
    )
    np.testing.assert_allclose(fit.deterministics()["curved"], curved, rtol=1e-12, atol=1e-12)
    saved = fit.to_json()
    restored = rustmc.FitResult.from_json(saved)
    assert restored.to_json() == saved
    for left, right in [
        (fit.get_samples_2d(), restored.get_samples_2d()),
        (fit.deterministics(), restored.deterministics()),
        (fit.log_likelihood(), restored.log_likelihood()),
        (fit.predict(seed=9), restored.predict(seed=9)),
        (fit.get_samples_2d(), loaded.sample(data, **options).get_samples_2d()),
    ]:
        assert left.keys() == right.keys()
        for name in left:
            np.testing.assert_array_equal(left[name], right[name])


def _run(script):
    result = subprocess.run(
        [sys.executable, "-c", script], env=os.environ, capture_output=True,
        text=True, timeout=300,
    )
    assert result.returncode == 0, (result.returncode, result.stderr[-2000:])
    return result.stdout


def test_an_expression_at_the_depth_limit_works_and_one_past_it_raises():
    """On the 2 MiB stack a Python thread has on Windows; Linux gives 8 MiB."""
    output = _run(f"""
import threading
import rustmc

def work():
    builder = rustmc.ModelBuilder()
    b = builder.normal_prior("b", 0.0, 1.0)
    expr = b * 1.0
    for _ in range({LIMIT} - 1):
        expr = -expr
    for grow in (lambda: -expr, lambda: expr + b, lambda: 1.0 / expr, expr.exp, expr.sum):
        try:
            grow()
        except ValueError as error:
            assert "nested {LIMIT + 1} operations deep; the limit is {LIMIT}" in str(error), error
        else:
            raise AssertionError("not refused")
    builder.normal_likelihood("obs", expr, 1.0, "y")
    builder.potential("p", expr)
    compiled = builder.compile()
    text = compiled.to_json()
    loaded = rustmc.CompiledModel.from_json(text)
    assert loaded.to_json() == text
    data = {{"y": [0.5, -0.5]}}
    assert loaded.log_density(data, [0.3])[0] == compiled.log_density(data, [0.3])[0]
    fit = compiled.sample(data, chains=1, draws=3, warmup=3, show_progress=False)
    assert rustmc.FitResult.from_json(fit.to_json()).to_json() == fit.to_json()
    print("done")

threading.stack_size(2 << 20)
thread = threading.Thread(target=work)
thread.start()
thread.join()
""")
    assert output == "done\n"


@pytest.mark.parametrize("loader", ["CompiledModel", "FitResult"])
def test_hostile_nesting_is_an_error(loader):
    output = _run(f"""
import json
import rustmc

builder = rustmc.ModelBuilder()
b = builder.normal_prior("b", 0.0, 1.0)
builder.normal_likelihood("obs", b, 1.0, "y")
saved = builder.compile()
if "{loader}" == "FitResult":
    saved = saved.sample({{"y": [0.5]}}, chains=1, draws=2, warmup=2, show_progress=False)
document = json.loads(saved.to_json())
model = document["model"] if "{loader}" == "FitResult" else document
model["definition"]["likelihoods"][0]["mu_expr"] = "@"
# Within the nesting an artifact may have, so it is parsed, and past the
# nesting an expression may have.
deep = json.dumps(document).replace(
    '"@"', '{{"Sum":' * 20_000 + '{{"Const":1.0}}' + "}}" * 20_000)
for text in ("[" * 2_000_000, '{{"model":' * 2_000_000, deep):
    try:
        rustmc.{loader}.from_json(text)
    except ValueError as error:
        print(str(error)[:200])
""")
    messages = output.splitlines()
    assert len(messages) == 3
    assert all("JSON is nested 2000000 levels deep" in m for m in messages[:2])
    assert f"nested 20000 operations deep; the limit is {LIMIT}" in messages[2]


@pytest.mark.parametrize("order", [1, -1])
def test_a_joint_model_saves_whatever_the_order_of_its_likelihoods(order):
    """The response of one likelihood is the predictor of the other."""
    builder = rustmc.ModelBuilder()
    a = builder.normal_prior("a", 0.0, 1.0)
    for add in [lambda: builder.normal_likelihood("cost", "y", 1.0, "z"),
                lambda: builder.log_normal_likelihood("amount", a, 1.0, "y")][::order]:
        add()
    compiled = builder.compile()
    assert rustmc.CompiledModel.from_json(compiled.to_json()).to_json() == compiled.to_json()
    data = {"y": [2.0, 3.0], "z": [1.0, 2.0]}
    fit = compiled.sample(data, chains=1, draws=3, warmup=3, show_progress=False)
    assert rustmc.FitResult.from_json(fit.to_json()).to_json() == fit.to_json()


def test_a_fit_that_would_not_load_is_not_saved():
    """A model may have no parameters, but a saved posterior must have some."""
    builder = rustmc.ModelBuilder()
    builder.normal_likelihood("obs", builder.data("x"), 1.0, "y")
    fit = builder.compile().sample(
        {"x": [1.0, 2.0], "y": [0.5, 1.5]}, chains=1, draws=2, warmup=2, show_progress=False
    )
    with pytest.raises(ValueError, match="cannot be saved: .* no parameters"):
        fit.to_json()
