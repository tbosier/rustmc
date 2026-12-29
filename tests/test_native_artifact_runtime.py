"""The same artifact has identical evaluation, posterior, and prediction in Rust and Python."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import rustmc


@pytest.fixture
def run_native(tmp_path):
    executable = os.environ.get("RUSTMC_NATIVE_ARTIFACT_EXAMPLE")
    if not executable:
        pytest.skip("build the native load_model example and set RUSTMC_NATIVE_ARTIFACT_EXAMPLE")

    def run(compiled, data, position, future):
        paths = [tmp_path/f"{name}.json" for name in ("model","data","position","future")]
        for path, value in zip(paths, [json.loads(compiled.to_json()), data, position, future]):
            path.write_text(json.dumps(value))
        return json.loads(subprocess.check_output([executable, *map(str, paths)], text=True))
    return run


def test_native_runtime_matches_python(run_native):
    m = rustmc.ModelBuilder()
    mu = m.normal_prior("mu", 0., 1.)
    scale = m.half_normal_prior("scale", 1.)
    group = m.normal_prior("group", mu, scale)
    beta = m.vector_normal_prior("beta", 2, 0., 1.)
    m.normal_likelihood("obs", group + beta @ "X", .5, "y")
    m.potential("regularizer", -.01 * mu**4)
    compiled = m.compile()
    data = {"X": [[1., -.5], [1., .5], [1., 1.]], "y": [.2, .8, 1.1]}
    future = {"X": [[1., -.25], [1., .75]]}
    q = [.2, -.3, .4, -.1, .3]
    native = run_native(compiled, data, q, future)
    lp, gradient = compiled.log_density(data,q)
    np.testing.assert_allclose(native["log_density"],lp,rtol=1e-12)
    np.testing.assert_allclose(native["gradient"],gradient,rtol=1e-12,atol=1e-12)
    fit = compiled.sample(data,chains=2,warmup=500,draws=500,target_accept=.95,seed=42,show_progress=False)
    np.testing.assert_allclose(native["posterior_mean"],[fit.mean()[name] for name in native["param_names"]],rtol=1e-12)
    prediction = fit.predict(future,seed=43,expected=True)
    np.testing.assert_allclose(native["predictions"]["obs"],prediction["obs"],rtol=1e-12)
    restored = rustmc.CompiledModel.from_json(native["artifact"])
    np.testing.assert_allclose(restored.log_density(data,q)[1],gradient,rtol=1e-12)


def test_native_runtime_loads_a_model_with_many_added_terms(run_native):
    """Its JSON nests past the depth serde_json reads by default."""
    m = rustmc.ModelBuilder()
    mu = m.normal_prior("a", 0., 1.)
    data = {"y": [.2, -.4]}
    for i in range(100):
        mu = mu + m.normal_prior(f"b{i}", 0., .1) * f"x{i}"
        data[f"x{i}"] = [.01*i, -.02*i]
    m.normal_likelihood("obs", mu, 1., "y")
    compiled = m.compile()
    q = [.01]*101
    future = {key: values for key, values in data.items() if key != "y"}
    native = run_native(compiled, data, q, future)
    assert native["artifact"] == compiled.to_json()
    np.testing.assert_allclose(native["log_density"], compiled.log_density(data, q)[0], rtol=1e-12)
