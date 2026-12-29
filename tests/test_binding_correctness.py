"""Focused safety checks for Python model construction and binding."""

import re

import numpy as np
import pytest


def _model(rustmc, data=None):
    data = data or {"x": np.ones(4), "y": np.zeros(4)}
    builder = rustmc.ModelBuilder(data)
    beta = builder.normal_prior("beta", 0.0, 1.0)
    builder.normal_likelihood("y", beta * "x", 1.0, "y")
    return builder.build()


def test_builder_context_returns_self_and_never_suppresses(rustmc_module):
    builder = rustmc_module.ModelBuilder()
    with builder as entered:
        assert entered is builder

    with pytest.raises(RuntimeError, match="sentinel"):
        with builder:
            raise RuntimeError("sentinel")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_vector_data_is_rejected(rustmc_module, bad):
    with pytest.raises(ValueError, match="non-finite"):
        rustmc_module.ModelBuilder({"x": np.array([0.0, bad])})


def test_non_finite_matrix_data_is_rejected(rustmc_module):
    with pytest.raises(ValueError, match="non-finite"):
        rustmc_module.ModelBuilder({"X": np.array([[0.0, np.nan]])})


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"chains": 0}, "chains"),
        ({"draws": 0}, "draws"),
        ({"warmup": 0}, "warmup"),
        ({"step_size": float("nan")}, "step_size"),
        ({"step_size": -0.1}, "step_size"),
        ({"target_accept": float("nan")}, "target_accept"),
        ({"target_accept": 0.0}, "target_accept"),
        ({"target_accept": 1.0}, "target_accept"),
        ({"max_tree_depth": 0}, "max_tree_depth"),
        ({"max_tree_depth": 64}, "max_tree_depth"),
        ({"num_leapfrog_steps": 0}, "num_leapfrog_steps"),
    ],
)
@pytest.mark.parametrize("sampler", ["nuts", "hmc"])
def test_invalid_sample_configuration_fails_before_sampling(
    rustmc_module, kwargs, message, sampler
):
    config = {
        "chains": 1,
        "draws": 1,
        "warmup": 1,
        "show_progress": False,
        "sampler": sampler,
    }
    config.update(kwargs)
    with pytest.raises(ValueError, match=message):
        rustmc_module.sample(_model(rustmc_module), **config)


def test_numeric_sample_options_are_reported_before_an_unknown_sampler(rustmc_module):
    config = {"chains": 1, "draws": 1, "warmup": 1, "show_progress": False}
    with pytest.raises(ValueError, match="Unknown sampler 'gibbs'"):
        rustmc_module.sample(_model(rustmc_module), sampler="gibbs", **config)
    config["chains"] = 0
    with pytest.raises(ValueError, match="chains"):
        rustmc_module.sample(_model(rustmc_module), sampler="gibbs", **config)


def test_transition_diagnostics_expose_integrator_work(rustmc_module):
    fit = rustmc_module.sample(
        _model(rustmc_module),
        chains=1,
        draws=2,
        warmup=2,
        seed=19,
        max_tree_depth=3,
        show_progress=False,
    )
    telemetry = fit.transition_diagnostics()
    assert telemetry["total_transitions"] == 4
    assert telemetry["total_warmup_transitions"] == 2
    assert telemetry["total_draw_transitions"] == 2
    assert telemetry["total_leapfrog_steps"] >= 4
    assert len(telemetry["chains"]) == 1
    assert telemetry["chains"][0]["max_tree_depth"] <= 3


@pytest.mark.parametrize(
    "make_prior",
    [
        lambda b: b.normal_prior("beta", 0.0, 1.0),
        lambda b: b.half_normal_prior("beta", 1.0),
        lambda b: b.exponential_prior("beta", 1.0),
        lambda b: b.log_normal_prior("beta", 0.0, 1.0),
        lambda b: b.student_t_prior("beta", 4.0),
        lambda b: b.uniform_prior("beta", -2.0, 2.0),
        lambda b: b.gamma_prior("beta", 2.0, 1.0),
        lambda b: b.beta_prior("beta", 2.0, 2.0),
    ],
)
def test_prior_predictive_auto_vector_priors_have_compiled_width(
    rustmc_module, make_prior
):
    n, width, draws = 5, 3, 7
    builder = rustmc_module.ModelBuilder(
        {"X": np.arange(n * width, dtype=float).reshape(n, width), "y": np.zeros(n)}
    )
    beta = make_prior(builder)
    builder.normal_likelihood("y", beta @ "X", 1.0, "y")
    result = rustmc_module.sample_prior_predictive(
        builder.build(), n_samples=draws, seed=10
    )
    assert result["y"].shape == (draws, n)
    assert np.isfinite(result["y"]).all()


@pytest.mark.parametrize(
    "make_prior",
    [
        lambda b: b.half_normal_prior("beta", 1.0),
        lambda b: b.exponential_prior("beta", 1.0),
        lambda b: b.log_normal_prior("beta", 0.0, 0.5),
        lambda b: b.uniform_prior("beta", -2.0, 3.0),
        lambda b: b.gamma_prior("beta", 2.0, 1.0),
        lambda b: b.beta_prior("beta", 2.0, 3.0),
    ],
)
def test_constrained_auto_vector_draws_are_the_values_used_by_matvec(
    rustmc_module, make_prior
):
    width, draws = 3, 40
    builder = rustmc_module.ModelBuilder(
        {"X": np.eye(width), "y": np.zeros(width)}
    )
    beta = make_prior(builder)
    builder.normal_likelihood("y", beta @ "X", 1e-10, "y")
    result = rustmc_module.sample_prior_predictive(
        builder.build(), n_samples=draws, seed=99
    )

    displayed = np.column_stack([result[f"beta[{j}]"] for j in range(width)])
    np.testing.assert_allclose(result["y"], displayed, atol=1e-8, rtol=0.0)


@pytest.mark.parametrize(
    ("method", "args", "message"),
    [
        ("normal_prior", ("x", 0.0, 0.0), "sigma"),
        ("half_normal_prior", ("x", -1.0), "sigma"),
        ("exponential_prior", ("x", float("nan")), "rate"),
        ("log_normal_prior", ("x", 0.0, float("inf")), "sigma"),
        ("student_t_prior", ("x", 0.0), "nu"),
        ("uniform_prior", ("x", 2.0, 1.0), "lower"),
        ("bernoulli_prior", ("x", 1.1), "p"),
        ("poisson_prior", ("x", 0.0), "lam"),
        ("gamma_prior", ("x", -1.0, 2.0), "alpha"),
        ("beta_prior", ("x", 1.0, 0.0), "beta"),
        ("vector_normal_prior", ("x", 0), "n"),
    ],
)
def test_invalid_prior_domains_raise_value_error(
    rustmc_module, method, args, message
):
    builder = rustmc_module.ModelBuilder()
    with pytest.raises(ValueError, match=message):
        getattr(builder, method)(*args)


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("bernoulli_prior", ("z", 0.4)),
        ("poisson_prior", ("z", 2.0)),
    ],
)
def test_discrete_priors_are_prior_predictive_only(
    rustmc_module, method, args
):
    builder = rustmc_module.ModelBuilder()
    getattr(builder, method)(*args)
    spec = builder.build()

    # Discrete simulation remains a supported and useful operation.
    draws = rustmc_module.sample_prior_predictive(
        spec, n_samples=25, seed=7
    )["z"]
    assert len(draws) == 25
    assert np.all(np.equal(draws, np.floor(draws)))

    message = "cannot be sampled with HMC/NUTS"
    with pytest.raises(ValueError, match=message):
        builder.compile()
    with pytest.raises(ValueError, match=message):
        rustmc_module.sample(
            spec,
            chains=1,
            draws=1,
            warmup=1,
            show_progress=False,
        )
    with pytest.raises(ValueError, match=message):
        rustmc_module.batch_sample(
            [(spec, {})],
            chains=1,
            draws=1,
            warmup=1,
            show_progress=False,
        )


def test_invalid_constant_likelihood_scale_is_rejected(rustmc_module):
    builder = rustmc_module.ModelBuilder()
    beta = builder.normal_prior("beta", 0.0, 1.0)
    with pytest.raises(ValueError, match="sigma"):
        builder.normal_likelihood("y", beta * "x", 0.0, "y")


def test_empty_data_is_rejected(rustmc_module):
    with pytest.raises(ValueError, match="at least one"):
        rustmc_module.ModelBuilder({"x": np.array([], dtype=float)})


@pytest.mark.parametrize("entrypoint", ["sample", "batch", "prior_predictive"])
def test_cross_dimensional_override_removes_stale_bound_value(
    rustmc_module, entrypoint
):
    builder = rustmc_module.ModelBuilder(
        {"X": np.eye(2), "y": np.zeros(2)}
    )
    beta = builder.normal_prior("beta", 0.0, 1.0)
    builder.normal_likelihood("y", beta @ "X", 1.0, "y")
    spec = builder.build()
    wrong_kind = {"X": np.ones(2)}

    with pytest.raises(ValueError, match="matrix key 'X'"):
        if entrypoint == "sample":
            rustmc_module.sample(
                spec,
                data=wrong_kind,
                chains=1,
                draws=1,
                warmup=1,
                show_progress=False,
            )
        elif entrypoint == "batch":
            rustmc_module.batch_sample(
                [(spec, wrong_kind)],
                chains=1,
                draws=1,
                warmup=1,
                show_progress=False,
            )
        else:
            rustmc_module.sample_prior_predictive(
                spec, data=wrong_kind, n_samples=1
            )


def _call_with_data(rustmc, entrypoint, spec, data):
    config = {"chains": 1, "draws": 5, "warmup": 5, "show_progress": False}
    if entrypoint == "sample":
        return rustmc.sample(spec, data, **config)
    if entrypoint == "batch":
        return rustmc.batch_sample([(spec, data)], **config)
    return rustmc.sample_prior_predictive(spec, data, n_samples=3)


@pytest.mark.parametrize("entrypoint", ["sample", "batch", "prior_predictive"])
@pytest.mark.parametrize("bound", [True, False], ids=["bound", "unbound"])
@pytest.mark.parametrize(
    ("call", "message"),
    [
        ({"Y": np.ones(4)}, "unexpected data key 'Y'; did you mean 'y'?"),
        ({"X": np.ones((4, 2))}, "unexpected data key 'X'; did you mean 'x'?"),
        ({"region": np.ones(4)}, "unexpected data key 'region'"),
        # Another length must not hide the key behind a length error.
        ({"x": np.ones(3), "Y": np.ones(3)}, "unexpected data key 'Y'"),
        # The first in name order, whatever the dict's order.
        ({"b_typo": np.ones(4), "a_typo": np.ones(4)}, "unexpected data key 'a_typo'"),
    ],
)
def test_unknown_data_key_at_the_call_is_rejected(
    rustmc_module, entrypoint, bound, call, message
):
    """It used to be ignored, so the fit silently used the bound data."""
    builder = rustmc_module.ModelBuilder(
        {"x": np.ones(4), "y": np.zeros(4)} if bound else None
    )
    beta = builder.normal_prior("beta", 0.0, 1.0)
    builder.normal_likelihood("obs", beta * "x", 1.0, "y")
    if not bound:
        call = {"x": np.ones(4), "y": np.zeros(4), **call}
    with pytest.raises(ValueError, match=re.escape(message)):
        _call_with_data(rustmc_module, entrypoint, builder.build(), call)


@pytest.mark.parametrize("entrypoint", ["sample", "batch", "prior_predictive"])
def test_bound_columns_the_model_does_not_use(rustmc_module, entrypoint):
    """The builder may hold spare columns, but a call may not override one.

    Replacing a column the model never reads cannot change the answer, so a
    caller who does it expects something that will not happen.
    """
    spec = _model(
        rustmc_module, {"x": np.ones(4), "y": np.zeros(4), "spare": np.ones(4)}
    )
    _call_with_data(rustmc_module, entrypoint, spec, {})
    _call_with_data(rustmc_module, entrypoint, spec, {"x": np.zeros(4)})
    with pytest.raises(ValueError, match="unexpected data key 'spare'"):
        _call_with_data(rustmc_module, entrypoint, spec, {"spare": np.zeros(4)})


def test_every_way_a_model_reads_a_key_is_accepted_at_the_call(rustmc_module):
    """Observed, index, matrix, bare, potential, and deterministic columns."""
    data = {
        "x": np.arange(4.0),
        "group": np.array([0, 1, 1, 0]),
        "Z": np.eye(4)[:, :2],
        "w": np.ones(4),
        "d": np.ones(4),
        "offset": np.ones(4),
        "y": np.zeros(4),
    }
    builder = rustmc_module.ModelBuilder()
    a = builder.vector_normal_prior("a", 2)
    b = builder.vector_normal_prior("b", 2)
    c = builder.normal_prior("c", 0.0, 1.0)
    builder.potential("p", -((c * "w") ** 2).sum())
    builder.deterministic("doubled", c * "d" * 2.0)
    mean = a["group"] + b @ "Z" + (c * "x").tanh() + "offset"
    builder.normal_likelihood("obs", mean, 1.0, "y")
    spec = builder.build()
    assert set(builder.compile().required_keys) == set(data)
    for entrypoint in ("sample", "batch"):
        _call_with_data(rustmc_module, entrypoint, spec, data)


def test_zero_prior_predictive_draws_is_rejected(rustmc_module):
    with pytest.raises(ValueError, match="n_samples"):
        rustmc_module.sample_prior_predictive(
            _model(rustmc_module), n_samples=0
        )


def test_prior_predictive_does_not_require_a_likelihood(rustmc_module):
    """The docstring used to claim one was required; the behaviour never was.

    With no likelihood there is nothing to predict, but the prior draws of the
    parameters and of every deterministic are still exactly what "check whether
    your priors make sense before fitting" asks for -- and are the only thing
    available while the likelihood is still being decided.
    """
    x = np.arange(4, dtype=float)
    builder = rustmc_module.ModelBuilder({"x": x})
    alpha = builder.normal_prior("alpha", 0.0, 1.0)
    builder.deterministic("signal", alpha * "x")
    spec = builder.build()

    draws = rustmc_module.sample_prior_predictive(spec, n_samples=16, seed=11)

    assert set(draws) == {"alpha", "signal"}
    assert draws["alpha"].shape == (16,)
    assert draws["signal"].shape == (16, 4)
    np.testing.assert_allclose(draws["signal"], draws["alpha"][:, None] * x)


def test_prior_predictive_still_refuses_a_potential(rustmc_module):
    """The one structural requirement there is, and it is not a likelihood."""
    builder = rustmc_module.ModelBuilder({"x": np.arange(4, dtype=float)})
    alpha = builder.normal_prior("alpha", 0.0, 1.0)
    builder.potential("penalty", (alpha * "x").sum())
    with pytest.raises(ValueError, match="potentials"):
        rustmc_module.sample_prior_predictive(builder.build(), n_samples=4)
