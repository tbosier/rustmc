import json
from pathlib import Path

import numpy as np
import pytest

import rustmc


APPROXIMATION = "block elliptical slice around a Gaussian approximation of the posterior"
EXACT = "independent draws from a Gaussian posterior"
PRIOR = "block elliptical slice with steps from the prior"


@pytest.mark.parametrize("name, sampler, description", [
    ("BayesianDynamicPoisson", "approximation_elliptical_slice", APPROXIMATION),
    ("BayesianDynamicNegativeBinomial", "approximation_elliptical_slice", APPROXIMATION),
    ("BayesianDynamicHurdleLogNormal",
     "severity independent_gaussian, occurrence approximation_elliptical_slice",
     f"severity {EXACT}; occurrence {APPROXIMATION}"),
    ("BayesianHierarchicalDynamicRegression", "independent_gaussian", EXACT),
])
def test_joint_forecast_protocol_and_artifact(name, sampler, description):
    model = getattr(rustmc, name)(process_sd=.1, shared_process_sd=.05)
    y = [[0., 1., np.nan, 2.], [2., 1., 0., 3.]]
    fit = model.fit(y, chains=2, warmup=30, draws=30, seed=11)
    f = fit.forecast(3, seed=92)
    assert f.observation_samples.shape == (2, 30, 2, 3)
    assert (f.chains, f.draws, f.groups, f.steps) == (2, 30, 2, 3)
    np.testing.assert_allclose(f.mean, f.mean_samples.mean(axis=(0, 1)))
    np.testing.assert_allclose(f.observation_mean, f.observation_samples.mean(axis=(0, 1)))
    np.testing.assert_allclose(f.interval(), np.quantile(f.observation_samples, [.025, .975], axis=(0, 1)))
    assert fit.state_samples().shape == (2, 30, 2, 4)
    np.testing.assert_array_equal(f.aggregate_observation_samples,
                                  f.observation_samples.sum(axis=2))
    assert len(fit.diagnostics()) == len(fit.param_names)
    assert all(x.shape == (60,) for x in fit.get_samples().values())
    assert fit.sampler_stats["fixed_parameters"]["process_sd"] == .1
    restored = rustmc.DynamicGLMFit.from_json(fit.to_json())
    for each in (fit, restored):
        assert each.sampler_stats["sampler"] == sampler
        assert each.sampler_stats["fallback_reason"] is None
        assert f"Sampler: {description}; scales and dispersion fixed" in each.summary()
    np.testing.assert_array_equal(f.observation_samples,
                                  restored.forecast(3, seed=92).observation_samples)
    prior = model.prior_predictive(2, groups=2, draws=10, seed=12)
    assert prior.observation_samples.shape == (1, 10, 2, 2)
    components = 2 if name == "BayesianDynamicHurdleLogNormal" else 1
    with pytest.raises(rustmc.InferenceError, match="invalid component index"):
        fit.state_samples(components)
    if name == "BayesianDynamicHurdleLogNormal":
        assert fit.state_samples(component=1).shape == (2, 30, 2, 4)
        np.testing.assert_allclose(f.mean_samples,
                                  f.occurrence_samples * f.positive_mean_samples)
    else:
        assert f.occurrence_samples is None


@pytest.mark.parametrize("name", [
    "BayesianDynamicPoisson", "BayesianDynamicNegativeBinomial",
    "BayesianDynamicHurdleLogNormal", "BayesianHierarchicalDynamicRegression",
])
@pytest.mark.parametrize("options, features, reason", [
    ({"group_sd": 1e-15}, 0, "no usable approximation"),
    ({}, 1300, "too large to factor an approximation"),
])
def test_a_fit_says_when_and_why_its_steps_came_from_the_prior(name, options, features, reason):
    fit = getattr(rustmc, name)(**options).fit(
        [[2., 1.]], exog=np.zeros((1, 2, features)) if features else None,
        chains=2, warmup=4, draws=4, seed=3)
    for f in (fit, rustmc.DynamicGLMFit.from_json(fit.to_json())):
        assert f.sampler_stats["sampler"] == "block_elliptical_slice"
        assert f.sampler_stats["fallback_reason"] == reason
        assert f"Sampler: {PRIOR} ({reason}); scales and dispersion fixed" in f.summary()


def test_exposure_design_and_missing_validation():
    model = rustmc.BayesianDynamicPoisson()
    fit = model.fit([[0., 1., np.nan]], exog=[[[1.], [2.], [3.]]],
                    exposure=[[0., 1., 1.]], chains=1, warmup=10, draws=20)
    with pytest.raises(ValueError):
        fit.forecast(2)
    with pytest.raises(ValueError):
        fit.forecast(2, exog=[[[1., 2.], [3., 4.]]])
    future = fit.forecast(2, exog=[[[4.], [5.]]], exposure=[[0., 0.]])
    assert np.all(future.observation_samples == 0)
    with pytest.raises(ValueError):
        model.fit([[1.]], exposure=[[0.]])
    with pytest.raises(ValueError):
        rustmc.BayesianDynamicHurdleLogNormal().fit([[0.]], exposure=[[1.]])
    artifact = json.loads(fit.to_json())
    artifact["posterior"]["groups"] = 2
    with pytest.raises(ValueError):
        rustmc.DynamicGLMFit.from_json(json.dumps(artifact))


@pytest.mark.parametrize("name", [
    "BayesianDynamicPoisson", "BayesianDynamicNegativeBinomial",
    "BayesianDynamicHurdleLogNormal", "BayesianHierarchicalDynamicRegression",
])
def test_predictors_and_scales_too_large_to_multiply_are_refused(name):
    model = getattr(rustmc, name)(group_sd=0., process_sd=0.)
    huge = float(np.finfo(float).max)
    match = r"exog is 1.79\d*e308 at group 0, time 0, feature 0.*scale predictors"
    with pytest.raises(ValueError, match=match):
        model.fit([[0.]], exog=[[[huge] * 4]])
    with pytest.raises(ValueError, match=match):
        model.prior_predictive(groups=1, steps=1, exog=[[[huge] * 4]])
    fit = model.fit([[1., 2.]], exog=[[[1., 1.], [2., -1.]]], chains=2, warmup=20, draws=20)
    with pytest.raises(ValueError, match="exog is -1e60 at group 0, time 1, feature 1"):
        fit.forecast(2, exog=[[[1., 1.], [1., -1e60]]])
    with pytest.raises(ValueError, match="coefficient_sd is 1e300"):
        getattr(rustmc, name)(coefficient_sd=1e300).fit([[0.]], exog=[[[1e9] * 4]])


EXPOSED = dict(chains=2, warmup=200, draws=200)


def exposed_panel():
    exposure = np.full((2, 24), 1e4)
    y = np.random.default_rng(5).poisson(exposure * .002).astype(float)
    return rustmc.BayesianDynamicPoisson(initial_mean=-6.), y, exposure


def test_a_fit_with_exposure_needs_it_to_forecast():
    model, y, exposure = exposed_panel()
    future = np.full((2, 3), 1e4)
    fit = model.fit(y, exposure=exposure, seed=1, **EXPOSED)
    for f in (fit, rustmc.DynamicGLMFit.from_json(fit.to_json())):
        with pytest.raises(rustmc.InferenceError, match="fitted with exposure.*pass exposure"):
            f.forecast(3)
        # The true mean count is 1e4 * .002 = 20.
        assert np.all(np.abs(f.forecast(3, exposure=future).observation_mean - 20) < 6)
    # Fitted without exposure, the rate is per step, which is unit exposure.
    plain = model.fit(y, seed=1, **EXPOSED)
    np.testing.assert_array_equal(plain.forecast(3, seed=2).observation_samples,
                                  plain.forecast(3, exposure=np.ones((2, 3)), seed=2).observation_samples)


def test_sessions_scenarios_and_backtests_need_the_exposure_too():
    model, y, exposure = exposed_panel()
    future = np.full((2, 3), 1e4)
    options = dict(seed=1, **EXPOSED)
    session = rustmc.ForecastSession(model, y, exposure=exposure, fit_kwargs=options)
    with pytest.raises(rustmc.InferenceError, match="pass exposure"):
        session.forecast(3)
    assert np.all(np.abs(session.forecast(3, exposure=future).observation_mean - 20) < 6)

    exog = np.zeros((2, 24, 1))
    designs = {"base": np.zeros((2, 3, 1)), "high": np.ones((2, 3, 1))}
    fit = model.fit(y, exog=exog, exposure=exposure, **options)
    session = rustmc.ForecastSession(model, y, exog=exog, exposure=exposure, fit_kwargs=options)
    for fitted in (fit, session):
        with pytest.raises(rustmc.InferenceError, match="pass exposure"):
            rustmc.forecast_scenarios(fitted, designs)
        base = rustmc.forecast_scenarios(fitted, designs, exposure=future).forecasts["base"]
        assert np.all(np.abs(base.observation_mean - 20) < 6)

    # backtest passes the fit its past exposure and the forecast its future one,
    # here five times larger, so the mean count is 100 rather than 20.
    exposure[:, 20:23] = 5e4
    result = rustmc.backtest(model, y, horizon=3, origins=[20], exposure=exposure, fit_kwargs=EXPOSED)
    assert np.all(np.abs(result.folds[0].samples.mean(axis=(0, 1)) - 100) < 30)


def test_a_version_one_artifact_does_not_guess_its_exposure():
    # Saved by 0.16.0; rust_core/tests/dynamic_glm.rs reads the same file.
    saved = (Path(__file__).resolve().parents[1] / "rust_core" / "tests" / "fixtures"
             / "dynamic_glm_v1_exposure.json").read_text()
    fit = rustmc.DynamicGLMFit.from_json(saved)
    with pytest.raises(rustmc.InferenceError, match="does not record.*all ones if it had none"):
        fit.forecast(2)
    assert fit.forecast(2, exposure=[[1e4, 1e4], [5e3, 5e3]]).mean.min() > 1
    assert fit.sampler_stats["sampler"] == "block_elliptical_slice"
    assert fit.sampler_stats["fallback_reason"] == "saved by an earlier version"
    assert f"{PRIOR} (saved by an earlier version)" in fit.summary()
    assert fit.to_json() == saved


def test_single_series_requires_explicit_group_axis():
    with pytest.raises(ValueError, match="y must be two-dimensional"):
        rustmc.BayesianDynamicPoisson().fit([0., 1., 2.])


def test_arviz_export_when_available():
    pytest.importorskip("arviz")
    fit = rustmc.BayesianDynamicPoisson().fit([[0., 1., 2.]], chains=2, warmup=10, draws=20)
    exported = fit.to_arviz()
    assert "posterior" in exported
