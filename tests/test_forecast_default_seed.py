"""A forecast made without a seed derives it from the fit's own seed.

Before this rule every forecast defaulted to ``seed=43``, so two fits of one
model forecast with the same noise unless the caller passed a seed.
"""
import json

import numpy as np
import pytest

import rustmc as mc

IG = mc.InverseGammaPrior
SMALL = dict(chains=2, draws=20, warmup=20)
STEPS = 5


def series():
    # The values pinned below were generated on unmodified main from this
    # series, with these models and sampler settings.
    rng = np.random.default_rng(0)
    return np.cumsum(rng.normal(size=30)) + 10


def local_level():
    return mc.BayesianLocalLevel(process_variance_prior=IG(2.5, 0.3), observation_variance_prior=IG(2.5, 0.6),
                                 initial_mean=10.0, initial_variance=4.0)


def local_linear_trend():
    return mc.BayesianLocalLinearTrend(
        level_variance_prior=IG(3.0, 0.24), slope_variance_prior=IG(3.0, 0.04),
        observation_variance_prior=IG(3.0, 0.70), initial_level=10.0, initial_slope=0.0,
        initial_level_variance=4.0, initial_slope_variance=1.0, initial_level_slope_covariance=0.0)


def autoregression():
    return mc.BayesianAutoRegression(order=2, prior=mc.NormalInverseGammaPrior(np.zeros(3), np.eye(3) * 0.05, 2.5, 0.2))


def structural_model():
    V, C = mc.VarianceParameter, mc.StructuralComponent
    return mc.StructuralModel([C.level("level", V.inverse_gamma(3.0, 0.1), 10.0, 1.0)], V.inverse_gamma(3, .2))


def fits(seed):
    """One fit of every forecasting model, each as (fit, forecast keyword arguments)."""
    y = series()
    rng = np.random.default_rng(1)
    amounts = np.where(rng.random(30) < 0.4, 0.0, np.exp(rng.normal(size=30)))
    seasonal = mc.BayesianSeasonalLocalLevel(
        period=4, level_variance_prior=IG(3.0, 0.16), seasonal_variance_prior=IG(3.0, 0.08),
        observation_variance_prior=IG(3.0, 0.36), initial_level=10.0, initial_seasonal_effects=[0.0] * 4,
        initial_level_variance=4.0, initial_seasonal_variance=2.0)
    hurdle = mc.BayesianHurdleLogNormal(IG(4.0, 0.03), IG(4.0, 0.3), initial_log_level=0.0, initial_variance=0.2)
    hierarchical = mc.BayesianHierarchicalMean(group_variance_prior=IG(3.0, 2.0),
                                               program_variance_prior=IG(3.0, 2.0),
                                               observation_variance_prior=IG(3.0, 2.0))
    x = np.linspace(0, 1, 30)[:, None]
    prior = mc.GaussianCoefficientPrior([0.0], [[1.0]])
    counts = np.random.default_rng(2).poisson(3.0, size=(1, 30)).astype(float)
    built = {
        "local_level": (local_level().fit(y, seed=seed, **SMALL), {}),
        "seasonal": (seasonal.fit(y, seed=seed, **SMALL), {}),
        "trend": (local_linear_trend().fit(y, seed=seed, **SMALL), {}),
        "ar": (autoregression().fit(y, chains=2, draws=20, seed=seed), {}),
        "hurdle": (hurdle.fit(amounts, seed=seed, **SMALL), {}),
        "hierarchical": (hierarchical.fit([y[:15], y[15:]], [0, 1], seed=seed, **SMALL), {}),
        "regression": (local_level().fit(y, seed=seed, exog=x, coefficient_prior=prior, **SMALL),
                       {"exog": np.ones((STEPS, 1))}),
        "structural": (structural_model().fit(y, seed=seed, **SMALL), {}),
        "dynamic_glm": (mc.BayesianDynamicPoisson().fit(counts, seed=seed, **SMALL), {}),
    }
    assert list(built) == MODELS
    return built


MODELS = ["local_level", "seasonal", "trend", "ar", "hurdle", "hierarchical", "regression", "structural",
          "dynamic_glm"]


def draws(forecast):
    return np.asarray(forecast.observation_samples)


MASK = (1 << 64) - 1


def splitmix64_finalize(value):
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def expected_default(fit_seed):
    """`seeding::default_forecast_seed`, written out independently: chain 0 of
    `fit_seed` in the domain `"FCST_DFT"`."""
    domain = int.from_bytes(b"FCST_DFT", "big")
    return splitmix64_finalize(splitmix64_finalize(splitmix64_finalize(fit_seed) ^ domain))


@pytest.fixture(scope="module")
def fits_7():
    return fits(7)


@pytest.mark.parametrize("name", MODELS)
def test_default_is_deterministic_and_is_the_derived_explicit_seed(fits_7, name):
    fit, kwargs = fits_7[name]
    first = draws(fit.forecast(STEPS, **kwargs))
    np.testing.assert_array_equal(first, draws(fit.forecast(STEPS, **kwargs)))
    derived = fit.default_forecast_seed
    assert derived not in (7, 43)
    np.testing.assert_array_equal(first, draws(fit.forecast(STEPS, seed=derived, **kwargs)))
    assert not np.array_equal(first, draws(fit.forecast(STEPS, seed=43, **kwargs)))


@pytest.fixture(scope="module")
def fits_8():
    return fits(8)


@pytest.mark.parametrize("name", MODELS)
def test_every_model_derives_its_default_from_its_own_fit_seed(fits_7, fits_8, name):
    # Pinned in rust_core/src/seeding.rs as `default_forecast_seed(42)`.
    assert expected_default(42) == 9_390_686_585_675_945_555
    assert fits_7[name][0].default_forecast_seed == expected_default(7)
    assert fits_8[name][0].default_forecast_seed == expected_default(8)


def test_fits_with_one_posterior_but_different_seeds_forecast_with_different_noise():
    # A saved fit records its seed, so editing it changes nothing but the seed:
    # the posterior draws are identical. Under the old fixed default both
    # copies forecast identically; now the noise follows the fit seed.
    for fit, load in [(structural_model().fit(series(), seed=7, **SMALL), mc.StructuralFit.from_json),
                      (mc.BayesianDynamicPoisson().fit([[1.0, 3.0, 2.0, 4.0, 2.0, 5.0]], seed=7, **SMALL),
                       mc.DynamicGLMFit.from_json)]:
        artifact = json.loads(fit.to_json())
        posterior = artifact["posterior"]
        config = posterior.get("config", posterior)
        if "seed" in posterior:
            posterior["seed"] = 8
        else:
            config["seed"] = 8
        other = load(json.dumps(artifact))
        same = load(fit.to_json())
        np.testing.assert_array_equal(draws(same.forecast(STEPS)), draws(fit.forecast(STEPS)))
        assert other.default_forecast_seed != fit.default_forecast_seed
        assert not np.array_equal(draws(other.forecast(STEPS)), draws(fit.forecast(STEPS)))
        np.testing.assert_array_equal(draws(other.forecast(STEPS, seed=5)), draws(fit.forecast(STEPS, seed=5)))


def test_explicit_seeds_reproduce_the_draws_of_0_16_0():
    # Generated on unmodified main (0.16.0) from fits with seed 7:
    # `forecast(5, seed=1234)` and `forecast(5)`, whose seed was then 43. Each
    # entry is the first and last path, and the sum and sum of squares of the
    # whole (chain, draw, step) array. These two models' samplers have not
    # changed since; the other state-space samplers have, and their posterior
    # draws with them.
    y = series()
    pinned = {
        "ar": (autoregression().fit(y, chains=2, draws=20, seed=7), {
            1234: ([5.862853728901711, 4.695736091361868, 5.33824987138083, 6.1512315229692724, 6.8748621624389985],
                   [7.388665322820059, 7.701204870008072, 8.531722540550998, 9.017949487781092, 8.513349172998417],
                   1392.2430583262822, 10310.490496488714),
            43: ([6.892016211437379, 8.165381568399855, 8.459536077298674, 9.247011165760517, 9.294057887922019],
                 [6.7575401171742335, 6.443333863241226, 5.876775202097862, 5.480815958877119, 4.926419452304839],
                 1415.901066059164, 10656.754194058922)}),
        "trend": (local_linear_trend().fit(y, seed=7, **SMALL), {
            1234: ([4.977723416967556, 5.182318574955954, 5.528092349771971, 4.476277617228116, 4.076280156628227],
                   [6.24752304011496, 5.6880094846871865, 4.418592332990955, 3.31334686318245, 4.01638547735882],
                   1154.977645246584, 7249.784248300617),
            43: ([5.241657596302985, 5.311714276429204, 4.718097097159583, 4.166579621175071, 3.834844232853778],
                 [4.797947332636094, 4.306701779656284, 5.1426129321015335, 5.413546285807597, 5.614420202165787],
                 1158.7441075467, 7555.124961420164)}),
    }
    for name, (fit, by_seed) in pinned.items():
        for seed, (first, last, total, squares) in by_seed.items():
            values = draws(fit.forecast(STEPS, seed=seed))
            assert values.shape == (2, 20, STEPS)
            message = f"{name} seed={seed}"
            np.testing.assert_allclose(values[0, 0], first, rtol=1e-9, err_msg=message)
            np.testing.assert_allclose(values[1, -1], last, rtol=1e-9, err_msg=message)
            np.testing.assert_allclose(values.sum(), total, rtol=1e-11, err_msg=message)
            np.testing.assert_allclose((values ** 2).sum(), squares, rtol=1e-11, err_msg=message)


def test_batch_cells_default_to_their_own_fit_and_ignore_threads_and_chunks():
    y = series()
    ids = ["alpha", "beta", "gamma", "delta"]
    data = [y, y + 1.0, y - 1.0, y * 1.1]
    batch = local_level().fit_batch(data, ids, seed=11, **SMALL)
    reference = batch.forecast(STEPS, threads=1, chunk_size=1)
    seeds = {batch[i].default_forecast_seed for i in ids}
    assert len(seeds) == len(ids)
    for threads, chunk_size in [(1, 64), (3, 2), (4, 1)]:
        again = batch.forecast(STEPS, threads=threads, chunk_size=chunk_size)
        for i in ids:
            np.testing.assert_array_equal(draws(again[i]), draws(reference[i]))
    for i, cell in zip(ids, data):
        np.testing.assert_array_equal(draws(reference[i]), draws(batch[i].forecast(STEPS)))
        # A cell is an ordinary fit seeded with its cell fit seed, so the same
        # fit made outside the batch forecasts identically by default.
        single = local_level().fit(cell, seed=mc.forecast_cell_seed(11, i, "fit"), **SMALL)
        assert single.default_forecast_seed == batch[i].default_forecast_seed
        np.testing.assert_array_equal(draws(single.forecast(STEPS)), draws(reference[i]))
    # An explicit batch seed keeps its documented per-cell derivation.
    explicit = batch.forecast(STEPS, seed=43, threads=2, chunk_size=3)
    for i in ids:
        np.testing.assert_array_equal(
            draws(explicit[i]), draws(batch[i].forecast(STEPS, seed=mc.forecast_cell_seed(43, i, "forecast"))))


def test_batch_default_seeds_survive_a_failed_cell():
    y = series()
    batch = local_level().fit_batch([y, [np.inf], y + 1.0], ["a", "bad", "c"], seed=3, errors="collect", **SMALL)
    forecast = batch.forecast(STEPS, errors="collect")
    assert "bad" in forecast.errors
    clean = local_level().fit_batch([y, y + 1.0], ["a", "c"], seed=3, **SMALL).forecast(STEPS)
    for i in ("a", "c"):
        np.testing.assert_array_equal(draws(forecast[i]), draws(clean[i]))


def test_structural_artifacts_record_the_seed_and_old_ones_keep_the_old_default():
    fit = structural_model().fit(series(), seed=7, **SMALL)
    artifact = json.loads(fit.to_json())
    assert (artifact["version"], artifact["posterior"]["seed"]) == (2, 7)
    restored = mc.StructuralFit.from_json(fit.to_json())
    assert restored.default_forecast_seed == fit.default_forecast_seed
    np.testing.assert_array_equal(draws(restored.forecast(STEPS)), draws(fit.forecast(STEPS)))
    # A version 1 artifact, written before the seed was recorded, forecasts
    # without a seed with 43, the 0.16.0 default.
    del artifact["posterior"]["seed"], artifact["posterior"]["states_integrated_out"]
    artifact["version"] = 1
    old = mc.StructuralFit.from_json(json.dumps(artifact))
    assert old.default_forecast_seed == 43
    np.testing.assert_array_equal(draws(old.forecast(STEPS)), draws(fit.forecast(STEPS, seed=43)))
    assert json.loads(old.to_json())["version"] == 1
    artifact["version"] = 2
    with pytest.raises(mc.InferenceError, match="version 2 structural posterior records its fit seed"):
        mc.StructuralFit.from_json(json.dumps(artifact))


def test_dynamic_glm_artifacts_keep_the_default_forecast():
    fit = mc.BayesianDynamicPoisson().fit([[1.0, 3.0, 2.0, 4.0, 2.0, 5.0]], seed=9, **SMALL)
    restored = mc.DynamicGLMFit.from_json(fit.to_json())
    assert restored.default_forecast_seed == fit.default_forecast_seed
    np.testing.assert_array_equal(draws(restored.forecast(STEPS)), draws(fit.forecast(STEPS)))


def test_scenarios_and_sessions_follow_the_fit_seed():
    y = series()
    x = np.linspace(0, 1, 30)[:, None]
    prior = mc.GaussianCoefficientPrior([0.0], [[1.0]])
    fit = local_level().fit(y, seed=5, exog=x, coefficient_prior=prior, **SMALL)
    scenarios = {"low": np.zeros((STEPS, 1)), "high": np.ones((STEPS, 1))}
    first = mc.forecast_scenarios(fit, scenarios)
    again = mc.forecast_scenarios(fit, scenarios)
    session = mc.ForecastSession(local_level(), y, exog=x, fit_kwargs=dict(coefficient_prior=prior, seed=5, **SMALL))
    through_session = mc.forecast_scenarios(session, scenarios)
    for label, design in scenarios.items():
        # Each label draws with the label's cell seed under the fit's default,
        # computed here without asking the fit for it.
        expected = draws(fit.forecast(STEPS, exog=design,
                                      seed=mc.forecast_cell_seed(expected_default(5), label, "forecast")))
        for result in (first, again, through_session):
            np.testing.assert_array_equal(np.asarray(result.forecasts[label].observation_samples), expected)
    np.testing.assert_array_equal(session.forecast(STEPS, exog=scenarios["low"]).observation_samples,
                                  mc.ForecastDraws.from_result(fit.forecast(STEPS, exog=scenarios["low"])).observation_samples)
