"""Separately fitted series must not share random numbers because they share a seed.

Every fit defaults to ``seed=42``, and callers often pass one seed for a whole
run. Up to 0.16.0 that gave every series the same stream, so forecasts of
unrelated series moved together: summed over series, their intervals were far too
wide, and differences between series far too narrow.
"""
import json

import numpy as np
import pytest

import rustmc as mc

IG = mc.InverseGammaPrior
SCHEDULE = dict(chains=4, draws=1000, warmup=200, seed=42)
# 4,000 draws that are independent across fits correlate by about 0.016.
LIMIT = 0.1


def walk(k):
    rng = np.random.default_rng(500 + k)
    return 10 * k + np.cumsum(rng.normal(0, 0.3, 60)) + rng.normal(0, 0.6, 60)


def local_level():
    return mc.BayesianLocalLevel(process_variance_prior=IG(3.0, 0.2), observation_variance_prior=IG(3.0, 0.7))


def local_linear_trend():
    return mc.BayesianLocalLinearTrend(
        level_variance_prior=IG(3.0, 0.2), slope_variance_prior=IG(3.0, 0.01),
        observation_variance_prior=IG(3.0, 0.7), initial_level_variance=400.0)


def seasonal(noise="iid"):
    return mc.BayesianSeasonalLocalLevel(
        period=4, level_variance_prior=IG(3.0, 0.2), seasonal_variance_prior=IG(3.0, 0.05),
        observation_variance_prior=IG(3.0, 0.7), observation_noise=noise)


def structural():
    V = mc.VarianceParameter.inverse_gamma
    return mc.StructuralModel([mc.StructuralComponent.level("level", V(3.0, 0.2), 0.0, 400.0)], V(3.0, 0.7))


def autoregression():
    return mc.BayesianAutoRegression(order=1, prior=mc.NormalInverseGammaPrior(np.zeros(2), np.eye(2) * 0.05, 2.5, 0.2))


def hurdle(k):
    rng = np.random.default_rng(700 + k)
    amounts = np.where(rng.random(60) < 0.3, 0.0, np.exp(rng.normal(1.0, 0.5, 60)))
    return mc.BayesianHurdleLogNormal(IG(4.0, 0.03), IG(4.0, 0.3)).fit(amounts, **SCHEDULE)


def hierarchical(k):
    model = mc.BayesianHierarchicalMean(group_variance_prior=IG(3.0, 2.0), program_variance_prior=IG(3.0, 2.0),
                                        observation_variance_prior=IG(3.0, 2.0))
    y = walk(k)
    return model.fit([y[:20], y[20:40], y[40:]], [0, 0, 1], **SCHEDULE)


def dynamic_poisson(k):
    counts = np.random.default_rng(900 + k).poisson(5.0, size=(1, 40)).astype(float)
    return mc.BayesianDynamicPoisson().fit(counts, **SCHEDULE)


def runoff(k):
    """Unknown totals, so the draws are of claims still to come."""
    n = np.nan
    first, second = np.random.default_rng(1100 + k).poisson([60, 30], size=(3, 2)).T.astype(float)
    counts = np.array([[first[0], second[0], 8.0], [first[1], second[1], n], [first[2], n, n]])
    return mc.DirichletMultinomialRunoff([6, 3, 1], total_shape=4, total_rate=0.04).fit(
        counts, [0, 1, 2], 2, chains=4, draws=1000, warmup=200, seed=42)


X = np.linspace(-1, 1, 60)[:, None]
COEFFICIENT = mc.GaussianCoefficientPrior([0.0], [[1.0]])
MODELS = {
    "local level": (lambda k: local_level().fit(walk(k), **SCHEDULE), {}),
    "trend": (lambda k: local_linear_trend().fit(walk(k), **SCHEDULE), {}),
    "seasonal": (lambda k: seasonal().fit(walk(k), **SCHEDULE), {}),
    "seasonal ma1": (lambda k: seasonal("ma1").fit(walk(k), **SCHEDULE), {}),
    "structural": (lambda k: structural().fit(walk(k), **SCHEDULE), {}),
    "ar": (lambda k: autoregression().fit(walk(k), chains=4, draws=1000, seed=42), {}),
    "regression": (lambda k: local_level().fit(walk(k), exog=X, coefficient_prior=COEFFICIENT, **SCHEDULE),
                   {"exog": np.ones((3, 1))}),
    "hurdle": (hurdle, {}),
    "hierarchical": (hierarchical, {}),
    "dynamic glm": (dynamic_poisson, {}),
}


def last_step(forecast):
    """Every draw of the last step, with a panel's first series standing for it."""
    samples = np.asarray(forecast.observation_samples)
    while samples.ndim > 3:
        samples = samples[:, :, 0]
    return samples[..., -1].ravel()


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("seed", [None, 43], ids=["default seed", "one explicit seed"])
def test_forecasts_of_separate_series_are_independent_at_one_seed(name, seed):
    fit, kwargs = MODELS[name]
    a, b = (last_step(fit(k).forecast(3, seed=seed, **kwargs)) for k in (1, 2))
    correlation = np.corrcoef(a, b)[0, 1]
    assert abs(correlation) < LIMIT, correlation


def graph_fit(k):
    rng = np.random.default_rng(1300 + k)
    x = np.linspace(-1, 1, 60)
    builder = mc.ModelBuilder(data={"x": x, "y": k + x + rng.normal(size=60)})
    a, b = builder.normal_prior("a", 0.0, 10.0), builder.normal_prior("b", 0.0, 10.0)
    builder.normal_likelihood("obs", a + b * "x", builder.half_normal_prior("s", 2.0), "y")
    return mc.sample(builder.build(), chains=2, draws=1000, warmup=300, seed=42, show_progress=False)


def test_graph_model_predictions_of_separate_fits_are_independent_at_one_seed():
    fits = [graph_fit(k) for k in (1, 2)]
    new = {"x": np.zeros(1)}
    for predict in (lambda f: f.predict(new)["obs"], lambda f: f.posterior_predictive(data=new)["obs"],
                    lambda f: f.predict(new, seed=5)["obs"]):
        a, b = (np.asarray(predict(f)).ravel() for f in fits)
        assert abs(np.corrcoef(a, b)[0, 1]) < LIMIT
    # One fit at one seed keeps its noise across inputs, so scenarios compare
    # draw by draw: the same draw at x = 0 and x = 1 differs by its slope.
    at_zero, at_one = (np.asarray(fits[0].predict({"x": np.full(1, v)})["obs"]).ravel() for v in (0.0, 1.0))
    np.testing.assert_allclose(at_one - at_zero, fits[0].get_samples()["b"], atol=1e-9)


def normal_mean(data):
    """`m ~ N(0, 1)`, `y ~ N(m, 1)`: the posterior's shape depends only on the number of values."""
    builder = mc.ModelBuilder(data=data)
    builder.normal_likelihood("obs", builder.normal_prior("m", 0.0, 1.0), 1.0, "y")
    return builder


# One draw from each of 2,000 chains, so that the draws are independent of each other.
ONE_DRAW = dict(chains=2000, draws=1, warmup=1, show_progress=False)
GRAPH_FITS = {
    # With tiny steps a draw stays next to its chain's starting point.
    "starting points": lambda model, data: model.sample(data, step_size=1e-9, **ONE_DRAW),
    "nuts": lambda model, data: model.sample(data, step_size=0.3, **ONE_DRAW),
    "hmc": lambda model, data: model.sample(data, step_size=0.3, sampler="hmc", **ONE_DRAW),
    "pathfinder starts": lambda model, data: model.sample(data, init="pathfinder", step_size=1e-9, **ONE_DRAW),
    "pathfinder": lambda model, data: model.pathfinder(data, num_psis_draws=4000),
    "batch cell": lambda model, data: model.sample_batch([data], ids=["a"], step_size=0.3, **ONE_DRAW).get("a"),
}


def draws_of(fit):
    return np.asarray(fit.get_samples()["m"]).ravel()


@pytest.mark.parametrize("method", GRAPH_FITS)
def test_posterior_draws_of_separate_graph_fits_are_independent_at_one_seed(method):
    model = normal_mean({"y": np.zeros(2)}).compile()
    a, b = (draws_of(GRAPH_FITS[method](model, {"y": np.array(y)})) for y in ([1.0, 2.0], [3.0, 4.0]))
    assert abs(np.corrcoef(a, b)[0, 1]) < LIMIT


def test_every_way_to_fit_a_graph_model_draws_the_same_at_one_seed():
    data = {"y": np.array([1.0, 2.0])}
    spec, model = normal_mean(data).build(), normal_mean(data).compile()
    size = dict(chains=2, draws=50, warmup=50)
    kwargs = dict(size, show_progress=False)
    expected = draws_of(mc.sample(spec, seed=9, max_tree_depth=8, **kwargs))
    others = {
        "compiled": model.sample(data, seed=9, max_tree_depth=8, **kwargs),
        "bound": model.sample(model.bind(data), seed=9, max_tree_depth=8, **kwargs),
        "experimental hook": model._experimental_nuts(data, seed=9, max_tree_depth=8, **size)["fit"],
        "batch_sample": mc.batch_sample([(spec, data)], seed=9, **kwargs)[0],
        "sample_batch": model.sample_batch([data], seed=9, seed_policy="position_v0", **kwargs)[0],
    }
    for name, fit in others.items():
        np.testing.assert_array_equal(draws_of(fit), expected, err_msg=name)
    # By default a cell's seed also depends on its ID.
    cell_seed = mc.forecast_cell_seed(9, "a")
    expected = draws_of(model.sample(data, seed=cell_seed, max_tree_depth=8, **kwargs))
    np.testing.assert_array_equal(draws_of(model.sample_batch([data], ids=["a"], seed=9, **kwargs)[0]), expected)
    with model.sample_iter([("a", data)], seed=9, **kwargs) as stream:
        np.testing.assert_array_equal(draws_of(next(iter(stream)).fit), expected)


def test_a_graph_fit_is_keyed_to_its_observations_and_not_its_predictors():
    def start(x, y):
        builder = mc.ModelBuilder(data={"x": np.array(x), "y": np.array(y)})
        builder.normal_likelihood("obs", builder.normal_prior("m", 0.0, 1.0) * "x", 1.0, "y")
        return draws_of(mc.sample(builder.build(), step_size=1e-9, seed=42, **ONE_DRAW))

    first = start([1.0, 1.0], [1.0, 2.0])
    np.testing.assert_allclose(start([1.0, -3.0], [1.0, 2.0]), first, atol=1e-4)
    assert abs(np.corrcoef(start([1.0, 1.0], [1.0, 2.5]), first)[0, 1]) < LIMIT


def test_a_graph_model_without_a_likelihood_is_keyed_to_all_its_data():
    # The same posteriors as `normal_mean`, but the data enter through a potential, which
    # does not say which of them were observed.
    def fit(y):
        builder = mc.ModelBuilder(data={"y": np.array(y)})
        builder.potential("likelihood", (-0.5 * (builder.normal_prior("m", 0.0, 1.0) - builder.data("y")) ** 2).sum())
        return draws_of(builder.compile().pathfinder({"y": np.array(y)}, num_psis_draws=4000))

    assert abs(np.corrcoef(fit([1.0, 2.0]), fit([3.0, 4.0]))[0, 1]) < LIMIT

    # Matrices count too. These two give one posterior, so draws at one key would be equal.
    def matrix_fit(x):
        builder = mc.ModelBuilder()
        mean = builder.vector_normal_prior("m", 1, 0.0, 1.0) @ "X"
        builder.potential("likelihood", (-0.5 * mean ** 2).sum())
        fit = builder.compile().pathfinder({"X": np.array(x)}, num_psis_draws=4000)
        return np.asarray(fit.get_samples()["m[0]"]).ravel()

    assert abs(np.corrcoef(matrix_fit([[1.0], [2.0]]), matrix_fit([[1.0], [-2.0]]))[0, 1]) < LIMIT


def test_every_response_counts_and_so_does_how_they_are_split():
    def fit(first, second):
        builder = mc.ModelBuilder(dims={"z": "other"})
        m = builder.normal_prior("m", 0.0, 1.0)
        for key in ("y", "z"):
            builder.normal_likelihood(key + "_obs", m, 1.0, key)
        data = {"y": np.array(first), "z": np.array(second)}
        return draws_of(builder.compile().pathfinder(data, num_psis_draws=4000))

    first = fit([1.0], [2.0, 3.0])
    for other in (fit([1.0], [4.0, 5.0]), fit([1.0, 2.0], [3.0])):
        assert abs(np.corrcoef(first, other)[0, 1]) < LIMIT


def test_prior_predictive_draws_of_graph_models_share_their_noise():
    # As for the other priors, their stream does not depend on the data.
    a, b = (mc.sample_prior_predictive(normal_mean({"y": np.array(y)}).build(), seed=5)["m"]
            for y in ([1.0, 2.0], [3.0, 4.0]))
    np.testing.assert_array_equal(a, b)


def test_a_fit_forecasts_with_the_same_noise_whatever_the_future_inputs():
    fit = MODELS["regression"][0](1)
    low, high = (fit.forecast(3, exog=np.full((3, 1), v), seed=9).observation_samples for v in (0.0, 1.0))
    effect = np.asarray(high) - np.asarray(low)
    np.testing.assert_allclose(effect[..., 0], effect[..., 2], atol=1e-9)


def test_naive_forecasts_of_separate_series_are_independent_at_one_seed():
    # Multiples of 1/1024 and 32 residuals, so that centering is exact.
    first, second = (np.round(walk(k)[:33] * 1024) / 1024 for k in (1, 2))
    a, b = (mc.naive_forecast(y, 3, draws=4000)[..., -1].ravel() for y in (first, second))
    # Shared resampling positions show as correlation only between series with like
    # residuals. The second twin has the same centered residuals as the first series.
    for twin in (first + 1e-3 * np.arange(33) ** 1.5, first + 0.5 * np.arange(33)):
        c = mc.naive_forecast(twin, 3, draws=4000)[..., -1].ravel()
        assert abs(np.corrcoef(a, c)[0, 1]) < LIMIT
    assert abs(np.corrcoef(a, b)[0, 1]) < LIMIT


def test_a_naive_forecast_ignores_how_zero_and_missing_are_written():
    y = np.array([0.0, 1.0, np.nan, 0.0, 2.0, 0.0, 3.0])
    other = np.where(y == 0, -0.0, np.where(np.isnan(y), -np.nan, y)).astype(">f8")
    np.testing.assert_array_equal(mc.naive_forecast(y, 3), mc.naive_forecast(other, 3))


def test_predictions_do_not_share_noise_when_every_draw_saturates():
    # The logistic of 40 or more is exactly 1, so only the sampler's positions
    # tell these two posteriors apart. They are written into a saved fit because
    # where a sampler lands depends on the platform's rounding.
    builder = mc.ModelBuilder(data={"y": np.array([0.5])})
    builder.normal_likelihood("obs", builder.beta_prior("p", 1.0, 1.0), 1.0, "y")
    saved = json.loads(mc.sample(builder.build(), draws=1000, chains=4, show_progress=False).to_json())
    for transition in sum(saved["posterior"]["transitions"], []):
        transition["energy"] = 100.0  # Loading refuses less than the potential energy there.

    def saturated(start):
        posterior = saved["posterior"]
        posterior["samples"] = np.ones((4, 1000, 1)).tolist()
        posterior["unconstrained_samples"] = (start + np.arange(4000.0).reshape(4, 1000, 1) / 4000).tolist()
        fit = mc.FitResult.from_json(json.dumps(saved))
        assert (fit.get_samples_2d()["p"] == 1).all()
        return np.asarray(fit.predict()["obs"]).ravel()

    np.testing.assert_array_equal(saturated(40.0), saturated(40.0))
    assert abs(np.corrcoef(saturated(40.0), saturated(41.0))[0, 1]) < LIMIT


def test_one_set_of_values_split_into_other_programs_is_other_data():
    model = mc.BayesianHierarchicalMean(group_variance_prior=IG(3.0, 2.0), program_variance_prior=IG(3.0, 2.0),
                                        observation_variance_prior=IG(3.0, 2.0))
    base, *others = (model.fit(series, groups, **SCHEDULE).get_samples_2d()["population_mean"].ravel()
                     for series, groups in (([[1.0], [2.0, 3.0]], [0, 0]), ([[1.0, 2.0], [3.0]], [0, 0]),
                                            ([[1.0], [2.0, 3.0]], [0, 1])))
    for other in others:
        assert abs(np.corrcoef(base, other)[0, 1]) < LIMIT


def test_prior_simulations_at_one_seed_share_their_noise():
    # A prior has no data. Two of them compared at one seed should differ by
    # their priors, not by simulation noise.
    V = mc.VarianceParameter.inverse_gamma

    def simulated(level):
        model = mc.StructuralModel([mc.StructuralComponent.level("level", V(3.0, 0.2), level, 4.0)], V(3.0, 0.7))
        return np.asarray(model.prior_predict(3, draws=200, seed=5).observation_samples)

    np.testing.assert_allclose(simulated(2.0) - simulated(0.0), 2.0, atol=1e-9)


def test_runoff_draws_of_separate_triangles_are_independent_at_one_seed():
    a, b = (np.asarray(runoff(k).ultimate_samples) for k in (1, 2))
    a, b = (s.reshape(-1, s.shape[-1])[:, -1].astype(float) for s in (a, b))
    assert abs(np.corrcoef(a, b)[0, 1]) < LIMIT


@pytest.mark.parametrize("name", MODELS)
def test_posterior_draws_of_separate_series_are_independent_at_one_seed(name):
    fit, _ = MODELS[name]
    a, b = (fit(k) for k in (1, 2))
    ess = [d["ess_bulk"] for f in (a, b) for d in f.diagnostics()]
    # Correlated draws are worth fewer, so chance correlations are larger.
    limit = 5 / np.sqrt(min(v for v in ess if np.isfinite(v)))
    if name == "dynamic glm" and limit > 0.2:
        pytest.skip("the chains mix too slowly for their correlation to mean anything")
    assert limit < 0.2
    a, b = (f.get_samples_2d() for f in (a, b))
    compared = 0
    for parameter in a:
        x, y = (np.asarray(s[parameter]) for s in (a, b))
        x, y = (s.reshape(s.shape[0] * s.shape[1], -1)[:, 0] for s in (x, y))
        if x.std() > 0 and y.std() > 0:
            compared += 1
            assert abs(np.corrcoef(x, y)[0, 1]) < limit, parameter
    assert compared
