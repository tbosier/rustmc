"""Prior simulation and pointwise likelihoods preserve the specified distributions."""
import math

import numpy as np
import pytest

import rustmc as r


@pytest.mark.parametrize("family,expected", [
    ("half_normal", math.sqrt(2/math.pi) * 1e-15),
    ("exponential", 1e-15),
    ("gamma", 2e-15),
])
def test_small_positive_prior_draws_are_not_floored(family, expected):
    m = r.ModelBuilder()
    if family == "half_normal":
        m.half_normal_prior("x", 1e-15)
    elif family == "exponential":
        m.exponential_prior("x", 1e15)
    else:
        m.gamma_prior("x", 2., 1e15)
    x = r.sample_prior_predictive(m.build(), n_samples=30000, seed=110)["x"]
    assert np.isfinite(x).all() and (x > 0).all()
    assert x.mean() == pytest.approx(expected, rel=.025)
    assert (x < 1e-12).all()


def test_gamma_and_beta_prior_draws_retain_near_zero_mass():
    m = r.ModelBuilder()
    m.gamma_prior("g", .01, 1.)
    m.beta_prior("p", .01, .01)
    samples = r.sample_prior_predictive(m.build(), n_samples=50000, seed=111)
    threshold = math.exp(-100.)
    # At this tiny threshold the remaining CDF series terms are negligible.
    expected_gamma = math.exp(-1. - math.lgamma(1.01))
    expected_beta = math.exp(-1. - math.log(.01) - 2*math.lgamma(.01) + math.lgamma(.02))
    assert np.mean(samples["g"] < threshold) == pytest.approx(expected_gamma, abs=.012)
    assert np.mean(samples["p"] < threshold) == pytest.approx(expected_beta, abs=.012)


@pytest.mark.parametrize("sigma", [1e-200, 1e-15, 1., 1e200])
def test_pointwise_normal_likelihood_keeps_actual_scale(sigma):
    m = r.ModelBuilder({"y": np.array([0., .5*sigma])})
    a = m.normal_prior("a", 0., 1.)
    m.normal_likelihood("obs", a*0, sigma, "y")
    fit = m.compile().sample({}, chains=1, draws=4, warmup=5, seed=112, show_progress=False)
    expected = -.5*np.log(2*np.pi) - np.log(sigma) - .5*np.array([0., .5])**2
    np.testing.assert_allclose(fit.log_likelihood()["obs"], np.tile(expected, (1, 4, 1)), atol=1e-12)


def test_lognormal_tiny_observations_are_not_clipped():
    y = np.array([1e-310, 2e-310])
    mu = math.log(1e-310)
    m = r.ModelBuilder({"y": y})
    a = m.normal_prior("a", 0., 1.)
    m.log_normal_likelihood("obs", a*0 + mu, 1., "y")
    compiled = m.compile()
    expected = -.5*np.log(2*np.pi) - np.log(y) - .5*(np.log(y)-mu)**2
    target, gradient = compiled.log_density({}, [0.])
    assert target == pytest.approx(expected.sum() - .5*np.log(2*np.pi), abs=1e-10)
    assert np.isfinite(gradient).all()
    fit = compiled.sample({}, chains=1, draws=4, warmup=5, seed=113, show_progress=False)
    np.testing.assert_allclose(fit.log_likelihood()["obs"], np.tile(expected, (1, 4, 1)), atol=1e-10)


def test_negative_binomial_pointwise_dispersion_is_not_clipped():
    alpha = 1e-15
    m = r.ModelBuilder({"y": np.array([0., 1.])})
    a = m.normal_prior("a", 0., 1.)
    m.negative_binomial_likelihood("obs", a*0, alpha, "y")
    fit = m.compile().sample({}, chains=1, draws=4, warmup=5, seed=114, show_progress=False)
    zero = -alpha*np.log1p(1/alpha)
    one = zero + np.log(alpha) - np.log1p(alpha)
    np.testing.assert_allclose(fit.log_likelihood()["obs"], np.tile([zero, one], (1, 4, 1)), atol=1e-12)


def test_prior_prediction_rejects_unrepresentable_output():
    m = r.ModelBuilder()
    m.log_normal_prior("x", 800., 1.)
    with pytest.raises(ValueError, match="nonfinite.*display transformation"):
        r.sample_prior_predictive(m.build(), n_samples=2)


def _count_model(family, mean=0.):
    m = r.ModelBuilder()
    a = m.normal_prior("a", mean, 1.)
    likelihood = getattr(m, family)
    aux = () if family == "poisson_log_likelihood" else (2.,)
    likelihood("claims", a + m.data("offset"), *aux, "y")
    return m


@pytest.mark.parametrize("family", ["poisson_log_likelihood", "negative_binomial_likelihood"])
def test_a_rate_that_underflows_gives_a_count_of_zero(family):
    """exp(-800) is 0 in floating point, and the count at that rate is 0."""
    data = {"offset": np.zeros(3), "y": np.array([1., 0., 2.])}
    fit = _count_model(family).compile().sample(
        data, chains=1, draws=20, warmup=20, seed=115, show_progress=False)
    future = {"offset": np.array([-800., 0., -745.5])}
    drawn = fit.predict(future)["claims"]
    assert (drawn[..., [0, 2]] == 0).all() and (drawn[..., 1] > 0).any()
    np.testing.assert_array_equal(
        fit.posterior_predictive(data=future)["claims"], drawn.reshape(-1, 3))
    assert (fit.predict(future, expected=True)["claims"][..., 0] == 0).all()
    prior = r.sample_prior_predictive(_count_model(family, -800.).build(), data, n_samples=20)
    assert (prior["claims"] == 0).all()


@pytest.mark.parametrize("offset", [40., 800.])
@pytest.mark.parametrize("family", ["poisson_log_likelihood", "negative_binomial_likelihood"])
def test_a_rate_too_large_to_draw_names_the_likelihood(family, offset):
    data = {"offset": np.zeros(3), "y": np.array([1., 0., 2.])}
    model = _count_model(family)
    fit = model.compile().sample(
        data, chains=1, draws=20, warmup=20, seed=116, show_progress=False)
    message = (r"likelihood 'claims': a Poisson rate of \S+ is too large to draw .*"
               "the prior or the predictor implies a rate that large")
    with pytest.raises(ValueError, match=message):
        fit.predict({"offset": np.array([offset])})
    with pytest.raises(ValueError, match=message):
        r.sample_prior_predictive(model.build(), dict(data, offset=np.full(3, offset)), n_samples=5)


def test_a_poisson_prior_too_large_to_draw_names_the_prior():
    m = r.ModelBuilder({"y": np.zeros(1)})
    m.normal_likelihood("obs", m.poisson_prior("k", 1e17), 1., "y")
    with pytest.raises(ValueError, match="prior 'k': a Poisson rate of 1.000e17 is too large"):
        r.sample_prior_predictive(m.build(), n_samples=3)
