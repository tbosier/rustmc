"""Bayesian structural seasonal local-level inference and forecasting."""

import math

import numpy as np
import pytest


def make_model(rmc, level=(3.0, 0.16), seasonal=(3.0, 0.08), observation=(3.0, 0.36)):
    return rmc.BayesianSeasonalLocalLevel(
        period=4,
        level_variance_prior=rmc.InverseGammaPrior(*level),
        seasonal_variance_prior=rmc.InverseGammaPrior(*seasonal),
        observation_variance_prior=rmc.InverseGammaPrior(*observation),
        initial_level=5.0,
        initial_seasonal_effects=[1.0, -0.5, -0.25, -0.25],
        initial_level_variance=4.0,
        initial_seasonal_variance=2.0,
    )


def seasonal_observations(
    seed=123,
    count=40,
    level_variance=0.04,
    seasonal_variance=0.02,
    observation_variance=0.09,
):
    rng = np.random.default_rng(seed)
    state = np.array([5.0, -0.25, -0.25, -0.5])
    values = []
    for _ in range(count):
        next_level = state[0] + rng.normal(0.0, np.sqrt(level_variance))
        next_seasonal = -state[1:].sum() + rng.normal(0.0, np.sqrt(seasonal_variance))
        state[2:] = state[1:-1]
        state[0] = next_level
        state[1] = next_seasonal
        values.append(next_level + next_seasonal + rng.normal(0.0, np.sqrt(observation_variance)))
    return np.asarray(values)


def test_seeded_fit_infers_all_variances_and_handles_missing(rustmc_module):
    observations = seasonal_observations()
    observations[[7, 22]] = np.nan
    model = make_model(rustmc_module)
    first = model.fit(observations, chains=2, draws=60, warmup=40, seed=17)
    second = model.fit(observations, chains=2, draws=60, warmup=40, seed=17)

    assert model.period == 4
    np.testing.assert_allclose(model.initial_seasonal_effects.sum(), 0.0)
    assert first.period == 4
    assert first.chains == 2
    assert first.draws == 60
    assert first.time_count == 40
    assert first.observed_count == 38
    samples = first.get_samples_2d()
    repeated = second.get_samples_2d()
    assert set(samples) == {
        "level_variance",
        "seasonal_variance",
        "observation_variance",
        "level_sd",
        "seasonal_sd",
        "observation_sd",
        "terminal_level",
        "terminal_seasonal",
    }
    for name, values in samples.items():
        assert values.shape == (2, 60)
        assert np.isfinite(values).all()
        np.testing.assert_array_equal(values, repeated[name])
    for component in ("level", "seasonal", "observation"):
        assert np.all(samples[f"{component}_variance"] > 0.0)
        assert np.std(samples[f"{component}_variance"]) > 0.0
        np.testing.assert_allclose(
            samples[f"{component}_sd"] ** 2,
            samples[f"{component}_variance"],
        )


def test_forecast_paths_and_cumulative_intervals_are_drawwise(rustmc_module):
    fit = make_model(rustmc_module).fit(
        seasonal_observations(), chains=2, draws=80, warmup=50, seed=19
    )
    forecast = fit.forecast(steps=8, seed=23)
    repeated = fit.forecast(steps=8, seed=23)

    assert forecast.chains == 2
    assert forecast.draws == 80
    assert forecast.steps == 8
    for name in ("level", "seasonal", "observation"):
        paths = getattr(forecast, f"{name}_samples")
        assert paths.shape == (2, 80, 8)
        np.testing.assert_array_equal(paths, getattr(repeated, f"{name}_samples"))
        np.testing.assert_allclose(
            getattr(forecast, f"{name}_mean"), paths.mean(axis=(0, 1))
        )
    cumulative = forecast.cumulative_observation_samples
    np.testing.assert_array_equal(cumulative, np.cumsum(forecast.observation_samples, axis=2))
    np.testing.assert_allclose(
        forecast.cumulative_observation_mean, cumulative.mean(axis=(0, 1))
    )

    lower, upper = forecast.interval()
    cumulative_lower, cumulative_upper = forecast.cumulative_interval()
    np.testing.assert_allclose(
        lower, np.quantile(forecast.observation_samples, 0.025, axis=(0, 1))
    )
    np.testing.assert_allclose(
        upper, np.quantile(forecast.observation_samples, 0.975, axis=(0, 1))
    )
    np.testing.assert_allclose(
        cumulative_lower, np.quantile(cumulative, 0.025, axis=(0, 1))
    )
    np.testing.assert_allclose(
        cumulative_upper, np.quantile(cumulative, 0.975, axis=(0, 1))
    )
    assert forecast.uncertainty_kind == "parameter_integrated_posterior_predictive"
    assert forecast.interval_kind == "pointwise_equal_tailed"


#: Variances the recovery test generates from, and the single deliberately wrong prior
#: it fits all three with. The earlier version of this test used the model's own
#: priors, InverseGamma(3, 0.16 / 0.08 / 0.36), against truths 0.04 / 0.02 / 0.09 and
#: asserted only ``truth / 2 < median < truth * 2``. An InverseGamma(3, b) has median
#: b / 2.67406, so those priors' medians are 0.0598, 0.0299 and 0.1346 with no data
#: involved at all, against windows of (0.02, 0.08), (0.01, 0.04) and (0.045, 0.18).
#: Every one of them is inside its window, so the test passed against a sampler that
#: discarded the observations and returned prior draws. It tested nothing.
RECOVERY_TRUTHS = {"level_variance": 0.50, "seasonal_variance": 0.20,
                   "observation_variance": 1.00}
#: InverseGamma(3, 0.08): mean 0.04, median 0.0299. That is 17x, 7x and 33x below the
#: three truths, so the likelihood has to do all the work, and a prior-only sampler
#: lands nowhere near the window below.
RECOVERY_PRIOR = (3.0, 0.08)
#: Relative half-width of the accepted window. Across ten generating seeds at this
#: series length the worst observed deviation of the posterior median from the truth
#: was 0.188, so this leaves real headroom; the prior-only medians sit 0.85 to 0.97
#: away, so the window excludes them by a factor of three or more.
RECOVERY_TOLERANCE = 0.30
#: Long enough that the conjugate update's data term (count/2 added to the shape)
#: outweighs the prior shape of 3 by a factor of 250.
RECOVERY_COUNT = 1500


def inverse_gamma_upper_tail(shape, scale, threshold):
    """P(X > threshold) for X ~ InverseGamma(shape=3, scale), in closed form.

    ``X > t`` exactly when ``Gamma(3, 1) < scale / t``, and the Gamma(3, 1) CDF is
    ``1 - e**-g * (1 + g + g**2 / 2)``. Closed form rather than sampled so the negative
    control below is exact and carries no Monte Carlo noise of its own.
    """
    assert shape == 3.0, "closed form is specialised to shape 3"
    g = scale / threshold
    return 1.0 - math.exp(-g) * (1.0 + g + g * g / 2.0)


def test_the_recovery_prior_cannot_by_itself_reach_the_window_recovery_asserts():
    """Negative control for the test below, so the window can never be widened onto it.

    Under InverseGamma(3, 0.08) alone the probability of a single draw even reaching
    the bottom of each accepted window is 0.0017, 0.0204 and 0.0002. The median of 600
    such draws therefore lands inside a window only if a majority clear a threshold at
    most one draw in forty-nine reaches, which is not something that happens by chance.
    Whatever the recovery test below observes, the observations put it there.
    """
    shape, scale = RECOVERY_PRIOR
    tails = {}
    for name, truth in RECOVERY_TRUTHS.items():
        lower = truth * (1.0 - RECOVERY_TOLERANCE)
        tails[name] = inverse_gamma_upper_tail(shape, scale, lower)
        assert tails[name] < 0.05, (name, tails[name])
        # The prior mean is outside the window on the same side, by a wide margin.
        assert scale / (shape - 1.0) < lower
    assert tails["level_variance"] == pytest.approx(0.0017, abs=5e-4)
    assert tails["seasonal_variance"] == pytest.approx(0.0204, abs=5e-4)
    assert tails["observation_variance"] == pytest.approx(0.0002, abs=5e-4)


def test_synthetic_variance_recovery_overrides_a_deliberately_wrong_prior(rustmc_module):
    """The posterior median must be pulled from the prior onto the generating variance.

    Prior-only medians would be 0.0299 for all three parameters against truths of
    0.50, 0.20 and 1.00 - ratios of 0.06, 0.15 and 0.03, every one of them far outside
    the +/-30% window asserted here. See the negative control above for the exact
    prior tail masses.
    """
    model = make_model(
        rustmc_module,
        level=RECOVERY_PRIOR,
        seasonal=RECOVERY_PRIOR,
        observation=RECOVERY_PRIOR,
    )
    fit = model.fit(
        seasonal_observations(seed=321, count=RECOVERY_COUNT, **RECOVERY_TRUTHS),
        chains=2,
        draws=300,
        warmup=200,
        seed=5,
    )
    samples = fit.get_samples_2d()
    for name, truth in RECOVERY_TRUTHS.items():
        posterior_median = float(np.median(samples[name]))
        assert posterior_median == pytest.approx(truth, rel=RECOVERY_TOLERANCE), (
            f"{name}: {posterior_median} is not within "
            f"{RECOVERY_TOLERANCE:.0%} of {truth}"
        )


def test_validation_rejects_insufficient_or_invalid_seasonal_fits(rustmc_module):
    rmc = rustmc_module
    with pytest.raises(ValueError, match="sum to zero"):
        rmc.BayesianSeasonalLocalLevel(
            4,
            rmc.InverseGammaPrior(3.0, 0.16),
            rmc.InverseGammaPrior(3.0, 0.08),
            rmc.InverseGammaPrior(3.0, 0.36),
            initial_seasonal_effects=[1.0, 0.0, 0.0, 0.0],
        )
    model = make_model(rmc)
    for observations in (
        np.zeros(1),
        # Three variances need three finite observations; two used to pass.
        np.array([0.0, np.nan, 0.0, np.nan]),
        np.array([0.0] + [np.nan] * 3),
        np.array([0.0] * 7 + [np.inf]),
    ):
        with pytest.raises(ValueError):
            model.fit(observations, chains=1, draws=2, warmup=1)
    fit = model.fit(np.zeros(8), chains=1, draws=4, warmup=2)
    with pytest.raises(ValueError, match="horizon"):
        fit.forecast(0)
    forecast = fit.forecast(2)
    for level in (0.0, 1.0, -0.1, 1.1, np.nan):
        with pytest.raises(ValueError, match="strictly between"):
            forecast.interval(level)
        with pytest.raises(ValueError, match="strictly between"):
            forecast.cumulative_interval(level)


def ma1_observations(seed=5, count=60, coefficient=0.6, variances=(0.04, 0.01, 0.2)):
    """A period-4 seasonal local level whose errors are eps[t] + coefficient eps[t - 1]."""
    rng = np.random.default_rng(seed)
    sd = np.sqrt(variances)
    level, effects, values = 5.0, [-0.25, -0.25, -0.5], []
    previous = rng.normal(0.0, sd[2])
    for _ in range(count):
        level += rng.normal(0.0, sd[0])
        effect = -sum(effects) + rng.normal(0.0, sd[1])
        effects = [effect] + effects[:-1]
        innovation = rng.normal(0.0, sd[2])
        values.append(level + effect + innovation + coefficient * previous)
        previous = innovation
    return np.asarray(values)


def make_ma1_model(rmc, **options):
    return rmc.BayesianSeasonalLocalLevel(
        period=4,
        level_variance_prior=rmc.InverseGammaPrior(3.0, 0.16),
        seasonal_variance_prior=rmc.InverseGammaPrior(3.0, 0.08),
        observation_variance_prior=rmc.InverseGammaPrior(3.0, 0.36),
        initial_level=5.0,
        initial_seasonal_effects=[1.0, -0.5, -0.25, -0.25],
        initial_level_variance=4.0,
        initial_seasonal_variance=2.0,
        observation_noise="ma1",
        **options,
    )


def test_ma1_noise_options_and_their_errors(rustmc_module):
    rmc = rustmc_module
    default = make_model(rmc)
    assert default.observation_noise == "iid"
    assert default.ma_coefficient_prior is None
    assert "observation_noise" not in repr(default)

    model = make_ma1_model(rmc)
    assert model.observation_noise == "ma1"
    prior = model.ma_coefficient_prior
    assert (prior.alpha, prior.beta) == (2.0, 2.0)
    assert "observation_noise='ma1'" in repr(model)
    custom = make_ma1_model(rmc, ma_coefficient_prior=rmc.ShiftedBetaPrior(3.0, 1.5))
    assert (custom.ma_coefficient_prior.alpha, custom.ma_coefficient_prior.beta) == (3.0, 1.5)

    # Shapes below 1, or above 1e6, put prior mass where a coefficient rounds
    # onto -1 or 1, which the sampler cannot reach.
    for alpha, beta in ((0.0, 2.0), (0.5, 2.0), (2.0, 0.99), (2.0, -1.0), (np.nan, 2.0),
                        (np.inf, 2.0), (1e20, 1.0), (1.0, 2e6)):
        with pytest.raises(ValueError):
            rmc.ShiftedBetaPrior(alpha, beta)
    rmc.ShiftedBetaPrior(1.0, 1.0)
    rmc.ShiftedBetaPrior(1e6, 1.0)
    priors = [rmc.InverseGammaPrior(3.0, 0.16), rmc.InverseGammaPrior(3.0, 0.08),
              rmc.InverseGammaPrior(3.0, 0.36)]
    with pytest.raises(ValueError, match="observation_noise"):
        rmc.BayesianSeasonalLocalLevel(4, *priors, observation_noise="ar1")
    with pytest.raises(ValueError, match="requires observation_noise='ma1'"):
        rmc.BayesianSeasonalLocalLevel(4, *priors, ma_coefficient_prior=rmc.ShiftedBetaPrior(2, 2))
    # A diffuse initial state is accepted.
    rmc.BayesianSeasonalLocalLevel(
        4, *priors, observation_noise="ma1", initial_level_variance=1e15,
        initial_seasonal_variance=1e15).fit(ma1_observations(), chains=1, draws=4, warmup=2)
    # With every observed value isolated by missing ones the data cannot tell
    # the coefficient's sign, so the fit is refused; the default noise fits.
    isolated = ma1_observations()
    isolated[1::2] = np.nan
    with pytest.raises(ValueError, match="neighboring observed values"):
        make_ma1_model(rmc).fit(isolated, chains=1, draws=4, warmup=2)
    make_model(rmc).fit(isolated, chains=1, draws=4, warmup=2)
    # Regression on exog assumes independent errors.
    y = ma1_observations()
    x = np.linspace(-1, 1, y.size)[:, None]
    prior = rmc.GaussianCoefficientPrior([0.0], [[1.0]])
    with pytest.raises(ValueError, match="exog is not supported"):
        model.fit(y, chains=1, draws=4, warmup=2, exog=x, coefficient_prior=prior)
    with pytest.raises(ValueError, match="exog is not supported"):
        model.fit_batch([y, y], ids=["a", "b"], chains=1, draws=4, warmup=2,
                        exog=[x, x], coefficient_priors=[prior, prior])


def test_ma1_fit_reports_the_coefficient_everywhere(rustmc_module):
    rmc = rustmc_module
    y = ma1_observations()
    y[[9, 30]] = np.nan
    model = make_ma1_model(rmc)
    fit = model.fit(y, chains=2, draws=60, warmup=40, seed=17)
    repeated = model.fit(y, chains=2, draws=60, warmup=40, seed=17)
    assert fit.observation_noise == "ma1"
    samples = fit.get_samples_2d()
    assert {"ma_coefficient", "terminal_noise_innovation"} <= set(samples)
    for name, values in samples.items():
        assert values.shape == (2, 60)
        assert np.isfinite(values).all()
        np.testing.assert_array_equal(values, repeated.get_samples_2d()[name])
    assert np.all(np.abs(samples["ma_coefficient"]) < 1.0)
    assert np.std(samples["ma_coefficient"]) > 0.0

    names = [row["name"] for row in fit.diagnostics()]
    assert "ma_coefficient" in names and "terminal_noise_innovation" in names
    summary_rows = {line.split()[0] for line in fit.summary().splitlines() if line.strip()}
    assert {"ma_coefficient", "terminal_noise_innovation"} <= summary_rows
    assert fit.sampler_stats["sampler"] == (
        "Gibbs over variances and MA(1) coefficient with states integrated out (slice steps)")
    assert "square-root Kalman filter" in rmc.BayesianSeasonalLocalLevel.__doc__
    assert not any(w["code"] == "known_limitation" for w in fit.warnings())
    # The independent-noise fit has no such coefficient and its own sampler name.
    iid = make_model(rmc).fit(y, chains=2, draws=60, warmup=40, seed=17)
    assert iid.sampler_stats["sampler"] == (
        "Gibbs over variances with states integrated out (slice steps)")
    assert "ma_coefficient" not in iid.get_samples_2d()


def test_ma1_forecast_carries_the_last_innovation_into_the_first_step(rustmc_module, tmp_path):
    rmc = rustmc_module
    fit = make_ma1_model(rmc).fit(ma1_observations(), chains=2, draws=50, warmup=40, seed=3)
    forecast = fit.forecast(steps=5, seed=8)
    samples = fit.get_samples_2d()
    carried = samples["ma_coefficient"] * samples["terminal_noise_innovation"]
    signal = forecast.level_samples + forecast.seasonal_samples
    np.testing.assert_allclose(forecast.mean_samples[..., 0], signal[..., 0] + carried)
    np.testing.assert_array_equal(forecast.mean_samples[..., 1:], signal[..., 1:])
    np.testing.assert_array_equal(
        forecast.observation_samples, fit.forecast(steps=5, seed=8).observation_samples
    )

    draws = rmc.ForecastDraws.from_result(forecast)
    np.testing.assert_array_equal(draws.mean_samples, forecast.mean_samples)
    path = tmp_path / "ma1.npz"
    draws.save(path)
    loaded = rmc.ForecastDraws.load(path)
    np.testing.assert_array_equal(loaded.observation_samples, forecast.observation_samples)
    np.testing.assert_array_equal(loaded.mean_samples, forecast.mean_samples)


def test_ma1_coefficient_recovers_the_sign_and_size_of_the_correlation(rustmc_module):
    """The exported coefficient must carry the data's sign, not just a magnitude.

    Under the default prior alone the posterior mean is 0 and the 90% interval is
    about (-0.73, 0.73), so neither window below can be reached without the data.
    """
    model = make_ma1_model(rustmc_module)
    for truth, window in ((0.8, (0.5, 0.95)), (-0.6, (-0.85, -0.3))):
        y = ma1_observations(seed=11, count=400, coefficient=truth)
        fit = model.fit(y, chains=2, draws=300, warmup=200, seed=3)
        mean = float(fit.get_samples_2d()["ma_coefficient"].mean())
        assert window[0] < mean < window[1], (truth, mean)


def test_ma1_batch_cells_are_ma1_fits(rustmc_module):
    model = make_ma1_model(rustmc_module)
    series = [ma1_observations(seed=1), ma1_observations(seed=2)]
    batch = model.fit_batch(series, ids=["a", "b"], chains=2, draws=30, warmup=20, seed=4)
    warnings = batch.warnings()
    for cell in ("a", "b"):
        assert batch[cell].observation_noise == "ma1"
        assert "ma_coefficient" in batch[cell].get_samples_2d()
        assert not any(w["code"] == "known_limitation" for w in warnings[cell])

    # The batch size guard charges a chain for its filter's square roots, not
    # for dense smoother buffers over the history. Those would put this weekly
    # cell over the limit although the single fit runs.
    rmc = rustmc_module
    y = np.sin(np.arange(300) * 2 * np.pi / 52)
    weekly = rmc.BayesianSeasonalLocalLevel(52, rmc.InverseGammaPrior(3.0, 0.1),
                                            rmc.InverseGammaPrior(3.0, 0.01),
                                            rmc.InverseGammaPrior(3.0, 0.3),
                                            observation_noise="ma1")
    batch = weekly.fit_batch([y], ids=["weekly"], chains=4, draws=1, warmup=1, seed=1)
    assert batch["weekly"].observation_noise == "ma1"
    # With independent noise too, and with a covariate, up to 0.16.0 refused.
    weekly = rmc.BayesianSeasonalLocalLevel(52, rmc.InverseGammaPrior(3.0, 0.1),
                                            rmc.InverseGammaPrior(3.0, 0.01),
                                            rmc.InverseGammaPrior(3.0, 0.3))
    batch = weekly.fit_batch(
        [y, y], ids=["plain", "exog"], exog=[None, np.ones((300, 1))],
        coefficient_priors=[None, rmc.GaussianCoefficientPrior([0.0], [[1.0]])],
        chains=4, draws=1, warmup=1, seed=1)
    assert list(batch.ids) == ["plain", "exog"] and not batch.errors

    # Nor eight such square roots: at period 900, four chains hold four
    # 902 by 902 factors, 3,254,416 values, and eight per chain would be
    # 26,035,328, over the 25,000,000 limit. The single fit runs, so the
    # one-cell batch must too.
    long = rmc.BayesianSeasonalLocalLevel(900, rmc.InverseGammaPrior(3.0, 0.1),
                                          rmc.InverseGammaPrior(3.0, 0.01),
                                          rmc.InverseGammaPrior(3.0, 0.3),
                                          observation_noise="ma1")
    y = np.array([0.1, -0.2, 0.3])
    long.fit(y, chains=4, draws=1, warmup=1, seed=1)
    batch = long.fit_batch([y], ids=["long"], chains=4, draws=1, warmup=1, seed=1)
    assert batch["long"].observation_noise == "ma1"
    # Nor two: at period 1800 one factor per chain is 12,988,816 values.
    long = rmc.BayesianSeasonalLocalLevel(1800, rmc.InverseGammaPrior(3.0, 0.1),
                                          rmc.InverseGammaPrior(3.0, 0.01),
                                          rmc.InverseGammaPrior(3.0, 0.3),
                                          observation_noise="ma1")
    batch = long.fit_batch([y], ids=["long"], chains=4, draws=1, warmup=0, seed=1)
    assert batch["long"].observation_noise == "ma1"


def test_ma1_fit_converts_to_arviz(rustmc_module):
    pytest.importorskip("arviz")
    fit = make_ma1_model(rustmc_module).fit(ma1_observations(), chains=2, draws=30, warmup=20,
                                            seed=2)
    data = fit.to_arviz()
    assert data.posterior["ma_coefficient"].shape == (2, 30)
    assert data.posterior["terminal_noise_innovation"].shape == (2, 30)
