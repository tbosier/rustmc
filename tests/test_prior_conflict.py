"""The warning for a series that starts far outside the initial state's prior.

Twenty points near 200 are 20 prior standard deviations from the default
initial_mean=0 with initial_variance=100. The exact posterior explains the
jump with a process variance near 1,400, but chains can stay near 0.3. At
about one seed in nine all four do, and R-hat is 1.00 (docs/reference/results.md,
"Initial state far from the data").
"""
import json
import re

import numpy as np
import pytest

import rustmc

IG = rustmc.InverseGammaPrior(3.0, 1.0)
VIG = rustmc.VarianceParameter.inverse_gamma(3.0, 1.0)
SCHEDULE = dict(chains=2, draws=200, warmup=200, seed=1)
Y = np.array([200.0, 201.0] * 10)
X = np.random.default_rng(3).normal(size=(20, 1))


def coefficient(mean=0.0):
    return rustmc.GaussianCoefficientPrior([mean], [[1.0]])


def exog(prior=None):
    return dict(exog=X, coefficient_prior=prior or coefficient())


def level(mean=0.0, variance=100.0):
    return rustmc.BayesianLocalLevel(IG, IG, initial_mean=mean, initial_variance=variance)


def trend(mean=0.0, slope=0.0):
    return rustmc.BayesianLocalLinearTrend(IG, IG, IG, initial_level=mean, initial_slope=slope)


def seasonal(mean=0.0, **kwargs):
    return rustmc.BayesianSeasonalLocalLevel(4, IG, IG, IG, initial_level=mean, **kwargs)


def structural(mean=0.0, df=None):
    component = rustmc.StructuralComponent.level("base", VIG, mean, 100.0)
    week = rustmc.StructuralComponent.seasonal("week", 7.0, 1, VIG, 4.0)
    return rustmc.StructuralModel([week, component], observation_variance=VIG, student_df=df)


def conflicts(fit):
    return [w for w in fit.warnings() if w["code"] == "prior_conflict"]


@pytest.mark.parametrize("model, options, parameter, advice", [
    (level, {}, "initial level", "set initial_mean near 200 or raise initial_variance"),
    (level, exog(), "initial level", "set initial_mean near 200 or raise initial_variance"),
    (trend, {}, "initial level", "set initial_level near 200 or raise initial_level_variance"),
    (trend, exog(), "initial level", "set initial_level near 200 or raise initial_level_variance"),
    (seasonal, {}, "initial level", "set initial_level near 200 or raise initial_level_variance"),
    (seasonal, exog(), "initial level", "set initial_level near 200 or raise initial_level_variance"),
    (lambda mean=0.0: seasonal(mean, observation_noise="ma1"), {}, "initial level",
     "set initial_level near 200 or raise initial_level_variance"),
    (structural, {}, "initial level of component 'base'",
     "set initial_mean near 200 or raise initial_variance"),
    (lambda mean=0.0: structural(mean, df=4.0), {}, "initial level of component 'base'",
     "set initial_mean near 200 or raise initial_variance"),
], ids=["level", "level exog", "trend", "trend exog", "seasonal", "seasonal exog", "seasonal ma1",
        "structural", "structural t"])
def test_a_series_far_from_the_initial_level_fails_and_says_what_to_set(
        model, options, parameter, advice):
    fit = model().fit(Y, **SCHEDULE, **options)
    [record] = conflicts(fit)
    assert (record["status"], record["parameter"]) == ("fail", parameter)
    assert record["value"] > record["threshold"] == 4.0
    message = record["message"]
    assert "first observation is 200" in message
    assert "=0; " in message and "above the 4 threshold" in message
    # The level is estimated, to within the prior's standard deviation of 10.
    said = re.search(r"near (\d+), (\d+) prior standard deviations from", message)
    assert 190 <= int(said[1]) <= 210 and 19 <= int(said[2]) <= 21, message
    assert advice.replace("near 200", f"near {said[1]}") in message, message
    # The advice works.
    assert conflicts(model(float(said[1])).fit(Y, **SCHEDULE, **options)) == []


def test_raising_the_initial_variance_answers_it_too():
    fit = level(variance=200.0**2).fit(Y, **SCHEDULE)
    assert conflicts(fit) == []


def test_it_is_the_only_warning_when_every_chain_misses_the_posterior():
    for seed in range(40):
        fit = level().fit(Y, seed=seed)
        [record] = conflicts(fit)
        if max(d["r_hat"] for d in fit.diagnostics()) < 1.01:
            break
    # The exact posterior mean is 1,446.
    assert fit.get_samples()["process_variance"].mean() < 1.0
    assert [w["code"] for w in fit.warnings() if w["status"] == "fail"] == ["prior_conflict"]
    assert record["message"].startswith(
        "the first observation is 200, and the data put the initial level near 200, 20 prior "
        "standard deviations from initial_mean=0; set initial_mean near 200 or raise "
        "initial_variance.")


def test_the_hurdle_counts_on_the_log_scale():
    amounts = np.where(np.arange(24) % 3 == 0, 0.0, np.exp(20.0 + 0.1 * np.sin(np.arange(24))))
    [record] = conflicts(rustmc.BayesianHurdleLogNormal(IG, IG).fit(amounts, **SCHEDULE))
    assert (record["status"], record["parameter"]) == ("fail", "initial log level")
    assert "log of the first positive amount is 20" in record["message"]
    assert "initial_log_level=0; set initial_log_level near 20" in record["message"]
    near = rustmc.BayesianHurdleLogNormal(IG, IG, initial_log_level=20.0)
    assert conflicts(near.fit(amounts, **SCHEDULE)) == []
    # Without a positive amount there is nothing to disagree with.
    assert conflicts(near.fit(np.zeros(12), **SCHEDULE)) == []


def test_slopes_effects_and_coefficients_are_checked_by_name():
    steep = 60.0 * np.arange(1.0, 21.0)
    [record] = conflicts(trend().fit(steep, **SCHEDULE))
    assert record["parameter"] == "initial slope"
    assert "set initial_slope near 60 or raise initial_slope_variance" in record["message"]
    assert conflicts(trend(slope=60.0).fit(steep, **SCHEDULE)) == []

    y = 30.0 * X[:, 0]
    [record] = conflicts(level().fit(y, **SCHEDULE, **exog()))
    assert record["parameter"] == "coefficient[0]"
    assert "the data put coefficient[0] near" in record["message"]
    assert "coefficient_prior.mean[0]=0; set coefficient_prior.mean[0] near" in record["message"]
    # Its arrays are copies, so an assignment to one would do nothing.
    assert ("or raise coefficient_prior.covariance[0][0], in a new GaussianCoefficientPrior. "
            in record["message"])
    assert conflicts(level().fit(y, **SCHEDULE, **exog(coefficient(30.0)))) == []


def test_following_the_advice_ends_where_a_level_and_a_coefficient_trade_off():
    # The predictor is uncentered and hardly varies: a level of 500 with a
    # coefficient of -40 fits best, but that level alone is far worse than 0.
    x = np.array([10.0, 10.1] * 10)[:, None]
    y = np.array([100.0, 96.0] * 10)
    means = {"initial_mean": 0.0, "coefficient_prior.mean[0]": 0.0}
    for step in range(10):
        fit = level(means["initial_mean"]).fit(
            y, exog=x, coefficient_prior=coefficient(means["coefficient_prior.mean[0]"]),
            **SCHEDULE)
        assert fit.get_samples()["process_variance"].mean() < 1.0, means
        records = conflicts(fit)
        if not records:
            break
        name, value = re.search(r"set (\S+) near (-?\d+) or", records[0]["message"]).groups()
        means[name] = float(value)
    assert records == [] and step > 1, means


def static(parts, y, noise=1.0, **options):
    """The check of a structural model without innovations, whose posterior is known."""
    model = rustmc.StructuralModel(parts, observation_variance=rustmc.VarianceParameter.fixed(noise))
    fit = model.fit(np.asarray(y, dtype=float), chains=1, draws=1, warmup=0, seed=1, **options)
    return json.loads(fit.to_json())["posterior"]["initial_state"], conflicts(fit)


@pytest.mark.parametrize("x, prior, y, noise", [
    ([[-0.5, 1.0], [0.1, 0.0]], [[1.0, 0.9], [0.9, 1.0]], [15.0, 45.0], 1.0),
    # The prior holds the difference of the two to 1.4, and it is 20.
    (np.tile(np.eye(2), (10, 1)), [[100.0, 99.0], [99.0, 100.0]], [10.0, -10.0] * 10, 1.0),
    ([[1.0, -1.0001]], [[1.0, 1.0], [1.0, 1.00000001]], [0.001], 1e-8),
    ([[1.0, 100.0], [1.0, 100.01]], np.eye(2), [0.1, -0.1], 1e-4),
    # Observations that can move a mean by only 1e-12 prior deviations.
    ([[1.0]] * 10, [[1e-26]], [5.0] * 10, 1.0),
], ids=["correlated", "difference", "nearly singular", "nearly collinear", "narrow"])
def test_the_distance_and_the_advice_are_the_least_squares_ones(x, prior, y, noise):
    x, prior, y = np.array(x), np.array(prior), np.array(y)
    covariance = noise * np.eye(len(y)) + x @ prior @ x.T
    weights = np.linalg.solve(covariance, x)
    information = np.sum(weights * x, axis=0)
    move = weights.T @ y / information
    distance = np.abs(move) * np.sqrt(information)
    component = rustmc.StructuralComponent.regression("x", np.zeros(len(prior)), prior)
    check, [record] = static([component], y, noise, exog=x)
    named = check["state"]
    assert distance[named] == pytest.approx(distance.max(), rel=1e-5)
    assert check["distance"] == record["value"] == pytest.approx(distance.max(), rel=1e-5)
    assert check["estimate"] == pytest.approx(move[named], rel=1e-5)
    # Rounding for the message must not turn the advice into the mean it replaces.
    said, sds = re.search(r"near (\S+), (\S+) prior standard", record["message"]).groups()
    assert float(said) == pytest.approx(move[named], rel=0.5)
    assert float(sds) == pytest.approx(abs(move[named]) / prior[named, named] ** 0.5, rel=0.5)


@pytest.mark.parametrize("gap", [2, 20_000])
def test_a_seasonal_state_no_observation_reaches_is_not_blamed(gap):
    # A harmonic's first coordinate is 0 at every other quarter, up to the
    # rounding of cos(pi / 2), which grows with the steps between observations.
    fixed = rustmc.VarianceParameter.fixed(0.0)
    y = np.full(gap + 1, np.nan)
    # The two disagree about the other coordinate, whose best mean stays at 0.
    y[[0, gap]] = -1.0, -1.0 * (-1) ** (gap // 2 + 1)
    parts = [rustmc.StructuralComponent.seasonal("q", 4.0, 1, fixed, 1.0)]
    check, records = static(parts, y, 0.01)
    assert check["distance"] < 1e-6 and records == []


def test_a_small_transition_coefficient_is_not_taken_for_rounding():
    ar = rustmc.StructuralComponent.ar
    fixed = rustmc.VarianceParameter.fixed(0.0)
    checks = [static([ar("a", [1e-13] + [0.0] * k, fixed, np.zeros(k + 1), np.eye(k + 1))],
                     [1.2e-12] + [0.0] * 5, 1e-26)[0] for k in (0, 1)]
    assert [c["distance"] for c in checks] == pytest.approx([1.2 / np.sqrt(0.02)] * 2)


def test_series_from_the_prior_do_not_warn():
    # The rate over 2,000 series per model and prior is in docs/reference/results.md.
    rng = np.random.default_rng(11)
    flagged = 0
    for seed in range(200):
        q, r = 1.0 / rng.gamma(3.0, size=2)
        path = rng.normal(0.0, 10.0) + np.cumsum(rng.normal(0.0, np.sqrt(q), 12))
        y = path + rng.normal(0.0, np.sqrt(r), 12)
        flagged += len(conflicts(level().fit(y, chains=1, draws=4, warmup=0, seed=seed)))
    assert flagged == 0


def test_student_t_noise_explains_an_outlier_at_the_start():
    fixed = rustmc.VarianceParameter.fixed
    base = rustmc.StructuralComponent.level("base", fixed(0.01), 0.0, 1.0)
    y = np.random.default_rng(0).normal(size=40)
    y[0] = 200.0
    for df, found in ((None, ["fail"]), (3.0, [])):
        model = rustmc.StructuralModel([base], observation_variance=fixed(1.0), student_df=df)
        assert [w["status"] for w in conflicts(model.fit(y, **SCHEDULE))] == found


def test_a_longer_refit_clears_what_the_brief_one_gets_wrong():
    # Series from the prior whose brief refit alone is past the threshold.
    prior = rustmc.InverseGammaPrior(0.5, 0.5)
    model = rustmc.BayesianLocalLinearTrend(prior, prior, prior)
    for seed in (35, 861, 1329, 1555, 1904):
        rng = np.random.default_rng(seed)
        level_sd, slope_sd, noise_sd = np.sqrt(0.5 / rng.gamma(0.5, size=3))
        state, slope, y = rng.normal(0.0, 10.0), rng.normal(0.0, 10.0**0.5), []
        for _ in range(6):
            state, slope = state + slope + rng.normal(0.0, level_sd), slope + rng.normal(0.0, slope_sd)
            y.append(state + rng.normal(0.0, noise_sd))
        assert conflicts(model.fit(y, chains=1, draws=4, warmup=0, seed=seed)) == []


def test_a_saved_structural_fit_keeps_its_answer_and_an_old_one_has_none():
    fit = structural().fit(Y, **SCHEDULE)
    [record] = conflicts(fit)
    # All but the first observation, because a saved fit holds none.
    assert "first_observation" not in fit.to_json()
    start = "the first observation is 200, and "
    assert record["message"].startswith(start)
    loaded = rustmc.StructuralFit.from_json(fit.to_json())
    assert conflicts(loaded) == [{**record, "message": record["message"].removeprefix(start)}]
    # No earlier version wrote the field, nor the observations to compute it.
    artifact = json.loads(fit.to_json())
    del artifact["posterior"]["initial_state"]
    [record] = conflicts(rustmc.StructuralFit.from_json(json.dumps(artifact)))
    assert (record["status"], record["parameter"], record["value"]) == ("unavailable", None, None)
    assert "earlier version" in record["message"] and "fails above 4" in record["message"]
    for field, value in (("state", 9), ("distance", -1.0), ("prior_sd", 1.0), ("prior_mean", 9.0)):
        artifact = json.loads(fit.to_json())
        artifact["posterior"]["initial_state"][field] = value
        with pytest.raises(ValueError, match="initial state check"):
            rustmc.StructuralFit.from_json(json.dumps(artifact))
    # Version 1 records no seed or counts, and nothing that wrote it had the check.
    artifact = json.loads(fit.to_json())
    artifact["version"] = 1
    del artifact["posterior"]["seed"], artifact["chains"], artifact["draws"]
    with pytest.raises(ValueError, match="has no initial state check"):
        rustmc.StructuralFit.from_json(json.dumps(artifact))
    del artifact["posterior"]["initial_state"]
    rustmc.StructuralFit.from_json(json.dumps(artifact))


def test_a_batch_flags_the_cell():
    batch = level().fit_batch([Y - 100.0, Y - 200.0], ids=["far", "near"], chains=4, draws=1000, warmup=500)
    assert batch.flagged() == ["far"]
    assert batch.flagged(ignore=["prior_conflict"]) == []


def test_models_without_the_second_mode_do_not_report_it():
    # The dynamic GLM's scales are fixed, so no variance can absorb the jump.
    counts = np.full((1, 20), 1000.0)
    fit = rustmc.BayesianDynamicPoisson().fit(counts, chains=2, draws=100, warmup=100)
    assert conflicts(fit) == []


def test_every_state_is_named_by_the_argument_that_sets_its_prior():
    component = rustmc.StructuralComponent
    base = component.level("base", VIG, 0.0, 100.0)
    time = np.arange(1.0, 29.0)
    x = np.random.default_rng(3).normal(size=(28, 2))
    unit = [[1.0, 0.0], [0.0, 1.0]]
    week = component.seasonal("week", 7.0, 2, VIG, 4.0)
    growth = component.trend("growth", VIG, VIG, [0.0, 0.0], [[100.0, 0.0], [0.0, 1.0]])
    price = component.regression("price", [0.0, 0.0], unit)
    # The transition's -1 beside a 1 is a harmonic's pattern but for the sign.
    short = component.ar("short", [1.5, -1.0, 0.25], VIG, np.zeros(3), np.eye(3))
    cases = [
        ([week, growth], 60.0 * time, {}, "initial slope of component 'growth'",
         "set initial_mean[1] near 60 or raise initial_covariance[1][1]"),
        ([base, price], 30.0 * x[:, 1], dict(exog=x), "initial coefficient 1 of component 'price'",
         "set initial_mean[1] near 30 or raise initial_covariance[1][1]"),
        # The constructor fixes a harmonic's mean, so there is none to set.
        ([base, week], 100.0 * np.sin(4.0 * np.pi * time / 7.0), {},
         "initial harmonic coordinate 3 of component 'week'",
         "from its prior mean 0; raise initial_variance."),
        ([short], [30.0, 25.0, 12.5, 1.25] + 24 * [np.nan], {},
         "initial state 0 of component 'short'", "or raise initial_covariance[0][0]"),
    ]
    fits = [(rustmc.StructuralModel(parts, observation_variance=VIG).fit(y, **SCHEDULE, **options),
             parameter, advice) for parts, y, options, parameter, advice in cases]
    # Effect 1 of the cycle is 60; effect 0, which balances it, has no state.
    fits.append((seasonal().fit(np.tile([-60.0, 60.0, 0.0, 0.0], 5), **SCHEDULE),
                 "initial seasonal effect 1",
                 "set initial_seasonal_effects[1] near 60, with effect 0 making the sum 0, "
                 "or raise initial_seasonal_variance"))
    for fit, parameter, advice in fits:
        [record] = conflicts(fit)
        assert record["parameter"] == parameter
        assert advice in record["message"]
