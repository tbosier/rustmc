"""Per-fit triage: E-BFMI, fit warnings and batch flagging.

The reference pair is the eight schools model in its centred form (Rubin 1981;
Gelman et al., Bayesian Data Analysis, section 5.5). With the published
standard errors the posterior has a funnel between the group scale and the
school effects that NUTS cannot follow at the shipped target acceptance of
0.8; with standard errors of 1 the data pin every school down and the same
model samples cleanly. The model is written with a potential because the
builder non-centres scalar hierarchies automatically and has no vector one.
"""
import json

import numpy as np
import pytest

import rustmc

SEEDS = [1, 2, 3]
Y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
SIGMA = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])
HAMILTONIAN_ONLY = {"divergences", "e_bfmi", "tree_depth_saturation"}
# Single-fit defaults, written out for the batch API, whose defaults are
# smaller (one chain, 500 draws, tree depth 8).
SHIPPED = dict(chains=4, draws=1000, warmup=500, max_tree_depth=10)


def centred_eight_schools():
    m = rustmc.ModelBuilder()
    mu = m.normal_prior("mu", 0.0, 5.0)
    tau = m.half_normal_prior("tau", 5.0)
    # A flat-in-practice prior; the hierarchy is the potential below.
    theta = m.vector_normal_prior("theta", 8, 0.0, 1000.0)
    school = theta["school"]
    m.potential("theta_prior", (-0.5 * ((school - mu) / tau) ** 2 - tau.log()).sum())
    # y / sigma ~ Normal(theta / sigma, 1) is y ~ Normal(theta, sigma) up to a
    # constant.
    m.normal_likelihood("y", school * "inv_sigma", 1.0, "y_scaled")
    return m.compile()


def schools_data(y, sigma):
    return {"school": np.arange(8.0), "inv_sigma": 1.0 / sigma, "y_scaled": y / sigma}


FUNNEL = schools_data(Y, SIGMA)
INFORMATIVE = schools_data(np.linspace(-15.0, 15.0, 8), np.ones(8))


def codes(warnings, status="fail"):
    return {warning["code"] for warning in warnings if warning["status"] == status}


def assert_messages_state_thresholds(warnings):
    """Each message states its threshold in one of the rule's phrasings; a bare
    number is not enough, since "7 of 1000" contains the 0 of a count check."""
    for warning in warnings:
        t = format(warning["threshold"], "g")
        phrasings = [f"the {t} threshold", f"threshold of {t}", f"fails above {t}",
                     f"fails below {t}", f"the {t} they need", f"at least {t} "]
        assert any(p in warning["message"] for p in phrasings), warning


def assert_summary_prints_the_failures(fit):
    """`summary()` ends with one line per code that `warnings()` reports as a
    failure: the record furthest past its threshold, and how many there are."""
    failed = [w for w in fit.warnings() if w["status"] == "fail"]
    expected = set()
    for code in codes(failed):
        records = [w for w in failed if w["code"] == code]
        worst = max(records, key=lambda w: abs((w["value"] or 0.0) - w["threshold"]))
        count = f" (worst of {len(records)} {code} warnings)" if len(records) > 1 else ""
        expected.add(f"WARNING: {worst['message']}{count}")
    printed = [line for line in fit.summary().splitlines() if line.startswith("WARNING")]
    assert len(printed) == len(expected) and set(printed) == expected


def assert_hamiltonian_checks_unavailable_once(warnings):
    for code in HAMILTONIAN_ONLY:
        records = [w for w in warnings if w["code"] == code]
        assert len(records) == 1, (code, warnings)
        assert records[0]["status"] == "unavailable"
        assert records[0]["value"] is None


def test_e_bfmi_equals_arviz_bfmi_on_the_exported_energies():
    az = pytest.importorskip("arviz")
    compiled = centred_eight_schools()
    for sampler in ["nuts", "hmc"]:
        fit = compiled.sample(FUNNEL, seed=4, sampler=sampler, show_progress=False)
        idata = fit.to_arviz(include_log_likelihood=False)
        stats = getattr(idata.sample_stats, "dataset", idata.sample_stats)
        assert stats["energy"].shape == (4, 1000)
        assert ("tree_depth" in stats) == (sampler == "nuts")
        assert ("reached_max_treedepth" in stats) == (sampler == "nuts")
        if sampler == "nuts":
            reached = stats["reached_max_treedepth"].values
            assert reached.dtype == bool
            assert np.all(stats["tree_depth"].values[reached] == 10)
        ours = [chain["e_bfmi"] for chain in fit.transition_diagnostics()["chains"]]
        # ArviZ 0.x returns an array, 1.x a DataTree with an `energy` variable.
        theirs = az.bfmi(idata)
        theirs = theirs if isinstance(theirs, np.ndarray) else theirs["energy"]
        # Ours subtracts each chain's first energy before squaring and ArviZ's
        # does not, so the two round differently: 1.4e-12 apart, relative, on
        # one chain of one seed.
        np.testing.assert_allclose(ours, np.asarray(theirs), rtol=1e-10, atol=0)


def test_transition_diagnostics_report_e_bfmi_and_saturation():
    fit = centred_eight_schools().sample(INFORMATIVE, seed=1, show_progress=False)
    telemetry = fit.transition_diagnostics()
    assert telemetry["max_tree_depth_limit"] == 10
    assert telemetry["total_tree_depth_saturation"] == sum(
        chain["tree_depth_saturation"] for chain in telemetry["chains"]
    )
    for chain in telemetry["chains"]:
        assert chain["e_bfmi"] > 0.3
        assert 0 <= chain["max_tree_depth_hits"] <= chain["tree_depth_saturation"]
    assert telemetry["total_max_tree_depth_hits"] == sum(
        chain["max_tree_depth_hits"] for chain in telemetry["chains"]
    )
    # A two-doubling limit: every tree here reaches it, and only those that did
    # not turn or diverge in their second doubling ran out of depth.
    shallow = centred_eight_schools().sample(
        INFORMATIVE, seed=1, max_tree_depth=2, show_progress=False
    ).transition_diagnostics()
    assert shallow["total_tree_depth_saturation"] == shallow["total_draw_transitions"]
    assert 0 < shallow["total_max_tree_depth_hits"] < shallow["total_tree_depth_saturation"]
    # One more doubling and most trees still use the last one, but they turn in
    # it: saturation counts them, hits do not (3648 and 0 on x86-64).
    third = centred_eight_schools().sample(
        INFORMATIVE, seed=1, max_tree_depth=3, show_progress=False
    ).transition_diagnostics()
    assert third["total_max_tree_depth_hits"] * 10 < third["total_tree_depth_saturation"]
    hmc = centred_eight_schools().sample(
        INFORMATIVE, seed=1, sampler="hmc", num_leapfrog_steps=10, show_progress=False
    )
    telemetry = hmc.transition_diagnostics()
    assert telemetry["max_tree_depth_limit"] is None
    assert telemetry["total_tree_depth_saturation"] is None
    assert all(chain["tree_depth_saturation"] is None for chain in telemetry["chains"])
    assert telemetry["total_max_tree_depth_hits"] is None
    assert all(chain["max_tree_depth_hits"] is None for chain in telemetry["chains"])


@pytest.mark.parametrize("seed", SEEDS)
def test_centred_eight_schools_is_flagged_and_informative_data_is_not(seed):
    compiled = centred_eight_schools()
    funnel = compiled.sample(FUNNEL, seed=seed, show_progress=False).warnings()
    assert "divergences" in codes(funnel), funnel
    assert_messages_state_thresholds(funnel)
    clean = compiled.sample(INFORMATIVE, seed=seed, show_progress=False).warnings()
    assert clean == []


@pytest.mark.parametrize("seed", SEEDS)
def test_independent_normals_raise_nothing(seed):
    m = rustmc.ModelBuilder({"y": np.zeros(1)})
    z = m.vector_normal_prior("z", 10, 0.0, 1.0)
    # A likelihood that does not involve z leaves its posterior the prior.
    m.normal_likelihood("y", m.normal_prior("c", 0.0, 1.0), 1.0, "y")
    del z
    fit = m.compile().sample({}, seed=seed, show_progress=False)
    assert fit.warnings() == []


def test_summary_prints_every_failed_check_of_a_graph_fit():
    compiled = centred_eight_schools()
    clean = compiled.sample(INFORMATIVE, seed=1, show_progress=False)
    assert "WARNING" not in clean.summary()

    # Nothing but the tree depth is wrong with this fit.
    shallow = compiled.sample(INFORMATIVE, seed=1, max_tree_depth=3, show_progress=False)
    assert codes(shallow.warnings()) == {"tree_depth_saturation"}
    assert_summary_prints_the_failures(shallow)

    # Which checks the funnel fails depends on the seed and the platform: E-BFMI
    # passes at about one seed in ten.
    alone, batched = set(), set()
    for seed in range(1, 11):
        fit = compiled.sample(FUNNEL, seed=seed, show_progress=False)
        assert_summary_prints_the_failures(fit)
        alone |= codes(fit.warnings())
        batch = compiled.sample_batch([FUNNEL], ids=["funnel"], seed=seed, show_progress=False, **SHIPPED)
        assert_summary_prints_the_failures(batch.get("funnel"))
        batched |= codes(batch.get("funnel").warnings())
    assert {"divergences", "e_bfmi", "r_hat"} <= alone & batched


def test_summary_prints_every_failed_check_of_a_forecasting_fit():
    prior = rustmc.InverseGammaPrior(3.0, 0.4)
    ig = rustmc.VarianceParameter.inverse_gamma(3.0, 0.4)
    schedule = dict(chains=2, draws=50, warmup=50, seed=1)
    y = series(1)
    level = rustmc.StructuralComponent.level("level", rustmc.VarianceParameter.fixed(0.1), 0.0, 4.0)
    trend = rustmc.StructuralComponent.trend(
        "trend", ig, ig, initial_mean=[0.0, 0.0], initial_covariance=[[4.0, 0.0], [0.0, 1.0]],
    )
    seasonal = rustmc.BayesianSeasonalLocalLevel(
        period=4, level_variance_prior=prior, seasonal_variance_prior=prior,
        observation_variance_prior=prior,
    )
    fits = {
        "local level": local_level().fit(y, **schedule),
        "trend": local_linear_trend().fit(y, **schedule),
        "trend with exog": local_linear_trend().fit(y, **schedule, **exog_options()),
        "seasonal": seasonal.fit(y, **schedule),
        "structural": structural(trend).fit(y, **schedule),
        "structural, fixed level variance": structural(level).fit(y, **schedule),
        "autoregression": rustmc.BayesianAutoRegression(
            1, rustmc.NormalInverseGammaPrior([0.0, 0.0], np.eye(2), 3.0, 1.0)
        ).fit(y, chains=2, draws=50, seed=1),
        "dynamic GLM": rustmc.BayesianDynamicPoisson(process_sd=0.0, shared_process_sd=0.0).fit(
            [[0.0, 1.0, 2.0, 1.0, 3.0, 2.0]], chains=2, warmup=50, draws=100
        ),
        "runoff": rustmc.DirichletMultinomialRunoff([2, 3], total_shape=4, total_rate=0.2).fit(
            np.array([[3.0, 1.0], [2.0, np.nan]]), [0, 1], 1, draws=400, chains=2, seed=3
        ),
        "hierarchical": rustmc.BayesianHierarchicalMean(
            prior, prior, prior, population_mean_prior=0.0, population_variance_prior=4.0
        ).fit([y[:5], y[5:9], y[9:20]], [0, 0, 1], **schedule),
    }
    for fit in fits.values():
        assert_summary_prints_the_failures(fit)
    assert "(worst of 3 ess_bulk warnings)" in fits["local level"].summary()
    # Quantities the model holds constant have no R-hat, which is no failure.
    for label in ["structural, fixed level variance", "dynamic GLM", "runoff"]:
        assert "unavailable" in constant_records(fits[label]).values(), label


def two_modes():
    """One parameter with equal modes at -6 and 6, six standard deviations out."""
    m = rustmc.ModelBuilder()
    a = m.normal_prior("a", 0.0, 100.0)
    m.potential("modes", ((-(a - 6.0) ** 2 / 2).exp() + (-(a + 6.0) ** 2 / 2).exp()).log())
    return m.compile()


def test_one_chain_is_reported_as_compared_with_no_other():
    compiled = two_modes()
    options = dict(draws=3000, warmup=500, show_progress=False)
    fit = compiled.sample({}, chains=1, seed=1, **options)
    # The chain never saw half of the posterior, and nothing it can measure
    # about itself shows that.
    assert len(set(np.sign(fit.get_samples()["a"]))) == 1
    (warning,) = fit.warnings()
    assert_messages_state_thresholds([warning])
    assert warning.pop("message").startswith("agreement between chains is not checked")
    assert warning == dict(code="single_chain", status="unavailable", parameter=None,
                           chain=None, value=1.0, threshold=2.0)
    assert "single_chain" not in codes(
        compiled.sample({}, chains=2, seed=1, **options).warnings(), "unavailable"
    )

    # An unavailable check flags no cell, or every one-chain batch would be.
    batch = compiled.sample_batch([{}] * 3, ids=["a", "b", "c"], chains=1, seed=1, **options)
    for id in ["a", "b", "c"]:
        assert codes(batch.get(id).warnings(), "unavailable") == {"single_chain"}
    assert batch.flagged() == batch.flagged(ignore=["single_chain"]) == []


def test_one_chain_forecasting_fits_report_it_too():
    schedule = dict(draws=50, warmup=50, seed=1)
    batch = local_level().fit_batch([series(1)], ids=["cell"], chains=1, **schedule)
    for warnings in [local_level().fit(series(1), chains=1, **schedule).warnings(),
                     batch.warnings()["cell"]]:
        assert [w["status"] for w in warnings if w["code"] == "single_chain"] == ["unavailable"]
        r_hat = [w["message"] for w in warnings if w["code"] == "r_hat"]
        assert r_hat and all(m.endswith("the two halves of the only chain do not agree") for m in r_hat)
        assert_messages_state_thresholds(warnings)
    assert batch.flagged(ignore=["r_hat", "ess_bulk", "ess_tail"]) == []
    two = local_level().fit(series(1), chains=2, **schedule).warnings()
    assert all(w["code"] != "single_chain" for w in two)


def test_batch_flagged_returns_exactly_the_injected_bad_cells():
    compiled = centred_eight_schools()
    broken = {"school": np.arange(8.0), "inv_sigma": np.ones(8)}  # no response
    datasets = [INFORMATIVE, FUNNEL, INFORMATIVE, broken, FUNNEL, INFORMATIVE]
    ids = ["clean-1", "funnel-1", "clean-2", "broken", "funnel-2", "clean-3"]
    batch = compiled.sample_batch(
        datasets, ids=ids, seed=11, errors="collect", show_progress=False, **SHIPPED
    )
    assert list(batch.errors) == ["broken"]
    assert batch.flagged() == ["funnel-1", "funnel-2"]
    for id in ["clean-1", "clean-2", "clean-3"]:
        assert batch.get(id).warnings() == []
    # Ignoring every code the funnel cells fail clears them.
    failed = set().union(*(codes(batch.get(id).warnings()) for id in ["funnel-1", "funnel-2"]))
    assert batch.flagged(ignore=sorted(failed)) == []
    assert batch.flagged(ignore=["known_limitation"]) == ["funnel-1", "funnel-2"]


def test_flagged_refuses_an_unknown_code():
    batch = centred_eight_schools().sample_batch(
        [INFORMATIVE], ids=["a"], show_progress=False
    )
    with pytest.raises(ValueError, match='unknown warning code "rhat"'):
        batch.flagged(ignore=["rhat"])


def local_level():
    prior = rustmc.InverseGammaPrior(3.0, 0.4)
    return rustmc.BayesianLocalLevel(
        process_variance_prior=prior, observation_variance_prior=prior
    )


def local_linear_trend():
    return rustmc.BayesianLocalLinearTrend(
        level_variance_prior=rustmc.InverseGammaPrior(3.0, 0.24),
        slope_variance_prior=rustmc.InverseGammaPrior(3.0, 0.04),
        observation_variance_prior=rustmc.InverseGammaPrior(3.0, 0.70),
        initial_level=0.0,
        initial_slope=0.0,
        initial_level_variance=4.0,
        initial_slope_variance=1.0,
    )


def series(seed, n=80):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0.0, 0.3, n)) + rng.normal(0.0, 0.5, n)


def test_gibbs_fits_report_hamiltonian_checks_as_unavailable_never_as_passes():
    fit = local_level().fit(series(0), chains=4, draws=300, warmup=200, seed=3)
    warnings = fit.warnings()
    assert_hamiltonian_checks_unavailable_once(warnings)
    assert_messages_state_thresholds(warnings)
    assert all(warning["status"] in {"fail", "unavailable"} for warning in warnings)


def constant_records(fit):
    return {
        w["parameter"]: w["status"]
        for w in fit.warnings()
        if w["code"] == "diagnostics_unavailable"
    }


def test_collapsed_draws_fail_and_values_the_model_holds_constant_do_not():
    # A level sampled on data near 1e16 with unit-scale variances: its
    # posterior spread is below double precision, so every draw is equal.
    prior = rustmc.InverseGammaPrior(3.0, 0.4)
    collapsed = rustmc.BayesianLocalLevel(
        process_variance_prior=prior, observation_variance_prior=prior,
        initial_mean=1e16, initial_variance=1.0,
    )
    fit = collapsed.fit(np.full(30, 1e16), chains=4, draws=300, warmup=200, seed=1)
    assert constant_records(fit) == {"terminal_level": "fail"}
    assert_messages_state_thresholds(fit.warnings())
    batch = collapsed.fit_batch([np.full(30, 1e16), series(1) + 1e16], ids=["flat", "noisy"],
                                chains=4, draws=300, warmup=200)
    assert "flat" in batch.flagged()

    # A fixed StructuralModel variance is constant by construction.
    ig = rustmc.VarianceParameter.inverse_gamma(3.0, 0.4)
    level = rustmc.StructuralComponent.level("level", rustmc.VarianceParameter.fixed(0.1), 0.0, 4.0)
    model = rustmc.StructuralModel([level], observation_variance=ig)
    fit = model.fit(series(2), chains=2, draws=100, warmup=100, seed=2)
    assert constant_records(fit) == {"level.innovation[0]": "unavailable"}

    # A level whose innovation is fixed at zero keeps its initial variance, so
    # its terminal draws should vary; collapsed near 1e16 they fail.
    fixed_zero = rustmc.VarianceParameter.fixed(0.0)
    static = rustmc.StructuralComponent.level("level", fixed_zero, 1e16, 1.0)
    model = rustmc.StructuralModel([static], observation_variance=rustmc.VarianceParameter.fixed(1.0))
    fit = model.fit(np.full(30, 1e16), chains=2, draws=20, warmup=5, seed=1)
    assert constant_records(fit)["terminal_state[0]"] == "fail", constant_records(fit)

    # A state whose innovation is fixed at zero and whose AR coefficient is 0
    # stays at 0, so its terminal value is constant by construction.
    zero_ar = rustmc.StructuralComponent.ar(
        "ar", [0.0], rustmc.VarianceParameter.fixed(0.0), [0.0], [[1.0]]
    )
    model = rustmc.StructuralModel([zero_ar], observation_variance=rustmc.VarianceParameter.fixed(1.0))
    fit = model.fit(np.zeros(20), chains=4, draws=200, warmup=100, seed=1)
    assert "fail" not in constant_records(fit).values(), constant_records(fit)

    # With both process scales zero the dynamic GLM's states are identically
    # zero; they are not a stuck chain.
    glm = rustmc.BayesianDynamicPoisson(process_sd=0.0, shared_process_sd=0.0)
    fit = glm.fit([[0.0, 1.0, 2.0, 1.0, 3.0, 2.0]], chains=2, warmup=50, draws=100)
    records = constant_records(fit)
    assert records and set(records.values()) == {"unavailable"}, records

    # A closed runoff cohort's ultimate is its known total.
    runoff = rustmc.DirichletMultinomialRunoff([2, 3], total_shape=4, total_rate=0.2)
    fit = runoff.fit(np.array([[3.0, 1.0], [2.0, np.nan]]), [0, 1], 1, draws=400, chains=2, seed=3)
    assert constant_records(fit) == {"ultimate[0]": "unavailable"}


def exog_options(n=80):
    return dict(
        exog=np.linspace(-1.0, 1.0, n)[:, None],
        coefficient_prior=rustmc.GaussianCoefficientPrior([0.0], [[1.0]]),
    )


def test_gibbs_and_conjugate_fits_report_the_unavailable_checks():
    # Local level, local linear trend, each with and without exog (the exog
    # fits are BayesianRegressionFit), seasonal local level, a StructuralModel
    # trend and the conjugate autoregression.
    prior = rustmc.InverseGammaPrior(3.0, 0.4)
    ar = rustmc.BayesianAutoRegression(
        1, rustmc.NormalInverseGammaPrior([0.0, 0.0], np.eye(2), 3.0, 1.0)
    )
    seasonal = rustmc.BayesianSeasonalLocalLevel(
        period=4,
        level_variance_prior=prior,
        seasonal_variance_prior=prior,
        observation_variance_prior=prior,
    )
    structural = rustmc.StructuralModel(
        [rustmc.StructuralComponent.trend(
            "trend",
            rustmc.VarianceParameter.inverse_gamma(3.0, 0.4),
            rustmc.VarianceParameter.inverse_gamma(3.0, 0.04),
            initial_mean=[0.0, 0.0],
            initial_covariance=[[4.0, 0.0], [0.0, 1.0]],
        )],
        observation_variance=rustmc.VarianceParameter.inverse_gamma(3.0, 0.4),
    )
    schedule = dict(chains=2, draws=50, warmup=50, seed=1)
    fits = [
        local_level().fit(series(1), **schedule),
        local_level().fit(series(1), **schedule, **exog_options()),
        local_linear_trend().fit(series(1), **schedule),
        local_linear_trend().fit(series(1), **schedule, **exog_options()),
        seasonal.fit(series(1), **schedule),
        structural.fit(series(1), **schedule),
        ar.fit(series(1), chains=2, draws=50, seed=1),
    ]
    for fit in fits:
        assert_hamiltonian_checks_unavailable_once(fit.warnings())
        assert_messages_state_thresholds(fit.warnings())


def structural(*components):
    return rustmc.StructuralModel(
        list(components),
        observation_variance=rustmc.VarianceParameter.inverse_gamma(3.0, 0.4),
    )


def test_no_state_space_fit_carries_a_known_limitation():
    # Every one of these samplers integrates the states out, so only a failed
    # check may flag a fit. Up to 0.16.0 four of them drew each variance given
    # sampled states, mixed slowly, and marked every fit.
    prior = rustmc.InverseGammaPrior(3.0, 0.4)
    seasonal = rustmc.BayesianSeasonalLocalLevel(
        period=4, level_variance_prior=prior, seasonal_variance_prior=prior,
        observation_variance_prior=prior,
    )
    ig = rustmc.VarianceParameter.inverse_gamma(3.0, 0.4)
    trend = rustmc.StructuralComponent.trend(
        "trend", ig, ig, initial_mean=[0.0, 0.0], initial_covariance=[[4.0, 0.0], [0.0, 1.0]],
    )
    schedule = dict(chains=2, draws=100, warmup=100, seed=4)
    y = series(5)
    fits = {
        "local level": local_level().fit(y, **schedule),
        "local level with exog": local_level().fit(y, **schedule, **exog_options()),
        "trend": local_linear_trend().fit(y, **schedule),
        "trend with exog": local_linear_trend().fit(y, **schedule, **exog_options()),
        "seasonal": seasonal.fit(y, **schedule),
        "seasonal with exog": seasonal.fit(y, **schedule, **exog_options()),
        "structural trend": structural(trend).fit(y, **schedule),
    }
    for label, fit in fits.items():
        assert "known_limitation" not in [w["code"] for w in fit.warnings()], label
        assert_messages_state_thresholds(fit.warnings())


def test_a_structural_fit_saved_before_the_states_were_integrated_out_says_so():
    """Loading cannot improve old draws, so the record and the old name stay."""
    ig, fixed = rustmc.VarianceParameter.inverse_gamma(3.0, 0.4), rustmc.VarianceParameter.fixed(0.1)
    level = rustmc.StructuralComponent.level("level", ig, 0.0, 4.0)
    still = rustmc.StructuralComponent.level("level", fixed, 0.0, 4.0)
    schedule = dict(chains=2, draws=100, warmup=100, seed=4)
    for model, limited, name in [
        (structural(level), True, "gibbs_ffbs_structural"),
        (rustmc.StructuralModel([level], observation_variance=ig, student_df=5.0), True, "gibbs_ffbs_student_t"),
        # Nothing was slow about draws given fixed variances.
        (rustmc.StructuralModel([still], observation_variance=fixed), False, "gibbs_ffbs_structural"),
    ]:
        fit = model.fit(series(5), **schedule)
        artifact = json.loads(fit.to_json())
        # An earlier version did not write this field.
        assert artifact["posterior"].pop("states_integrated_out") is True
        old = rustmc.StructuralFit.from_json(json.dumps(artifact))
        assert old.sampler_stats["sampler"] == name and name in old.summary()
        records = [w for w in old.warnings() if w["code"] == "known_limitation"]
        assert len(records) == limited, records
        if limited:
            assert records[0]["status"] == "fail" and "refit" in records[0]["message"]
        assert ("WARNING: known limitation" in old.summary()) == limited
        assert_summary_prints_the_failures(old)
        assert "known_limitation" not in [w["code"] for w in fit.warnings()]
        # Saving it again keeps what it is.
        again = rustmc.StructuralFit.from_json(old.to_json())
        assert again.sampler_stats["sampler"] == name and again.warnings() == old.warnings()


def test_long_enough_state_space_fits_pass_every_check():
    """The samplers that marked every fit now give fits with nothing to flag."""
    prior = rustmc.InverseGammaPrior(3.0, 0.4)
    seasonal = rustmc.BayesianSeasonalLocalLevel(
        period=4, level_variance_prior=prior, seasonal_variance_prior=prior,
        observation_variance_prior=prior,
    )
    batch = seasonal.fit_batch(
        [series(6), series(7), series(8)],
        ids=["seasonal", "trend with exog", "level with exog"],
        models=[None, local_linear_trend(), local_level()],
        exog=[None] + [np.linspace(-1.0, 1.0, 80)[:, None]] * 2,
        coefficient_priors=[None] + [rustmc.GaussianCoefficientPrior([0.0], [[1.0]])] * 2,
        chains=4,
        draws=2000,
        warmup=500,
        seed=7,
    )
    assert batch.flagged() == [], batch.warnings()
    # The code stays valid, so callers that ignored it keep working.
    assert batch.flagged(ignore=["known_limitation"]) == []


def test_exact_autoregressions_are_clean_and_flagged_lists_exactly_the_failures():
    # Autoregressions are exact independent draws, so their cells are clean.
    ar = rustmc.BayesianAutoRegression(
        1, rustmc.NormalInverseGammaPrior([0.0, 0.0], np.eye(2), 3.0, 1.0)
    )
    ids = ["ar-1", "trend-1", "ar-2", "trend-2"]
    batch = ar.fit_batch(
        [series(seed) for seed in range(4)],
        ids=ids,
        models=[None, local_linear_trend(), None, local_linear_trend()],
        chains=4,
        draws=1000,
        warmup=500,
        seed=7,
    )
    warnings = batch.warnings()
    assert list(warnings) == ids
    for id in ["ar-1", "ar-2"]:
        assert codes(warnings[id]) == set(), warnings[id]
        assert_hamiltonian_checks_unavailable_once(warnings[id])
    for id in ["trend-1", "trend-2"]:
        assert all(w["code"] != "known_limitation" for w in warnings[id]), warnings[id]
    failing = [id for id in ids if any(w["status"] == "fail" for w in warnings[id])]
    assert batch.flagged() == failing
    assert batch.flagged(ignore=["known_limitation"]) == failing
    for cell in warnings.values():
        assert_messages_state_thresholds(cell)


def test_forecast_batch_warnings_mirror_diagnostics_for_failed_cells():
    batch = local_level().fit_batch(
        [series(0), np.array([1.0])],
        ids=["ok", "short"],
        chains=2,
        draws=40,
        warmup=40,
        errors="collect",
    )
    assert batch.warnings()["short"] is None
    assert "short" not in batch.flagged()
    assert "short" in batch.errors
