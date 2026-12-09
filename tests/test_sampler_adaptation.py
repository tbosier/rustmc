"""Seeding, initialization and metric adaptation of the graph-model sampler."""

import numpy as np
import pytest
import rustmc as r


def normal_model():
    b = r.ModelBuilder()
    mu = b.normal_prior("mu", 0.0, 3.0)
    b.normal_likelihood("obs", mu, 1.0, "y")
    return b.build()


DATA = {"y": np.array([0.3, -0.2, 0.9, 0.4])}


def chains(fit, name="mu"):
    return fit.get_samples_2d()[name]


def test_adjacent_seeds_do_not_share_chains():
    # Chain c used to be seeded `seed + c`, so seed 42's chain 1 replayed seed
    # 43's chain 0 draw for draw.
    options = dict(chains=4, draws=50, warmup=50, show_progress=False)
    first = chains(r.sample(normal_model(), data=DATA, seed=42, **options))
    second = chains(r.sample(normal_model(), data=DATA, seed=43, **options))
    for a in first:
        for b in second:
            assert not np.array_equal(a, b)
    again = chains(r.sample(normal_model(), data=DATA, seed=42, **options))
    np.testing.assert_array_equal(first, again)


@pytest.mark.parametrize("sampler", ["nuts", "hmc"])
def test_chains_start_apart_without_init(sampler):
    # A one-iteration warmup from a tiny step leaves the first draw within a
    # hair of the starting point, which is uniform on (-2, 2) per chain.
    fit = r.sample(normal_model(), data=DATA, chains=4, draws=1, warmup=1,
                   step_size=1e-9, max_tree_depth=1, num_leapfrog_steps=1,
                   sampler=sampler, seed=7, show_progress=False)
    starts = chains(fit)[:, 0]
    assert np.all(np.abs(starts) < 2.0 + 1e-4)
    gaps = np.abs(starts[:, None] - starts[None, :])[np.triu_indices(4, 1)]
    assert gaps.min() > 1e-3, starts


def test_init_still_overrides_the_random_start():
    fit = r.sample(normal_model(), data=DATA, chains=2, draws=1, warmup=1,
                   step_size=1e-9, max_tree_depth=1, init=[[1.5], [-0.5]],
                   seed=7, show_progress=False)
    np.testing.assert_allclose(chains(fit)[:, 0], [1.5, -0.5], atol=1e-4)


def test_random_starts_avoid_regions_without_density():
    b = r.ModelBuilder()
    x = b.normal_prior("x", 0.0, 1.0)
    b.potential("positive", x.log())
    fit = b.compile().sample({}, chains=4, draws=20, warmup=20, seed=3, show_progress=False)
    assert (fit.get_samples()["x"] > 0).all()


def isotropic_vector_model(n):
    b = r.ModelBuilder()
    beta = b.vector_normal_prior("b", n, 0.0, 1.0)
    b.normal_likelihood("y", beta @ "X", 1.0, "y")
    data = {"X": np.eye(n), "y": np.random.default_rng(0).normal(size=n)}
    return b.build(), data


def leapfrog_steps_per_iteration(fit):
    report = fit.transition_diagnostics()
    return report["total_leapfrog_steps"] / report["total_transitions"]


def test_default_metric_handles_an_isotropic_vector_parameter():
    # A dense metric estimated from a 200-draw window in 100 dimensions is
    # mostly noise: that default took ~140 leapfrog steps per iteration here,
    # against ~10 for n independent scalar parameters.
    model, data = isotropic_vector_model(100)
    fit = r.sample(model, data=data, chains=1, draws=200, warmup=500, seed=1,
                   show_progress=False)
    assert leapfrog_steps_per_iteration(fit) < 40


def correlated_vector_model(n, rho=0.95):
    # Equicorrelated columns give coefficients whose posterior correlation a
    # diagonal metric cannot remove; a dense one whitens it away.
    rng = np.random.default_rng(0)
    shared = rng.normal(size=(300, 1))
    X = np.sqrt(rho) * shared + np.sqrt(1 - rho) * rng.normal(size=(300, n))
    data = {"X": X, "y": X @ np.linspace(-1, 1, n) + rng.normal(size=300)}
    b = r.ModelBuilder()
    beta = b.vector_normal_prior("b", n, 0.0, 1.0)
    b.normal_likelihood("y", beta @ "X", 1.0, "y")
    return b, data


def isotropic_builder(n):
    b = r.ModelBuilder()
    beta = b.vector_normal_prior("b", n, 0.0, 1.0)
    b.normal_likelihood("y", beta @ "X", 1.0, "y")
    return b, {"X": np.eye(n), "y": np.random.default_rng(0).normal(size=n)}


def sampling_paths(builder, data, options, summary=leapfrog_steps_per_iteration):
    """`summary` (by default leapfrog steps per iteration) of each fit, for
    every sampling entry point."""
    model, compiled = builder.build(), builder.compile()

    def steps(fits):
        return [summary(fit) for fit in fits]

    return {
        "sample": lambda metric: steps([r.sample(model, data=data, metric=metric, **options)]),
        "compiled": lambda metric: steps([compiled.sample(data, metric=metric, **options)]),
        "sample_batch": lambda metric: steps(
            compiled.sample_batch([data, data], metric=metric, **options)),
        "batch_sample": lambda metric: steps(
            r.batch_sample([(model, data), (model, data)], metric=metric, **options)),
        "sample_iter": lambda metric: steps(
            item.fit for item in compiled.sample_iter(
                [("a", data), ("b", data)], metric=metric, **options)),
    }


def test_metric_option_is_validated_and_forwarded():
    # Every entry point must pass the option through to warmup. On a
    # correlated target a dense metric needs several times fewer leapfrog
    # steps than a diagonal one, so a dropped "diag" shows up there; the
    # default goes dense on it too, so a dropped "dense" shows up instead on
    # an isotropic target, where the default stays diagonal and an explicit
    # dense metric follows a different trajectory.
    options = dict(chains=1, draws=200, warmup=300, seed=2, show_progress=False)
    builder, data = correlated_vector_model(8)
    for name, run in sampling_paths(builder, data, options).items():
        diag, dense = run("diag"), run("dense")
        assert max(dense) * 2.5 < min(diag), (name, diag, dense)
        # auto goes dense here too, but a window can stay diagonal first:
        # over seeds 10 to 49 on x86-64 it matched dense in every fit (diag at
        # least 3.3 times dearer), while on aarch64 at this seed it cost 18.88
        # leapfrog steps per iteration against 46.96 for diag.
        auto = run("auto")
        assert max(auto) * 2 < min(diag), (name, diag, auto)
    for name, run in sampling_paths(*isotropic_builder(20), options).items():
        assert run("dense") != run("auto"), name
        assert run("diag") == run("auto"), name

    builder, data = correlated_vector_model(8)
    model, compiled = builder.build(), builder.compile()
    for call in (
        lambda: r.sample(model, data=data, metric="unit", **options),
        lambda: compiled.sample(data, metric="unit", **options),
        lambda: compiled.sample_batch([data], metric="bogus", **options),
        lambda: r.batch_sample([(model, data)], metric="bogus", **options),
        lambda: compiled.sample_iter([("a", data)], metric="bogus", **options),
    ):
        with pytest.raises(ValueError, match="metric"):
            call()


def test_gradient_based_metrics_are_forwarded_by_every_entry_point():
    # Each new name must give a trajectory unlike every existing metric's, so
    # neither can be routed to one of them; an option dropped on the way
    # falls back to "auto", which the inequalities catch. They compare fit by
    # fit, so a batch with one fit dropped back fails too. On the
    # equicorrelated target a diagonal metric cannot remove the shared
    # direction and the low-rank correction can, so "low_rank" must also cost
    # well under "diag".
    def differ_in_every_fit(a, b):
        return len(a) == len(b) and all(x != y for x, y in zip(a, b))

    options = dict(chains=1, draws=200, warmup=300, seed=2, show_progress=False)
    builder, data = correlated_vector_model(8)
    for name, run in sampling_paths(builder, data, options).items():
        existing = {metric: run(metric) for metric in ("auto", "diag", "dense")}
        low_rank, fisher = run("low_rank"), run("fisher_diag")
        assert max(low_rank) * 2.5 < min(existing["diag"]), (name, existing, low_rank)
        for metric, steps in existing.items():
            assert differ_in_every_fit(low_rank, steps), (name, metric, low_rank, steps)
            assert differ_in_every_fit(fisher, steps), (name, metric, fisher, steps)
        assert differ_in_every_fit(low_rank, fisher), (name, low_rank, fisher)


def test_gradient_based_metrics_are_forwarded_with_static_hmc():
    # Static HMC takes the same number of steps whatever the metric, so this
    # compares the draws: each new name must give draws unlike every
    # existing metric's at every entry point. The two new names could still
    # be swapped, so this also uses the adapted step size: on this target
    # `low_rank` removes the shared direction, and over the eight fits of
    # the five paths it adapted steps of 0.80 to 0.87 against 0.16 to 0.23
    # for `fisher_diag`. With the two names swapped, each path fails this
    # check. A batch cell holds its fit in `.fit`.
    def summary(fit):
        fit = getattr(fit, "fit", fit)
        draws = np.concatenate([np.ravel(v) for v in fit.get_samples().values()]).tobytes()
        return draws, fit.step_sizes()[0]

    def differ_in_every_fit(a, b):
        return len(a) == len(b) and all(x[0] != y[0] for x, y in zip(a, b))

    options = dict(chains=1, draws=50, warmup=200, seed=2, show_progress=False, sampler="hmc",
                   num_leapfrog_steps=10)
    builder, data = correlated_vector_model(8)
    for name, run in sampling_paths(builder, data, options, summary=summary).items():
        existing = {metric: run(metric) for metric in ("auto", "diag", "dense")}
        low_rank, fisher = run("low_rank"), run("fisher_diag")
        for metric, fits in existing.items():
            assert differ_in_every_fit(low_rank, fits), (name, metric)
            assert differ_in_every_fit(fisher, fits), (name, metric)
        assert differ_in_every_fit(low_rank, fisher), name
        steps = [step for _, step in low_rank], [step for _, step in fisher]
        assert min(steps[0]) > 2 * max(steps[1]), (name, steps)


def conjugate_regression(n=8, rows=300):
    """The correlated regression with its exact Gaussian posterior: known unit
    noise and a N(0, 1) prior give precision X'X + I and mean P^-1 X'y."""
    builder, data = correlated_vector_model(n)
    X, y = data["X"], data["y"]
    precision = X.T @ X + np.eye(n)
    covariance = np.linalg.inv(precision)
    return builder, data, covariance @ (X.T @ y), np.sqrt(np.diag(covariance))


@pytest.mark.parametrize("metric", ["fisher_diag", "low_rank"])
def test_gradient_based_metrics_recover_an_exact_posterior(metric):
    # Each marginal mean and standard deviation, and the correlations between
    # the coefficients, against the closed-form posterior.
    builder, data, mean, sd = conjugate_regression()
    X = data["X"]
    exact = np.linalg.inv(X.T @ X + np.eye(len(mean)))
    exact_correlation = exact / np.outer(sd, sd)
    fit = builder.compile().sample(data, chains=4, draws=1000, warmup=500, seed=11,
                                   metric=metric, show_progress=False)
    rows = [row for row in fit.diagnostics() if row["name"].startswith("b")]
    assert len(rows) == len(mean)
    samples = fit.get_samples()
    columns = []
    for k, row in enumerate(rows):
        draws = np.asarray(samples[row["name"]])
        columns.append(draws.ravel())
        assert row["r_hat"] < 1.01 and row["ess_bulk"] > 400, row
        # The posterior mean within 4.5 MCSE, and the sd within 5%.
        assert abs(row["mean"] - mean[k]) < 4.5 * row["mcse_mean"], (k, row, mean[k])
        assert abs(draws.std() / sd[k] - 1) < 0.05, (k, draws.std(), sd[k])
    # A loose bound: for independent draws a correlation's standard error at
    # these values is under 0.05 with a few hundred draws, but the ESS
    # checked above is per coordinate, and the products behind a correlation
    # can mix more slowly, so this allows twice that.
    error = np.abs(np.corrcoef(columns) - exact_correlation).max()
    assert error < 0.1, (error, np.abs(exact_correlation - np.eye(len(mean))).max())
    assert sum(fit.divergences()) == 0


def test_low_rank_draws_repeat_for_a_seed_and_any_thread_count():
    builder, data = correlated_vector_model(4)
    compiled = builder.compile()
    options = dict(chains=2, draws=50, warmup=100, seed=5, show_progress=False)
    def draws(**extra):
        samples = compiled.sample(data, metric="low_rank", **options, **extra).get_samples()
        return np.stack([samples[f"b[{k}]"] for k in range(4)])

    first = draws()
    np.testing.assert_array_equal(first, draws())
    np.testing.assert_array_equal(first, draws(threads=2))
    other = compiled.sample(data, metric="diag", **options).get_samples()["b[0]"]
    assert np.shape(other) == first[0].shape
    assert not np.array_equal(first[0], other)


@pytest.mark.parametrize("sampler", ["nuts", "hmc"])
def test_low_rank_energies_stay_valid_at_tiny_scales(sampler):
    # Posterior scales of 1e-24 drive the correction's eigenvalues far below
    # 1; clamped too low, the kinetic energy cancelled to below zero and the
    # saved fit refused to load. This checks the stored energies only, not
    # how well the chain mixes: a parameter this small next to one of unit
    # scale can leave the larger one stuck under every metric (see
    # docs/statistical-validation.md).
    b = r.ModelBuilder()
    b.normal_prior("a", 0.0, 1e-24)
    b.normal_prior("c", 0.0, 1e-24)
    fit = b.compile().sample({}, chains=1, draws=200, warmup=500, seed=7, metric="low_rank",
                             sampler=sampler, max_tree_depth=7, show_progress=False,
                             init=[[1e-24, -1e-24]])
    r.FitResult.from_json(fit.to_json())


@pytest.mark.parametrize("metric", ["fisher_diag", "low_rank"])
def test_gradient_based_metrics_are_exact_far_from_the_origin(metric):
    # Near 1e15 positions are 0.125 apart; a running mean of the draws kept
    # there rounded the variance to 3.96 (fisher_diag) and 4.05 (low_rank).
    b = r.ModelBuilder()
    b.normal_prior("x", 1e15, 2.0)
    out = b.compile()._experimental_nuts({}, chains=1, draws=10, warmup=100, seed=1,
                                         metric=metric, init=[[1e15]])
    (block,) = out["chains"][0]["inverse_metric"]
    np.testing.assert_allclose(block["values"], [4.0], rtol=1e-9)


@pytest.mark.parametrize("dim, sd, start, warmup, seed", [
    (50, 1.0, 5.0, 50, 11), (20, 1.0, 100.0, 25, 7), (4, 1.1, 1e8, 24, 112),
    (10, 1.1e-9, None, 24, 13)])
def test_low_rank_adds_no_correction_for_independent_normals(dim, sd, start, warmup, seed):
    # Gradients are minus the draws over sd^2, so after the Fisher scaling
    # the exact correction is the identity for any window. A chain started
    # far out puts nearly all of a window's spread in one direction. The
    # geometric mean taken through b^1/2 a b^1/2 gave eigenvalues of 0.19
    # and 63 in the first two cases; in the last two, where the spread in
    # the other directions is below the rounding of the products, a ridge
    # without a floor gave corrections of 12.6 and 0.079. This checks the
    # installed metric, so an update that gave up on the correction would
    # pass too.
    b = r.ModelBuilder()
    b.vector_normal_prior("x", dim, 0.0, sd)
    init = None if start is None else [[start] * dim]
    out = b.compile()._experimental_nuts({}, chains=1, draws=1, warmup=warmup, seed=seed,
                                         metric="low_rank", init=init)
    (block,) = out["chains"][0]["inverse_metric"]
    assert not block["dense"]
    np.testing.assert_allclose(block["values"], np.full(dim, sd * sd), rtol=1e-9)


@pytest.mark.parametrize("sds, init", [([1.0, 1.0], [[1.0, 1e10]]), ([1.0, 1.1e-10], None)])
def test_low_rank_adds_no_correction_when_one_coordinate_spreads_far_more(sds, init):
    # Independent normals again, but with one coordinate's spread in the
    # window 1e10 times the other's along the axes, in both the draws and
    # the gradients. The geometric mean of two products graded like that is
    # inaccurate. With a floor on each diagonal entry (f55f97f) it installed
    # a correction of 1152 in the first case and a variance of 10.6 for the
    # unit coordinate in the second, at warmup 24; the floor as a multiple
    # of the identity swamps the small coordinate instead. At warmup 24 the
    # second case now gets the exact metric but a step size of 2.48 and
    # diverges on every draw, a short-warmup failure of step adaptation, so
    # this runs a warmup of 50 and checks the draws as well. `fisher_diag`
    # passes the metric check here too, as it computes no correction.
    b = r.ModelBuilder()
    for i, sd in enumerate(sds):
        b.normal_prior(f"x{i}", 0.0, sd)
    out = b.compile()._experimental_nuts({}, chains=1, draws=200, warmup=50, seed=0,
                                         metric="low_rank", init=init)
    (chain,) = out["chains"]
    (block,) = chain["inverse_metric"]
    assert not block["dense"]
    np.testing.assert_allclose(block["values"], np.square(sds), rtol=1e-9)
    sampling = np.asarray(chain["is_warmup"]) == 0
    assert sampling.sum() == 200
    assert np.asarray(chain["divergent"])[sampling].sum() == 0


@pytest.mark.parametrize("start", [2.0, 0.0, 0.25])
def test_low_rank_adapts_a_single_parameter(start):
    # One coordinate has a one-row eigenproblem; the estimate must still
    # reach the exact variance, 4, as the Fisher diagonal does.
    b = r.ModelBuilder()
    b.normal_prior("x", 0.0, 2.0)
    out = b.compile()._experimental_nuts({}, chains=1, draws=10, warmup=100, seed=1,
                                         metric="low_rank", init=[[start]])
    (block,) = out["chains"][0]["inverse_metric"]
    np.testing.assert_allclose(block["values"], [4.0], rtol=1e-9)
