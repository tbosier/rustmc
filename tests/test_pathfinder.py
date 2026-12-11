import numpy as np
import pytest
import rustmc as r


X = np.linspace(-1.0, 2.0, 30)
Y = 0.7 * X + np.sin(np.arange(30.0))
DATA = {"x": X, "y": Y}
# beta ~ Normal(0, 1), y ~ Normal(beta x, 1): the posterior is normal with
# precision 1 + sum(x^2) and mean sum(x y) / precision.
PRECISION = 1.0 + X @ X
EXACT_MEAN = (X @ Y) / PRECISION
EXACT_SD = PRECISION ** -0.5


def builder():
    b = r.ModelBuilder()
    beta = b.normal_prior("beta", 0.0, 1.0)
    b.normal_likelihood("obs", beta * "x", 1.0, "y")
    return b


def hierarchical():
    b = r.ModelBuilder()
    mu = b.normal_prior("mu", 0.0, 5.0)
    tau = b.half_normal_prior("tau", 2.0)
    theta = b.normal_prior("theta", mu, tau)
    b.normal_likelihood("obs", theta, 1.0, "y")
    return b.compile()


def test_pathfinder_recovers_a_conjugate_posterior_exactly():
    found = builder().compile().pathfinder(DATA, seed=3)
    assert found.param_names == ["beta"]
    draws = found.get_samples()["beta"]
    assert draws.shape == (1000,) and len(found) == 1000
    # A one-dimensional Gaussian target is matched exactly, so the importance
    # ratios are equal: no k-hat, and nothing to warn about.
    assert found.pareto_k is None and found.pareto_k_tail == "no_tail"
    assert found.warnings() == []
    assert abs(draws.mean() - EXACT_MEAN) < 4 * EXACT_SD / np.sqrt(1000)
    assert abs(draws.std() / EXACT_SD - 1) < 0.1
    np.testing.assert_allclose(found.log_density - found.log_approx_density,
                               (found.log_density - found.log_approx_density)[0])
    assert found.mean()["beta"] == pytest.approx(draws.mean())
    assert found.std()["beta"] == pytest.approx(draws.std(ddof=1))


def test_pathfinder_reports_paths_and_constrained_draws():
    compiled = hierarchical()
    data = {"y": np.array([0.5, 1.5, -0.2, 2.0])}
    found = compiled.pathfinder(data, num_paths=3, draws=400, num_psis_draws=300, seed=5)
    samples = found.get_samples()
    assert set(found.param_names) == set(samples)
    assert {"mu", "tau", "theta"} <= set(samples)
    assert all(v.shape == (300,) for v in samples.values())
    assert (samples["tau"] > 0).all()
    raw = found.get_unconstrained()
    assert raw.shape == (300, len(compiled.param_names))
    assert found.resampled and 0 < found.distinct_draws <= 300
    assert set(found.draw_path) <= {0, 1, 2}
    paths = found.paths()
    assert [p["path"] for p in paths] == [0, 1, 2]
    for path in paths:
        assert path["succeeded"] and path["error"] is None
        assert path["termination"] in {"absolute_objective", "relative_objective",
                                       "absolute_gradient", "relative_gradient",
                                       "parameter", "max_iterations"}
        assert path["iterations"] == len(path["elbo_trace"]) > 0
        assert path["elbo"] == pytest.approx(np.nanmax(path["elbo_trace"]))
        evaluations = path["evaluations"]
        assert evaluations["total"] == (evaluations["optimization"] + evaluations["elbo"]
                                        + evaluations["draws"])
        assert evaluations["draws"] == 400
        assert path["initial_position"].shape == (len(compiled.param_names),)
    assert "3/3 succeeded" in repr(found)


def test_pathfinder_is_seeded_and_thread_count_free():
    compiled = hierarchical()
    data = {"y": np.array([0.5, 1.5, -0.2, 2.0])}
    one = compiled.pathfinder(data, draws=200, num_psis_draws=100, threads=1)
    four = compiled.pathfinder(data, draws=200, num_psis_draws=100, threads=4)
    for name, values in one.get_samples().items():
        np.testing.assert_array_equal(values, four.get_samples()[name])
    assert one.pareto_k == four.pareto_k
    other = compiled.pathfinder(data, draws=200, num_psis_draws=100, seed=43)
    assert not np.array_equal(one.get_unconstrained(), other.get_unconstrained())


def test_pathfinder_warns_when_k_hat_cannot_be_trusted():
    compiled = hierarchical()
    data = {"y": np.array([0.5, 1.5, -0.2, 2.0])}
    # 20 pooled draws give a 4-draw tail, too short to fit.
    few = compiled.pathfinder(data, num_paths=1, draws=20)
    assert few.pareto_k is None and few.pareto_k_tail == "too_short"
    assert not few.resampled  # a single path is not resampled, as in CmdStan
    (warning,) = few.warnings()
    assert warning["code"] == "pareto_k_unavailable" and warning["status"] == "unavailable"
    # The verdict is on the pooled draws: resampling them down to one draw,
    # whose ratios are then trivially equal, must not hide it.
    one = compiled.pathfinder(data, num_paths=2, draws=10, num_psis_draws=1)
    assert one.resampled and len(one) == 1 and one.pareto_k_tail == "too_short"
    assert [w["code"] for w in one.warnings()] == ["pareto_k_unavailable"]
    # A Cauchy target: a normal approximation has far too light tails. k-hat
    # is an estimate too; it was above 0.7 for seeds 1 to 10 (0.74 to 2.49)
    # but 0.65 for seed 42.
    b = r.ModelBuilder()
    b.student_t_prior("x", 1.0, 0.0, 1.0)
    cauchy = b.compile().pathfinder({}, draws=1000, seed=1)
    assert cauchy.pareto_k > cauchy.pareto_k_threshold
    (warning,) = cauchy.warnings()
    assert warning["code"] == "pareto_k" and warning["value"] == cauchy.pareto_k
    assert warning["threshold"] == cauchy.pareto_k_threshold == 0.7


def test_pathfinder_arguments_are_checked():
    compiled = builder().compile()
    with pytest.raises(ValueError, match="num_paths"):
        compiled.pathfinder(DATA, num_paths=0)
    with pytest.raises(ValueError, match="num_elbo_draws"):
        compiled.pathfinder(DATA, num_elbo_draws=0)
    with pytest.raises(ValueError, match="one unconstrained parameter vector per path"):
        compiled.pathfinder(DATA, num_paths=2, init=[[0.0]])
    with pytest.raises(ValueError, match="y"):
        compiled.pathfinder({"x": X})
    started = compiled.pathfinder(DATA, num_paths=2, init=[[-3.0], [3.0]])
    assert [p["initial_position"][0] for p in started.paths()] == [-3.0, 3.0]


def test_draws_outside_the_support_are_left_out_and_reported():
    # x ~ Normal(0, 1) restricted to x > -1: the potential is 0 there and NaN
    # (outside the support) below. One path is not resampled, so its draws
    # below -1 would otherwise be returned and averaged.
    b = r.ModelBuilder()
    x = b.normal_prior("x", 0.0, 1.0)
    b.potential("support", (x + 1.0).log() * 0.0)
    found = b.compile().pathfinder({}, num_paths=1, num_elbo_draws=1, seed=1, init=[[1.0]])
    draws = found.get_samples()["x"]
    assert not found.resampled
    assert (draws > -1.0).all() and 0 < len(found) < 1000
    (warning,) = [w for w in found.warnings() if w["code"] == "draws_outside_support"]
    assert warning["status"] == "dropped" and warning["value"] == 1000 - len(found)
    # The truncated normal's mean is 0.2876 and its sd 0.79.
    assert abs(draws.mean() - 0.2876) < 0.12


def test_a_non_finite_start_fails_only_its_path():
    compiled = builder().compile()
    found = compiled.pathfinder(DATA, num_paths=2, init=[[float("nan")], [0.5]])
    paths = found.paths()
    assert not paths[0]["succeeded"] and "supplied init" in paths[0]["error"]
    assert paths[1]["succeeded"]
    assert [w["code"] for w in found.warnings()] == ["path_failed"]


@pytest.mark.parametrize("entry", ["compiled", "module"])
def test_sampling_can_start_from_pathfinder(entry):
    b = builder()
    options = dict(chains=4, draws=1500, warmup=200, seed=11, show_progress=False)
    if entry == "compiled":
        run = lambda **kw: b.compile().sample(DATA, **options, **kw)  # noqa: E731
    else:
        run = lambda **kw: r.sample(b.build(), DATA, **options, **kw)  # noqa: E731
    fit = run(init="pathfinder")
    (row,) = fit.diagnostics()
    assert row["r_hat"] < 1.01
    assert abs(row["mean"] - EXACT_MEAN) < 4 * row["mcse_mean"]
    assert abs(row["std"] / EXACT_SD - 1) < 0.1
    # Omitting init still means init=None (seeded random starts), which
    # differs from the Pathfinder starts.
    default = run()
    np.testing.assert_array_equal(default.get_samples()["beta"], run(init=None).get_samples()["beta"])
    assert not np.array_equal(default.get_samples()["beta"], fit.get_samples()["beta"])
    with pytest.raises(ValueError, match="pathfinder"):
        run(init="pathfinde")
    with pytest.raises(TypeError, match="argument 'init'"):
        run(init=5)
    # Errors other than TypeError pass through as they did before init
    # accepted strings.
    with pytest.raises(OverflowError):
        run(init=[[10**1000]] * 4)
    # init is converted before the other options are checked, as before.
    with pytest.raises(OverflowError):
        r.sample(b.build(), DATA, chains=4, draws=0, init=[[10**1000]] * 4)

    # A TypeError subclass raised while converting a coordinate keeps its type.
    class Unconvertible(TypeError):
        pass

    class Coordinate:
        def __float__(self):
            raise Unconvertible("no float here")

    with pytest.raises(Unconvertible):
        run(init=[[Coordinate()]] * 4)
    # Tuples and arrays of positions are accepted, as before.
    starts = [[0.1]] * 4
    np.testing.assert_array_equal(
        run(init=tuple(starts)).get_samples()["beta"], run(init=np.array(starts)).get_samples()["beta"]
    )


def test_pathfinder_starts_have_a_finite_gradient():
    # sqrt(sigmoid(2000 x)) has a finite value but a NaN gradient for x well
    # below 0, so some Pathfinder draws can be scored but cannot start a
    # chain. They used to be taken as starts, and the sampler refused them.
    b = r.ModelBuilder()
    x = b.normal_prior("x", 0.0, 1.0)
    b.potential("kink", (x * 2000.0).sigmoid().sqrt() * 1e-8)
    compiled = b.compile()
    for seed in (1, 2, 3):
        fit = compiled.sample(
            {}, chains=4, draws=200, warmup=200, seed=seed, init="pathfinder", show_progress=False
        )
        assert len(fit.get_samples()["x"]) == 800
