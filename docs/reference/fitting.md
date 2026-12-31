# Fitting

These calls sample or approximate the posterior of a [graph model](building-models.md).
The forecasting models have their own `fit()` methods: see
[forecasting models](forecasting-models.md), [structural models](structural-models.md) and
[counts and amounts](counts-and-amounts.md). The limits under
[sampling schedule](#limits-on-the-sampling-schedule) hold for both.

## Sample one model

### `sample`

```py
rmc.sample(
    model_spec, data=None, chains=4, draws=1000, warmup=500, seed=42, threads=0,
    step_size=0.0, target_accept=0.8, sampler="nuts", max_tree_depth=10,
    num_leapfrog_steps=15, show_progress=True, init=None, metric="auto",
)
```

Returns a [`FitResult`](results.md#fitresult).

- `model_spec`: a [`ModelSpec`](building-models.md#modelspec) from `ModelBuilder.build()`.
- `data`: `None` when the builder has bound every key the model reads, or a dict of arrays
  that adds to those or replaces them.
- `chains`, `draws`, `warmup`: chains, draws kept for each chain, and warmup iterations
  before them. Each must be at least 1.
- `seed`: an integer from 0 to 2**64 - 1.

Notes:

- `sampler` may be `"nuts"` or `"hmc"`.
- `init` supplies starting positions. With `None`, each chain starts at its own random
  point, uniform on (-2, 2) in unconstrained coordinates, as Stan does. A start whose
  log density or gradient is not finite is redrawn; if none of 100 draws works, the
  origin is tried, and failing that `sample()` asks for `init`. A list (or tuple, or
  2-D array) gives one unconstrained vector per chain. `init="pathfinder"` starts each chain at a draw of
  a [Pathfinder](#compiledmodelpathfinder) run on the same data, with the default
  Pathfinder settings and this call's `seed` and `threads`. `CompiledModel.sample()`
  accepts the same values.
- Chain `c` draws from a stream derived from `seed`, the observations and `c` through
  separate mixing rounds, so neither neighbouring seeds nor any fixed offset of the seed
  reproduce another fit's chains, and fits of different observations at one seed get
  unrelated draws (see [forecast seeds](forecasting-workflow.md#forecast-seeds)).
- `metric` sets how warmup adapts the metric of vector parameters. `"diag"` is Stan's
  default diagonal metric. `"dense"` estimates a full covariance for each vector
  parameter of at most 512 elements, shrinking its correlations when a window has
  fewer than two draws per element. `"auto"` (the default) stays diagonal unless a
  dense estimate from each half of a warmup window leaves the other half's draws
  better conditioned than a diagonal estimate does, on average over the two halves:
  by any amount in the early windows and at least twice as well in the last one,
  whose metric the draws are sampled with, and the whole-window dense metric that
  would be installed also conditions each half better than the whole-window diagonal
  one. That suits strongly correlated regression coefficients. Each half must hold more draws than
  the vector has elements, so at the default `warmup=500`, whose last window has
  200 draws, vectors of 100 or more elements stay diagonal; use a longer warmup or
  `"dense"` for a large, strongly correlated vector. Scalar parameters are always
  diagonal.
- Warmup uses a windowed schedule, Stan's from 500 iterations: an initial buffer of
  `min(75, 15%)` of warmup, doubling metric windows from 25 draws (fewer when warmup
  is below about 170), and a terminal
  buffer of `min(50, 10%)` but at least 25 iterations. A window whose successor could
  not fit at twice its size is stretched to the terminal buffer, so no window after
  the first is shorter than 25 draws. Below 41 warmup iterations only the step size
  adapts.
- `threads=0` uses Rayon defaults. No call that takes `threads` accepts more than 4,096.
- `max_tree_depth` applies to NUTS.
- `num_leapfrog_steps` applies to HMC.
- `step_size=0.0` means auto-tune.
- `target_accept` controls dual-averaging during warmup and must be between 0 and 1.

An argument out of range raises `ValueError`, as does data the model refuses.

### `sample_prior_predictive`

```py
rmc.sample_prior_predictive(model_spec, data=None, n_samples=500, seed=42)
```

Returns `dict[str, np.ndarray]` containing:

- one 1-D array per parameter with `n_samples` prior draws
- one 2-D array per likelihood with shape `(n_samples, n_obs)`
- one array per declared `deterministic()`: 1-D when the expression is scalar, and
  `(n_samples, n)` when it is vector-valued

For automatically non-centered scalar hierarchical normals, the returned parameter draws use
the logical parameter name, not the hidden raw latent.

A `potential()` term is a bare log-density with no generator behind it, so a model
declaring one cannot be simulated forward. This call raises `ValueError` for such a
model. Bernoulli and Poisson priors, by contrast, are supported here and only here.

- `model_spec`: a [`ModelSpec`](building-models.md#modelspec).
- `data`: as for [`sample`](#sample). Every key the model reads is needed, the observed one
  included.
- `n_samples`: the number of prior draws, at least 1.

A vector parameter `v` gives one 1-D array for each element, under `v[0]`, `v[1]` and so
on. The draws are independent, from the prior alone: the observed values play no part. A
missing key or an `n_samples` of 0 raises `ValueError`.

## Fit many models or datasets

### `batch_sample`

```py
rmc.batch_sample(
    models, chains=1, draws=500, warmup=300, seed=42, sampler="nuts", step_size=0.0,
    target_accept=0.8, max_tree_depth=8, num_leapfrog_steps=15, show_progress=True,
    metric="auto",
)
```

Returns a list of `BatchResult`, one per model.

Unlike the original throughput-only path, batch sampling now supports multiple chains per
model and both NUTS and fixed-trajectory HMC. Use `chains > 1` when reliability matters more
than absolute batch throughput.

- `models`: a list of `(ModelSpec, dict)` pairs, which need not share a structure. Any
  other element raises `TypeError`.
- The rest are as for [`sample`](#sample), but the defaults are one chain, 500 draws and
  300 warmup iterations.

Model `i` is fitted with the seed `seed + (i << 32)`. The first model that fails raises
`ValueError` for the whole batch. To fit one structure to many datasets, with IDs and with
errors collected, use [`CompiledModel.sample_batch()`](building-models.md#compiledmodel).
See [`BatchResult`](results.md#batchresult) for what each element holds.

### `sample_iter`

```py
rmc.sample_iter(compiled, datasets, **kwargs)
```

Fits a stream of datasets a chunk at a time and returns a [`BatchStream`](#batchstream), so
memory does not grow with the number of datasets. `compiled.sample_iter(datasets,
**options)` is the same call. The guide is [streaming batches](../streaming-batches.md).

- `compiled`: a [`CompiledModel`](building-models.md#compiledmodel).
- `datasets`: an iterable of `(id, data)` pairs with unique, nonempty string IDs. It is read
  as the stream is consumed.
- Keyword arguments are those of `BatchStream` and the sampling options of
  `CompiledModel.sample_batch()`, except `ids` and `seed_policy`, which the stream sets.
  `init` is a dict from ID to starting positions, or a callable `init(id, data)`.

Options are checked when the stream is created: `ValueError` for a value out of range or
an option the stream sets itself, `TypeError` for an unknown one. A duplicate ID, or an
element that is not a pair, raises `ValueError` when the stream reaches it.

### `BatchStream`

```py
rmc.BatchStream(
    compiled, datasets, *, chunk_size=16, retention="full", shared=None,
    completed_ids=(), parameters=None, **sampling,
)

BatchStream.close()
```

The iterator `sample_iter()` returns. It yields one [`BatchItem`](#batchitem) per dataset,
in the order given, leaving out the IDs in `completed_ids`.

- `chunk_size`: datasets read and fitted together, at least 1.
- `retention`: `"full"` keeps each fit in its item. `"summary"` keeps the diagnostics and
  drops the draws.
- `shared`: a dict of arrays that every dataset uses.
- `completed_ids`: an iterable of IDs to skip.
- `parameters`: with `retention="summary"`, the names whose diagnostics to keep; `None`
  keeps all. An unknown name raises `ValueError` when the first item is read.

`errors="collect"` puts a dataset's failure in its item. The default, `"raise"`, raises it.
`close()` releases the current chunk and closes the input iterator; a `with` block does the
same on exit.

### `BatchItem`

```py
rmc.BatchItem(id, fit=None, diagnostics=(), error=None, warnings=())
```

What a stream yields for one dataset.

| Member | Description |
|--------|-------------|
| `id` | The dataset's ID |
| `fit` | A [`FitResult`](results.md#fitresult), or `None` for a failed dataset or with `retention="summary"` |
| `diagnostics` | Tuple of dicts, as `FitResult.diagnostics()` returns them; empty for a failed dataset |
| `warnings` | Tuple of dicts, as [`FitResult.warnings()`](results.md#fit-warnings-and-batch-triage) returns them; empty for a failed dataset too, where no check was made |
| `error` | `None`, or the message of the failure |

## Approximate the posterior with Pathfinder

### `CompiledModel.pathfinder()`

Returns a `PathfinderResult`: draws from a normal approximation to the posterior,
found without sampling, and the diagnostics that say whether to trust them. Use it
for a quick first look at a model, or for chain starts (`init="pathfinder"`). It is
not a replacement for `sample()`: on the models below it is accurate for some and far
off for others. Every far-off unimodal case measured below got a warning, from a k-hat
above the threshold or, in one case, from a k-hat that could not be estimated. But
k-hat only sees how each draw compares with the approximation that produced it. It
cannot flag a mode that no path found, nor wrong mass between modes that different
paths found (see below).

Pathfinder (Zhang, Carpenter, Gelman and Vehtari, JMLR 2022) runs L-BFGS on the
negative log density from `num_paths` random starts. At each L-BFGS iterate it forms
a normal approximation from the optimizer's inverse Hessian estimate, estimates the
approximation's evidence lower bound (ELBO) from `num_elbo_draws` draws, and keeps the
iterate with the highest estimate. Each path then draws `draws` points from its chosen
approximation. With `psis_resample=True` the pooled draws are resampled, with
replacement, by Pareto-smoothed importance weights to `num_psis_draws` draws. As in
CmdStan, `num_paths=1` returns the single path's `draws` without resampling. Without
resampling, draws outside the support (log density `-inf`, weight zero) are left out,
so fewer than `draws` can be returned; `warnings()` says how many. The other draws are
returned unweighted, as draws from the approximation. Draws with a tiny but finite
weight count fully, so where the approximation is much wider than the target the
returned draws are off with no warning; resampling (more than one path, and
`psis_resample=True`) weighs them. A draw's weight is
`p / q`, the log density against the approximation's. The gradient is computed with
the density, at the cost of a gradient evaluation per draw, but a draw counts where the
density is finite even if its gradient is not. Paths run in
parallel and the result for a seed does not depend on `threads`, provided the model's
own log density does not. When the model raises an error on several paths, the lowest
path's error is the one raised.

The arguments and defaults follow CmdStan's `pathfinder` arguments, with `draws` for
CmdStan's `num_draws`; CmdStan's `calculate_lp` and `save_single_paths` have no
counterpart. `history_size` is the
number of L-BFGS correction pairs kept; the approximation's low-rank part has rank at
most twice that. `init` gives one unconstrained start per path; a start where the log
density or its gradient is not finite (a NaN in it, say) fails only its own path. The
tolerances are
L-BFGS stopping rules, checked in Stan's order: the change in the objective
(`tol_obj`), the gradient norm (`tol_grad`), the step length (`tol_param`), then,
after the `max_lbfgs_iters` limit, the relative change in the objective divided by
machine epsilon (`tol_rel_obj`) and the relative gradient divided by machine epsilon
(`tol_rel_grad`). `init_alpha` is the first line search step, and must be at least
1e-12. The line search stops once successive steps are closer than that, so it never
tries a shorter first step.

`data` is a dict of arrays or a `BoundModel`, and `threads=0` uses Rayon's default. An
argument out of range raises `ValueError`.

#### When it fails

A path fails, and is listed in `paths()` and `warnings()` with its reason, when its
start is unusable (a supplied one, or none of the random ones), or when no iterate
gives a usable approximation with a finite ELBO estimate. One ELBO draw outside the
support makes that iterate's estimate `-inf`. A start where the gradient norm is already
at most `tol_grad` ends L-BFGS at once (`termination` is `"absolute_gradient"`) with no
iterate, so that path fails too. A very wide posterior can do this at every random
start: for a normal with standard deviation 1e5 centered at the origin, the gradient
at any start in (-2, 2) is below the default 1e-8, and every path fails. Failed paths contribute no draws. If every path fails, `pathfinder()` raises
`ValueError` naming each path's reason. An error from the model itself, such as
invalid data, raises as it does in `sample()`.

#### How far to trust it

k-hat (Vehtari et al., "Pareto smoothed importance sampling", 2024) measures how
heavy the tail of the importance ratios `p / q` is. Above `pareto_k_threshold`, which
is `min(1 - 1/log10(S), 0.7)` for `S` pooled draws (0.7 at the default 4000; 0 for
10 or fewer draws, where the formula is not positive, so any fitted k-hat is then
flagged), the
approximation misses the posterior badly enough that its draws, resampled or not,
should not be used as posterior draws. Below it the draws can still be off; k-hat is
an estimate from the draws themselves. For a Cauchy target it was above 0.7 for seeds
1 to 10 but 0.65 for seed 42. It cannot see what no draw reached: when the paths all
find one mode of a multimodal posterior, k-hat can be small and `warnings()` empty.

Nor can it see how mass is split between modes that different paths found. Each draw
is weighed against the approximation of the path that drew it, so each mode's share
of the result follows how many paths reached it, not its posterior mass. For an equal
mixture of unit normals at -8 and 8, with three of four starts near -8, 269 of 1,000
draws were above 0 against an exact half, the mean was -3.76 against 0, and
`pareto_k_tail` was `"no_tail"` with no warning. Stan's multi-path Pathfinder weighs
draws the same way. To see whether paths ended in different places, run with
`psis_resample=False`, which keeps every path's draws, and compare the draws of each
path, which `draw_path` identifies. When they differ, use `sample()`.

A posterior whose standard deviation is below the spacing of doubles at its location
(about 2e-16 times the location) cannot be represented: every draw rounds to the same
few points. `distinct_draws` shows it, but there is no warning. For a unit normal at
1e17, where doubles are 16 apart, all 1000 draws were one point.

The tie rule behind `"no_tail"` allows for rounding: ratios count as equal when they
are within 64 machine epsilons times the largest `|log p|` or `|log q|` among the
draws that can be in the tail. A large constant in the log density widens that
margin. At 2e13 it is 0.28, well inside the
spread of a real heavy tail, but a constant near 1e15 would make it as wide as one,
and a heavy tail could then be reported as `"no_tail"`.

`pareto_k` is `None` in three cases, given by `pareto_k_tail` and judged on the pooled
draws before resampling. `"no_tail"`: the largest importance ratios are equal up to
rounding, so the approximation does not miss mass where the target's weight is
largest; there is no warning. It says nothing about draws with small ratios, where
the approximation puts more mass than the target. `"too_short"`: fewer than five ratios lie in the tail,
from too few draws (under about 25) or a few draws that dwarf the rest; this is a
warning. `"fit_failed"`: the tail fit gave no estimate; also a warning. The tail
follows ArviZ 0.16's `psislw`: the ratios strictly above the cutoff.

Measured on this implementation (`rust_core/tests/pathfinder.rs`, and the tables
printed by `cargo run --release -p rustmc_core --example pathfinder_validation`):

- Gaussian means: with `history_size` equal to the dimension, the mean of the
  approximation with the highest ELBO was within 0.004 posterior standard deviations
  of the exact mean for every target up to 100 dimensions (at most 3.2e-3, at 10
  dimensions; at most 3e-4 at 50 and 100). With the default `history_size=5` it was
  within 0.006 at 10 dimensions, but at 50 and 100 dimensions it was off by up to 0.15
  and 0.61 standard deviations. The returned draws can be further off than that
  approximation: the worst case, a 100-dimensional diagonal target with standard
  deviations from 0.1 to 10 at the default history, returned draws whose mean was off
  by 2.1 standard deviations in one coordinate and whose variance was off by 567% in
  another, with k-hat 4.91.
- Gaussian covariances are recovered well only in low dimensions. At 10 dimensions
  (diagonal, AR(1) with correlations of 0.5 and 0.9, and a random dense covariance,
  `history_size=10`) the resampled draws' variances were within 9% and their
  correlations within 0.13 of the exact ones. At 50 and 100 dimensions with
  correlation, variances were off by 32% to 113% and correlations by 0.375 to 1.78,
  with either history size, because the L-BFGS inverse Hessian only knows the
  directions the optimizer moved along. k-hat was above 0.7 in each of the 17 cases
  in the table whose variance error was over 30%; the tests check this for the
  default history only.
- A posterior narrower than about 1e-6 in an unconstrained coordinate defeats the
  curvature check (Algorithm 3 skips any update whose curvature exceeds 1e12), so
  the approximation never learns that scale and its variance there stays far too
  large. The draws are then useless. In the one
  such case tested, a normal with standard deviation 8e-7, k-hat could not be
  estimated (`pareto_k_tail` is `"too_short"`), and `warnings()` reports that.
- Logistic regression (200 rows, 5 predictors), seeds 1 to 3: means within 0.10
  posterior standard deviations (to two decimals) of an 8-chain, 5000-draw NUTS run and
  standard deviations within 7%, with k-hat 0.39 to 0.63.
- Funnels: for centered eight schools and a 10-dimensional Neal's funnel the draws
  sit in the neck (centered eight schools gives `mu` a standard deviation near 0.6
  where the posterior's is 3.3), and k-hat is 0.71 to 1.24, above the threshold on
  every seed tried, although once by only 0.008. Non-centered eight schools is closer
  but its means are still off by up to 0.9 posterior standard deviations, with k-hat
  0.73 to 0.99.

This implementation differs from Stan's in these ways:

- Only correction pairs that pass the curvature check enter the approximation (Stan
  keeps all of them in its history).
- Each path returns fresh draws from its chosen approximation (Stan reuses the ELBO
  draws).
- The L-BFGS trial step is 1 after the first iteration; the first iteration, and a
  retry after a failed line search, start from `init_alpha`. One line search
  evaluates at most 40 points; Stan allows 20 iterations and up to 10 restarts.
- The PSIS tail holds `ceil(min(0.2 S, 3 sqrt(S)))` ratios, as ArviZ and loo do; Stan
  rounds down, so at 4000 draws it fits 189 where this fits 190.

#### `init="pathfinder"`

`sample(..., init="pathfinder")` runs Pathfinder with the default settings and the
call's `seed` and `threads`, then starts each chain at a returned draw where the log
density and its gradient are finite, the condition the sampler puts on any start,
using a different draw for each chain while there are enough. It raises `ValueError`
if no draw qualifies. The sampler's size limits are checked before Pathfinder runs.
The sampler's own streams are unchanged, so the default `init=None` behaves exactly as
before. The Pathfinder run costs log density evaluations of its own, from about 5,000
for a small regression to about 120,000 for centered eight schools, and the table
below does not weigh that cost against the gain.

Better starts help only when the random starts are the problem. With `warmup=200`,
4 chains, and seeds 1 to 5, compared with the default starts:

| Model | Warmup divergences (default / Pathfinder) | Post-warmup divergences | Lowest bulk ESS, mean over seeds |
|-------|------|------|------|
| Logistic regression | 54 / 44 | 0 / 0 | 2008 / 2109 |
| Centered eight schools | 159 / 155 | 231 / 259 | 105 / 125 |
| Non-centered eight schools | 115 / 123 | 9 / 3 | 2387 / 2358 |
| 50-dimensional AR(1) Gaussian | 92 / 83 | 0 / 0 | 1099 / 1126 |
| Narrow Gaussian far from the origin | 291 / 92 | 0 / 0 | 3957 / 6365 |

Only the last model, whose posterior is far from where random starts land, gains
clearly. The other differences are within what five seeds can resolve. Pathfinder
starts do not fix a funnel: centered eight schools still diverges after warmup.

### `PathfinderResult`

```py
class rmc.PathfinderResult

PathfinderResult.get_samples()
PathfinderResult.get_unconstrained()
PathfinderResult.mean()
PathfinderResult.paths()
PathfinderResult.std()
PathfinderResult.warnings()
```

The draws and diagnostics of a [`pathfinder()`](#compiledmodelpathfinder) run. `len()`
gives the number of draws.

| Member | Description |
|--------|-------------|
| `get_samples()` | `{name: array(draws,)}` on the constrained scale, including derived non-centered parameters, like `FitResult.get_samples()` with one chain |
| `get_unconstrained()` | `(draws, n)` array in `CompiledModel.param_names` order |
| `mean()`, `std()` | Per-parameter summaries of `get_samples()` |
| `param_names` | Names in `get_samples()` order |
| `log_density`, `log_approx_density` | Each draw's unnormalized log posterior and its log density under the approximation that produced it, both at the stored point |
| `draw_path` | The path each draw came from |
| `pareto_k`, `pareto_k_threshold` | k-hat of the pooled importance ratios, and the value above which the draws are unreliable |
| `pareto_k_tail` | Why `pareto_k` is or is not available: `"fitted"`, `"no_tail"`, `"too_short"` or `"fit_failed"` |
| `resampled`, `distinct_draws` | Whether PSIS resampling ran, and how many different points are among the returned draws |
| `paths()` | One dict per path: `succeeded`, `error`, `termination`, `iterations`, `best_iteration`, `elbo`, `elbo_trace`, `approximation_failures`, `pareto_k`, `draws_outside_support`, `evaluations` (log density evaluations spent on `optimization`, `elbo`, `draws` and in `total`), `initial_position` |
| `warnings()` | One dict per failed path (`path_failed`), for draws left out because they were outside the support (`draws_outside_support`), and for k-hat above the threshold (`pareto_k`) or not estimable (`pareto_k_unavailable`); keys `code`, `status`, `path`, `value`, `threshold`, `message` |

## Limits on the sampling schedule

A forecasting fit is limited to 25 million iterations over all of its chains, where each
chain runs `warmup + draws * thin`. A longer schedule raises `InferenceError` before
sampling starts. `fit_batch` applies the limit to each cell; with `errors="collect"` the
error is in the batch's `.errors` instead of being raised. Two kinds of fit are sampled
exactly and run neither warmup nor thinned iterations, so the limit does not apply: a
runoff fit with every total known and a `BayesianHurdleLogNormal` fit with no positive
amount.

`sample()`, `CompiledModel.sample()` and the graph-model batch calls have the same limit
on `chains * (warmup + draws)` and raise `ValueError`. An HMC transition can take at most
25 million leapfrog steps. A graph model may have at most 25 million parameters, counting
each element of a vector prior and each column of a matrix that multiplies a scalar one.

The draws a call returns are limited as well. A forecasting fit or forecast that would hold
more than 25 million values raises `InferenceError`; for a `BayesianHierarchicalMean` fit
the limit is 50 million.
