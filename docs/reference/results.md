# Results and diagnostics

What a fit gives back, and how to tell whether to believe it. The first part covers the
results of [graph models](building-models.md). [Fit warnings](#fit-warnings-and-batch-triage)
and what follows it hold for the forecasting models too, whose own result types are on
[forecasting models](forecasting-models.md), [structural models](structural-models.md) and
[counts and amounts](counts-and-amounts.md).

## Results of graph models

### `FitResult`

```py
class rmc.FitResult

FitResult.accept_rates()
FitResult.deterministics(data=None, sizes=None)
FitResult.diagnostics()
FitResult.divergences()
FitResult.from_json(text)
FitResult.get_samples()
FitResult.get_samples_2d()
FitResult.log_likelihood()
FitResult.mean()
FitResult.posterior_predictive(
    n_samples=None, seed=42, data=None, expected=False, sizes=None,
)
FitResult.predict(data=None, seed=42, expected=False, sizes=None)
FitResult.std()
FitResult.step_sizes()
FitResult.summary()
FitResult.to_arviz(
    include_ppc=False, ppc_samples=None, ppc_seed=42, include_log_likelihood=True,
)
FitResult.to_json()
FitResult.transition_diagnostics()
FitResult.warnings()
```

The posterior draws of one model and the sampler's diagnostics, from
[`sample`](fitting.md#sample) or `CompiledModel.sample()`.

| Method | Returns | Description |
|--------|---------|-------------|
| `summary()` | `str` | Formatted diagnostics table, ending with the checks `warnings()` reports as failed |
| `mean()` | `dict[str, float]` | Posterior mean per parameter |
| `std()` | `dict[str, float]` | Posterior std per parameter |
| `get_samples()` | `dict[str, np.ndarray]` | Flattened samples across chains |
| `get_samples_2d()` | `dict[str, np.ndarray]` | Samples shaped `(chains, draws)` |
| `diagnostics()` | `list[dict]` | Per-parameter diagnostics; a value that cannot be computed is `None` |
| `transition_diagnostics()` | `dict` | Per-chain and aggregate energy, tree-depth, and leapfrog telemetry, with each chain's `e_bfmi`, `tree_depth_saturation` and `max_tree_depth_hits` |
| `warnings()` | `list[dict]` | Every failed or unavailable check; see [fit warnings](#fit-warnings-and-batch-triage) |
| `accept_rates()` | `list[float]` | Per-chain accept rates |
| `step_sizes()` | `list[float]` | Per-chain adapted step sizes |
| `divergences()` | `list[int]` | Per-chain divergence counts |
| `posterior_predictive(n_samples=None, seed=42, data=None, expected=False, sizes=None)` | `dict[str, np.ndarray]` | Posterior predictive samples shaped `(rows, n_obs)` per likelihood, one row per posterior draw used: every draw by default, or `n_samples` of them chosen without replacement. A request for more than `chains * draws` returns one row per draw. `data` substitutes new predictors; `expected=True` returns conditional means instead of sampled draws |
| `predict(data=None, seed=42, expected=False, sizes=None)` | `dict[str, np.ndarray]` | Predictive draws on `(chain, draw, obs)` axes. [Custom models](../custom-models.md) explains what sets the length of `obs`, and [matrix columns](building-models.md#matrix-column-names) what is checked of a DataFrame |
| `deterministics(data=None, sizes=None)` | `dict[str, np.ndarray]` | Draws of each declared `deterministic()`, on `(chain, draw)` or `(chain, draw, obs)` axes |
| `log_likelihood()` | `dict[str, np.ndarray]` | Pointwise log-likelihood shaped `(chain, draw, obs)` per likelihood |
| `to_arviz(include_ppc=False, ppc_samples=None, ppc_seed=42, include_log_likelihood=True)` | ArviZ inference container | Convert to ArviZ's version-native container (`InferenceData` on 0.x, `DataTree` on 1.x) with observed data, optionally including predictive draws and pointwise log-likelihood. `sample_stats` holds `diverging`, `step_size`, `energy` and, for NUTS, `tree_depth` and `reached_max_treedepth`, so `az.bfmi()` works on it |

| Attribute or method | Description |
|---------------------|-------------|
| `model` | The [`CompiledModel`](building-models.md#compiledmodel) that was fitted |
| `metadata` | Dict with `kernel`, `chains`, `draws`, `prediction_axes` and `dimensions`, the length of each named dimension |
| `to_json()`, `FitResult.from_json(text)` | Save the fit as text, draws and data included, and load it again; see [saving a fitted graph model](../custom-models.md#saving-a-fitted-graph-model) |

The names in these dicts are parameter names, with one entry for each element of a vector
(`v[0]`, `v[1]`), and likelihood names for predictions. Each `diagnostics()` dict has
`name`, `mean`, `std`, `hdi_3%` and `hdi_97%` (the ends of the 94% highest-density
interval), `ess_bulk`, `ess_tail`, `r_hat` and `mcse_mean`.

For the predictive methods, `data` is a dict with the predictors to predict from, or `None`
for the training data, and `sizes` gives the length of a dimension that no predictor sets.
Predictive draws integrate over the posterior of the parameters and, unless
`expected=True`, include observation noise. A missing or unknown key, or lengths that
disagree, raises `ValueError`; `from_json()` raises it for text that is not a saved fit.
`to_arviz()` needs ArviZ installed.

`log_likelihood()` is the intended bridge for `az.loo(...)` and `az.waic(...)`.

`to_arviz(include_ppc=True)` writes the predictive group with real `(chain, draw, obs)`
axes that line up with the posterior group, rather than flattening the draws into a
single synthetic chain. Predictive draw `(c, d)` is the one generated from posterior
draw `(c, d)`. `ppc_samples` thins the draw axis rather than a flattened pool: the same
`ppc_samples // n_chains` draw indices are kept in every chain, and those indices are
written onto the predictive group's `draw` coordinate, so
`idata.posterior.sel(draw=idata.posterior_predictive.draw)` recovers the parameter draws
that produced each predictive draw. `fit.posterior_predictive()` is unaffected and still
returns a flat `(rows, n_obs)`.

### `BatchResult`

```py
class rmc.BatchResult

BatchResult.diagnostics()
BatchResult.get_samples()
BatchResult.get_samples_2d()
BatchResult.mean()
BatchResult.predict(data=None, seed=42, expected=False, sizes=None)
BatchResult.std()
BatchResult.summary()
BatchResult.transition_diagnostics()
BatchResult.warnings()
```

Each element returned by `rmc.batch_sample()` is a `BatchResult`.

| Method / property | Returns | Description |
|--------|---------|-------------|
| `mean()` | `dict[str, float]` | Posterior mean per parameter |
| `std()` | `dict[str, float]` | Posterior std per parameter |
| `get_samples()` | `dict[str, np.ndarray]` | Flattened samples across all chains and draws |
| `get_samples_2d()` | `dict[str, np.ndarray]` | Samples shaped `(chains, draws)` |
| `chains` | `int` | Number of chains run for this model |
| `draws` | `int` | Number of post-warmup draws per chain |
| `accept_rate` | `float` | Mean accept rate across chains |
| `accept_rates` | `list[float]` | Per-chain accept rates |
| `divergences` | `int` | Total divergences across chains |
| `divergences_per_chain` | `list[int]` | Per-chain divergence counts |
| `diagnostics()`, `transition_diagnostics()`, `summary()` | | As on `FitResult` |
| `warnings()` | `list[dict]` | Every failed or unavailable check; see [fit warnings](#fit-warnings-and-batch-triage) |

`fit` is the [`FitResult`](#fitresult) of this model, on the same draws, and has the methods
this class lacks. `predict()` is as on `FitResult`. The elements of a
[`BatchFit`](#batchfit) are `BatchResult`s too.

### `BatchFit`

```py
class rmc.BatchFit

BatchFit.flagged(ignore=None)
BatchFit.get(id)
```

The fits of `CompiledModel.sample_batch()`.

`BatchFit.ids` preserves caller order; `len(batch_fit)` returns the dataset count and
`batch_fit[i]` returns a `BatchResult`. `batch_fit.flagged()` lists the successful
cells that fail a check (see [fit warnings](#fit-warnings-and-batch-triage)).

`get(id)` returns the `BatchResult` of one dataset and raises `ValueError` for an unknown
ID. `batch_fit[i]` takes a position, negative ones included, and raises `IndexError` past
the end. `errors` is the dict from the ID of each failed dataset to its message, empty
unless `errors="collect"` was set: see
[`sample_batch()`](building-models.md#compiledmodel).

## Fit warnings and batch triage

`warnings()` on `FitResult`, `BatchResult` and every forecasting fit applies one rule,
implemented once in the Rust core (`rustmc_core::diagnostics::fit_warnings`). That
function sees only the draws' diagnostics. The state-space models add `prior_conflict`
and `known_limitation` themselves, so in Rust call `warnings()` on the posterior.
`warnings()` returns one dict per check the fit failed or could not make, with keys
`code`, `status` (`"fail"` or `"unavailable"`), `parameter` (or `None`), `chain` (set
for E-BFMI only), `value` (`None` when there is none), `threshold`, and a one-line
`message` that states the threshold. A check that passes adds nothing, so an empty
list means every check ran and passed.

`summary()` ends with a `WARNING:` line for each code that has a `"fail"` record. The
line is that record's message; when a code has several, it is the one furthest past the
threshold, followed by how many there are. `summary()` does not print `"unavailable"`
records, so read `warnings()` to see which checks were not made.

| Code | Status `"fail"` when | Where the threshold comes from |
|------|----------------------|--------------------------------|
| `r_hat` | a parameter's rank-normalized split R-hat is above 1.01 | Vehtari et al. (2021) |
| `ess_bulk` | a parameter's bulk ESS is below 400 | Vehtari et al. (2021): 100 per chain at 4 chains |
| `ess_tail` | a parameter's tail ESS is below 400 | Vehtari et al. (2021) |
| `diagnostics_unavailable` | R-hat and ESS cannot be computed: fewer than 4 draws per chain, a non-finite draw, or draws that do not vary for a quantity the model does not hold constant | 4 is two draws per split half, the fewest the split statistics use |
| `single_chain` | never: a fit with one chain reports it as `"unavailable"` | 2 is the fewest chains that can be compared |
| `divergences` | any draw transition diverged (more than 0) | Stan's divergence check |
| `e_bfmi` | a chain's E-BFMI is below 0.3 | Betancourt (2016); 0.3 is where Stan and ArviZ warn |
| `tree_depth_saturation` | any draw transition's NUTS tree reached `max_tree_depth` (more than 0) | Stan's tree-depth check |
| `known_limitation` | a sampler with a documented problem that its diagnostics may not show; no current sampler reports it (see [state-variance mixing](#state-variance-mixing)) | none |
| `prior_conflict` | the data put a state-space model's initial state more than 4 standard deviations from where its prior says (see [initial state far from the data](#initial-state-far-from-the-data)) | a standard normal is that far out with probability 6e-5; false alarms on series drawn from the prior were 0.15% or fewer in every setting we ran |

A parameter whose draws are finite but do not vary has no R-hat or ESS. A model
declares the quantities it can hold constant: a `StructuralModel` variance set with
`VarianceParameter.fixed`; a `StructuralModel` or exog-regression terminal state that no
innovation and no initial variance can reach through the transition, such as an AR
coordinate with coefficient 0 and its innovation fixed at 0 (a state with a zero
innovation that keeps its initial variance, like a level, still varies); a dynamic GLM's
terminal states when `process_sd` and `shared_process_sd` are both 0; and a runoff
cohort's `ultimate`, a count that is known for a closed cohort and whose posterior can sit
on one value. For those the
`diagnostics_unavailable` record has status `"unavailable"`, which does not flag the
fit. Every other quantity is drawn by the sampler, so draws that do not vary mean a
stuck chain or draws that collapsed below floating-point resolution (for example a
level sampled on data near 1e16 with unit-scale variances), and the record has status
`"fail"`.

Divergences, E-BFMI and tree-depth saturation exist only for Hamiltonian trajectories.
Forecasting fits (Gibbs/FFBS, elliptical slice, exact conjugate draws, runoff) report
each of the three once with status `"unavailable"`, and static HMC fits report
tree-depth saturation that way. A fit restored from an artifact older than version 3
has no energies or tree-depth limit and reports those two checks as unavailable.
Unavailable is never a pass.

A fit with one chain, which is the default of `sample_batch` and `batch_sample`, reports
`single_chain` with status `"unavailable"`. Its R-hat compares the two halves of that
chain, so a chain that stays in one of two modes can pass every other check. The record
does not flag the fit. Run more chains, which start from different points unless `init`
says otherwise, to have the comparison made.

The state-space models also compare the initial state with its prior, which is
`prior_conflict`: see [initial state far from the data](#initial-state-far-from-the-data).

E-BFMI is computed per chain over the draw transitions as the ratio ArviZ's `bfmi`
computes: the sum of squared differences of successive energies over the sum of
squared deviations of the energies from their mean. The deviations are taken after
subtracting the chain's first energy, which leaves the ratio unchanged and keeps it
accurate when the log density carries a large constant. `to_arviz()` exports the energies as
`energy`, so `az.bfmi(fit.to_arviz())` returns the per-chain `e_bfmi` values of
`transition_diagnostics()`. A NUTS transition's tree depth counts the doubling that
ended its tree, so a transition counts as saturated when its tree used the last
doubling `max_tree_depth` allows, however that doubling ended.

Each NUTS transition also records why its tree stopped: a U-turn, a divergence or
the depth limit. `transition_diagnostics()` reports, per chain and in total,
`max_tree_depth_hits`: the draw transitions whose tree stopped at the limit rather
than turning or diverging in its last doubling. It is at most the saturation count
and can be far below it. On the informative eight-schools data of
`tests/test_fit_warnings.py`, with seed 1 and `max_tree_depth=3`, 3792 of 4000 draw
transitions were saturated and none hit the limit: every one of them turned in its
third doubling. The `tree_depth_saturation` warning still counts saturation, as Stan's
check does. `to_arviz()` exports the per-draw flag as `reached_max_treedepth`, PyMC's
name. HMC fits, and fits restored from an artifact older than version 4, report
`max_tree_depth_hits` as `None` and export no flag.

`BatchFit.flagged(ignore=None)` and `ForecastBatchFit.flagged(ignore=None)` return the
IDs of the successful cells with at least one `"fail"` record, in batch order. Failed
cells are not listed: they have no fit, and their errors are in `errors`. `ignore`
takes codes to leave out, for example `ignore=["ess_tail"]`; an unknown code raises
`ValueError`.
`ForecastBatchFit.warnings()` maps each ID to its list of records, or to `None` for a
failed cell, as `diagnostics()` does.

```python
batch = compiled.sample_batch(datasets, ids=ids, chains=4, draws=1000, warmup=500)
for cell_id in batch.flagged():
    for warning in batch.get(cell_id).warnings():
        if warning["status"] == "fail":
            print(cell_id, warning["message"])
```

The ESS threshold is a total over chains, so `sample_batch`'s defaults (one chain of
500 draws) leave little room above 400: pass more chains and draws for cells you want
to triage.

References: Vehtari, Gelman, Simpson, Carpenter and Bürkner (2021), "Rank-normalization,
folding, and localization: an improved R-hat for assessing convergence of MCMC",
*Bayesian Analysis* 16(2). Betancourt (2016), "Diagnosing suboptimal cotangent
disintegrations in Hamiltonian Monte Carlo", arXiv:1604.00695.

### Initial state far from the data

A state-space model starts from a prior on its first level. `BayesianLocalLevel`,
`BayesianLocalLinearTrend` and `BayesianSeasonalLocalLevel` default to a mean of 0 and a
variance of 100. A series near 200 is then 20 prior standard deviations from its start.
The model has two ways to explain that: an initial level the prior all but rules out, or
a process variance large enough to jump there in one step.

We fitted 20 points alternating between 200 and 201 with `InverseGamma(3, 1)` priors and
those defaults, at 100 seeds. Almost all of the exact posterior has the large variance,
with a mean of 1,446. At 11 seeds all four chains stayed at small variances, with a mean
near 0.3, and nothing else was flagged. At the other 89 at least one chain found the large
variance, and R-hat or ESS failed. `prior_conflict` failed at all 100, with this message:

> the first observation is 200, and the data put the initial level near 200, 20 prior
> standard deviations from initial_mean=0; set initial_mean near 200 or raise
> initial_variance.

Do what it says unless you do mean a prior that far from the data: build the model again
with the new argument and refit. For `coefficient_prior`, pass a new
`GaussianCoefficientPrior`; its `mean` and `covariance` return copies, so assigning to
an entry changes nothing. The value is the mean that fits best with the rest of the
model as it is, over the variances the check draws. Where several initial states share
the blame, such as a level and the coefficient of a predictor whose mean is far from 0,
another may be named next, so refit until the warning is gone. Centering the predictor
helps. A harmonic seasonal component has no mean to set, and its `initial_variance`
covers all of its harmonics at once: raising it clears the warning, but if only one
harmonic is far out it also loosens the others, and the model can fit worse overall.
With a new mean the forecast changes too, because the variances do. On 100 simulated
series of 20 points near 1,000, the default `initial_mean` of `BayesianLocalLevel` gave
90% intervals of the next four values that averaged 1,983 wide. With `initial_mean` at
the first observation they averaged 4.8 and covered 89%.

The check covers `BayesianLocalLevel`, `BayesianLocalLinearTrend` and
`BayesianSeasonalLocalLevel`, with or without `exog`, `BayesianHurdleLogNormal`, on the
log scale of its positive amounts, and `StructuralModel`. It looks at every initial state
that reaches an observation (level, slope, seasonal effects, each component's states) and
at regression coefficients, and the record's `parameter` names the one furthest out. It
works in three steps:

1. It refits the model for one chain of at least 100 iterations with the initial
   variances raised to cover the data, going by the observation that depends most on
   each state. The jump is then no reason for a large process variance.
2. At each draw of those variances it finds, for each initial state, the prior mean that
   would fit the data best with the rest of the model as you set it (generalized least
   squares). It divides the difference from your mean by its standard error. At the
   variances that generated the data, that is a standard normal.
3. It averages the two-sided tail probability over the draws. `value` is the distance
   from 0 at which a standard normal has that two-sided tail probability. If it is above
   4, a second refit of at least 500 iterations decides.

The refits use their own random numbers, so the fit's draws are the same with or without
them. They took 1 to 3% of a default fit's CPU time in our runs, and 9 to 20% when the
second one ran.

`benchmarks/prior_conflict.py` measured the error rates of the check on ten models, at 6
and 40 observations.

- False alarms: of 2,000 series per setting drawn from the model's own prior, with three
  choices of variance prior, between 0 and 3 were flagged (0.15%). Hurdle series began
  with a positive amount and had later ones with probability 0.6.
- Detections: we started 200 series per setting 5, 10 or 20 prior standard deviations
  from `initial_mean`, with each variance at its prior mode. With 40 observations and an
  initial variance of 100, at least 99.5% were flagged in every setting. With 6
  observations and `InverseGamma(3, 1)` variances, all were. With 6 observations and
  `InverseGamma(0.5, 0.5)`, which allows huge variances, structural models were flagged 0
  to 1% of the time at 5 standard deviations, 54 to 57% at 10 and 86 to 88% at 20. The
  other models were flagged at least 70% of the time at 5 and 96% at 10.
- With an initial variance of 1, the hurdle's default, 5 standard deviations is not far
  next to the noise, and only 0 to 54% were flagged. At 10 and 20 it was 100% for
  `InverseGamma(3, 1)`.
- The initial state of a structural model's autoregression, with coefficient 0.6 and
  initial variance 1, was flagged in at most 3% of series, even at 20 standard
  deviations. Its effect fades within a few observations, and the model's other states
  can explain them.

The check moves one mean at a time. Two states with nearly the same effect on the data,
such as a level and the coefficient of a predictor that hardly varies, can be far out
together while neither is alone, and that passes. The refits are short, so near the
threshold the result can depend on the seed. So can it with Student-t noise, where a
refit may settle on one of two explanations of the same data.

The other forecasting models do not have the check and never report the code. The scales
of a dynamic GLM are fixed, so none can grow to explain a jump, and
`BayesianAutoRegression` has no initial state to set.

A `StructuralFit` saves the result but not the observations, though the recommended mean
can equal one. A loaded fit reports the same record as the original except that its
message leaves out the first observation. A fit saved by an earlier version has no
result to load and reports `prior_conflict` as `"unavailable"`. Refit the model to have
it checked.

### State-variance mixing

A Gibbs sampler that draws a variance given sampled states mixes slowly, because each
nearly determines the other. Through 0.16.0 most of the forecasting samplers for
Gaussian state-space models did that. They now update each variance with the states
integrated out by a Kalman filter. `benchmarks/state_variance_mixing.py` fits each
sampler to series simulated from its own model in five regimes at 200 and 1000 points,
three data seeds each, with 4 chains, 300 warmup and 500 draws. Each row gives, over
those ten settings, the range of the worst R-hat over seeds and the smallest bulk ESS
of any fit, out of 2000 draws. "Before" is the same benchmark with the samplers this change
replaced, which are those of 0.16.0; "same" marks the two models that already integrated
their states out. The full output is in
`benchmarks/results/2026-12-30-state-variance-mixing-0.17.0.txt` and
`benchmarks/results/2026-12-28-state-variance-mixing-before.txt`:

| Fit | Variance | Worst R-hat over the ten settings | Smallest bulk ESS | Before |
|---|---|---|---|---|
| BayesianLocalLevel | `process_variance` | 1.001 to 1.007 | 1274 | 1.004 to 1.171, ESS 18 |
| BayesianLocalLevel with exog | `process_variance` | 1.001 to 1.004 | 1208 | 1.007 to 1.250, ESS 13 |
| BayesianLocalLinearTrend | `level_variance` | 1.001 to 1.017 | 341 | same |
| BayesianLocalLinearTrend | `slope_variance` | 1.001 to 1.012 | 398 | same |
| BayesianLocalLinearTrend with exog | `level_variance` | 1.001 to 1.015 | 309 | 1.109 to 2.621, ESS 5 |
| BayesianLocalLinearTrend with exog | `slope_variance` | 1.001 to 1.009 | 399 | 1.057 to 1.757, ESS 6 |
| BayesianSeasonalLocalLevel | `level_variance` | 1.001 to 1.007 | 1299 | 1.011 to 1.282, ESS 11 |
| BayesianSeasonalLocalLevel | `seasonal_variance` | 1.001 to 1.007 | 1443 | 1.031 to 1.595, ESS 7 |
| BayesianSeasonalLocalLevel with exog | `level_variance` | 1.001 to 1.004 | 1135 | 1.012 to 1.221, ESS 17 |
| BayesianSeasonalLocalLevel with exog | `seasonal_variance` | 1.001 to 1.005 | 1341 | 1.034 to 1.423, ESS 8 |
| BayesianSeasonalLocalLevel, ma1 noise | `level_variance` | 1.001 to 1.005 | 866 | same |
| BayesianSeasonalLocalLevel, ma1 noise | `seasonal_variance` | 1.001 to 1.006 | 1122 | same |
| BayesianSeasonalLocalLevel, ma1 noise | `observation_variance` | 1.001 to 1.006 | 847 | same |
| BayesianSeasonalLocalLevel, ma1 noise | `ma_coefficient` | 1.001 to 1.006 | 1063 | same |
| BayesianHurdleLogNormal | `process_variance` | 1.001 to 1.005 | 1139 | 1.019 to 1.294, ESS 11 |
| StructuralModel dynamic regression | `level.innovation[0]` | 1.000 to 1.006 | 812 | 1.027 to 1.270, ESS 11 |
| StructuralModel dynamic regression | `x.innovation[0]` | 1.001 to 1.006 | 1127 | 1.154 to 1.544, ESS 7 |
| StructuralModel level | `level.innovation[0]` | 1.000 to 1.005 | 1297 | 1.016 to 1.201, ESS 15 |
| StructuralModel level and harmonics | `level.innovation[0]` | 1.002 to 1.007 | 894 | 1.024 to 1.239, ESS 15 |
| StructuralModel level and harmonics | `season.innovation[0]` | 1.001 to 1.005 | 597 | 1.240 to 2.308, ESS 5 |
| StructuralModel level and harmonics | `season.innovation[1]` | 1.000 to 1.005 | 632 | 1.211 to 2.505, ESS 5 |
| StructuralModel level and harmonics | `season.innovation[2]` | 1.001 to 1.009 | 620 | 1.116 to 2.296, ESS 5 |
| StructuralModel level and harmonics | `season.innovation[3]` | 1.000 to 1.007 | 610 | 1.144 to 2.575, ESS 5 |
| StructuralModel trend | `trend.innovation[0]` | 1.002 to 1.009 | 418 | 1.063 to 2.587, ESS 5 |
| StructuralModel trend | `trend.innovation[1]` | 1.002 to 1.008 | 504 | 1.063 to 1.415, ESS 9 |
| StructuralModel trend, Student-t | `trend.innovation[0]` | 1.002 to 1.015 | 209 | 1.052 to 1.872, ESS 6 |
| StructuralModel trend, Student-t | `trend.innovation[1]` | 1.002 to 1.006 | 315 | 1.086 to 1.764, ESS 6 |
| StructuralModel trend, damping 0.9 | `trend.innovation[0]` | 1.003 to 1.015 | 272 | 1.080 to 2.387, ESS 5 |
| StructuralModel trend, damping 0.9 | `trend.innovation[1]` | 1.002 to 1.012 | 361 | 1.082 to 1.882, ESS 6 |

At these 500 draws per chain the worst fits still miss this library's thresholds, an R-hat
of 1.01 and an ESS of 400, and are flagged. In this run those were trends: both kinds of
`BayesianLocalLinearTrend`, and the damped and Student-t structural ones. In an earlier
run with other random streams the plain structural trend and the harmonics missed too.
Give such fits more draws. The `warnings()` of a fit are still the check to read.

The models with one state variance have no second one, so two of their ten settings
repeat two others.

R-hat compares chains, so it cannot show a region that no chain visits. Two cases are
known:

- An initial state far from the data. The `prior_conflict` warning reports it: see
  [initial state far from the data](#initial-state-far-from-the-data).
- Two components that explain the same variation, such as an autoregression with a
  coefficient near 0 beside the observation noise, with priors far below the data's scale.
  A chain stays at one way of dividing the variation. R-hat shows it unless all chains
  choose the same way. Leave one of the two out.

The code `known_limitation` marks a fit whose sampler has a documented problem. No current
sampler has one, but a `StructuralFit` saved by an earlier version with an inferred
variance carries it when loaded, because its draws came from the old sampler: refit it.

```bash
./scripts/dev_pytest.sh -q tests/test_smoke.py  # builds the extension into .pybuild
PYTHONPATH=.pybuild python -m benchmarks.state_variance_mixing
```

## Result types

Fitting and forecasting calls return named types, and this reference has an entry for
each. `FitResult`, `BatchResult`, `BatchFit`,
`StructuralFit`/`StructuralForecast`, `RunoffFit`,
`ForecastBatchFit`/`ForecastBatchForecast`, `DynamicGLMForecast`, `PathfinderResult`,
`KalmanFilterResult`/`KalmanSmootherResult`/`ForecastResult`, and one fit type plus
one forecast type per specialized model come from those calls and are not constructed
directly. The forecast type is not reliably named after the fit type:
`BayesianLocalLevelFit.forecast()` returns `BayesianForecastResult`,
`BayesianLocalLinearTrendFit.forecast()` returns `BayesianTrendForecast`,
`BayesianSeasonalLocalLevelFit.forecast()` returns `BayesianSeasonalForecast`, and
`BayesianHierarchicalMeanFit.forecast()` returns `BayesianHierarchicalForecast`. Others
do follow the pattern — `BayesianARFit` → `BayesianARForecast`,
`BayesianHurdleLogNormalFit` → `BayesianHurdleLogNormalForecast`, and
`BayesianRegressionFit` → `BayesianRegressionForecast` — so the name cannot be guessed
either way. Check the fit's entry. `ForecastDraws`, `NamedDesign`, `ScenarioForecast`,
`BacktestResult`, `BacktestFold`, `BacktestComparison` and `BatchItem` are ordinary
dataclasses you may also construct yourself, which is how you score draws that rustmc did not produce.

Not everything returns a wrapper. `fit.predict()`, `fit.deterministics()`,
`fit.get_samples()`, `fit.get_samples_2d()`, `fit.log_likelihood()` and
`fit.posterior_predictive()` return plain dicts of NumPy arrays, and the evaluation
helpers return NumPy arrays or dicts of them, except `compare_backtests`, which
returns a `BacktestComparison` whose `metrics` are such dicts and whose `str()` is a
text table.
