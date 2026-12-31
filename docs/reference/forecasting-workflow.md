# Forecasting workflow

What goes around a forecasting model: seeds, designs of known predictors, sessions that
keep the data with the fit, scenarios, backtests and scores. The guides are
[forecasting workflows](../forecasting-workflows.md) and
[interventions and changepoints](../interventions.md). The models are on
[forecasting models](forecasting-models.md), [structural models](structural-models.md) and
[counts and amounts](counts-and-amounts.md).

## Forecast seeds

Every forecasting fit's `forecast()` takes an optional `seed`. Pass one to fix the
draws: the same fit, horizon, inputs and seed give the same draws on one build and
platform.

You can use one seed for a whole run, for graph models as well as forecasting models. A
fit's random stream is keyed to its observations as well as its seed, Pathfinder runs
included, and a forecast's or graph prediction's to the posterior it is made from, so
series fitted separately get unrelated draws whether you pass one seed for all of them
or none. You can add their forecast draws up for a total, or subtract them for a
comparison, and the spread is what independent forecasts give. The same goes for the
posterior draws of a parameter. Five things to know:

- Series with identical observations, such as two products that never sold, still share
  a stream at one seed, even when their predictors or exposure differ. Give them
  different seeds, or fit them with `fit_batch` or `sample_batch`, which derive a seed
  from each cell's ID.
- A graph model with a likelihood is keyed to its responses only. If two fits differ only
  in data they read through `potential()`, give them different seeds. A model without a
  likelihood is keyed to all of its data. Numbers written into an expression are not data
  and never count.
- Forecasts of one fit at one seed and horizon draw from one stream, so two sets of
  future inputs to a Gaussian model can be compared draw by draw. Count and hurdle
  models use up random numbers at a rate that depends on the inputs, so their draws do
  not stay paired. `forecast_scenarios()` instead gives each scenario label its own
  seed.
- `ScenarioForecast.mixture()` picks scenarios by its own seed alone. Mixtures of
  separate series with the same scenario labels and probabilities pick the same one in
  each draw, which is right when the scenarios are the same events. Pass different seeds
  when they are not.
- Independent draws are not a claim that the series are independent. If their errors
  move together, model them together.

Through 0.16.0 the seed alone keyed these streams, and every fit defaults to
`seed=42`, so separately fitted series moved together: the forecasts of two
unrelated series could correlate at 0.99. The same seed does not reproduce the draws
of those versions.

Without a seed, a fit forecasts with `fit.default_forecast_seed`, an integer derived
from the seed the fit was sampled with:

```python
fit = model.fit(y, seed=7)
first = fit.forecast(steps=12)
again = fit.forecast(steps=12)  # identical draws: the default is fixed per fit
same = fit.forecast(steps=12, seed=fit.default_forecast_seed)  # identical again
other = model.fit(y, seed=8).forecast(steps=12)  # different noise, not only different parameters
```

The derivation is `rustmc_core::seeding::default_forecast_seed`. It re-keys the fit
seed through a domain of its own, so the streams a default forecast draws from have no
simple relation to the ones the fit's sampler drew from (the tests check a range of
seeds and chains for collisions), and its values are fixed across releases. The rule
covers `BayesianLocalLevelFit`, `BayesianSeasonalLocalLevelFit`,
`BayesianLocalLinearTrendFit`, `BayesianARFit`, `BayesianHurdleLogNormalFit`,
`BayesianHierarchicalMeanFit`, `BayesianRegressionFit`, `StructuralFit` and
`DynamicGLMFit`, and `ForecastSession.forecast()` and `forecast_scenarios()`, which
use the fit's default when you pass no seed. A batch cell uses its own fit's default;
see [independent batches](../forecast-batches.md).

Through 0.16.0 every forecast defaulted to `seed=43`. A `DynamicGLMFit` artifact saved by
0.16.0 already records its fit seed, so once loaded its default forecast follows the
new rule. A `StructuralFit` loaded from a version 1 artifact, which does not record
its seed, still defaults to 43.

Some calls keep their own seed defaults. `backtest()` fits and forecasts each fold with
seeds derived from its own `seed` argument and the origin, unless `fit_kwargs` or
`forecast_kwargs` sets one. Prior prediction (`StructuralModel.prior_predict()`,
`BayesianDynamicGLM.prior_predictive()`, `sample_prior_predictive()`),
`naive_forecast()` and `ScenarioForecast.mixture()` have no fit seed to derive from
and keep their fixed defaults. Graph-model prediction is not
covered: `FitResult.predict()`, `posterior_predictive()` and `to_arviz(include_ppc=True)`
still default to `seed=42` whatever seed the fit was sampled with. Their noise is keyed to
the posterior too, so separate fits do not share it.

### `forecast_cell_seed`

```py
rmc.forecast_cell_seed(seed, cell_id, domain="fit")
```

The seed `fit_batch`, `CompiledModel.sample_batch()`, `backtest` and `forecast_scenarios`
derive for one cell, fold or scenario, as an integer from 0 to 2**64 - 1. Use it to repeat
one cell on its own.

- `seed`: the seed given to the batch.
- `cell_id`: the cell's ID, a string.
- `domain`: `"fit"` or `"forecast"`; anything else raises `ValueError`.

See [independent batches](../forecast-batches.md).

## Designs of known predictors

<a id="exog-column-names"></a>
### Columns of `exog`

A coefficient belongs to a position in the design. When the
training `exog` is a pandas or polars DataFrame, the fit keeps its column names, and a
forecast from a DataFrame whose columns have other names or another order raises
`ValueError` and shows both lists. Columns are never reordered. The rules for names are
those of a [matrix in a graph model](building-models.md#matrix-column-names): an array on either side is
used in the order given and nothing is checked, columns labeled 0, 1, ... count as
unnamed, and training on two columns of the same name raises. These calls check:

- `forecast()` of a fit from `BayesianLocalLevel`, `BayesianSeasonalLocalLevel`,
  `BayesianLocalLinearTrend`, `StructuralModel` or a dynamic GLM. For a dynamic GLM,
  pass a list with one DataFrame per series. `fit()`, `forecast()` and
  `prior_predictive()` raise if their columns differ, or if only some of the designs have
  names, also for a fit without names.
- `forecast()` of a `fit_batch()` result, each cell against its own training DataFrame.
- `LinearGaussianStateSpace.forecast(future_observation_rows=...)`, against the rows given
  to `with_observation_rows()`, which have one column per state.

`to_json()` of a structural or dynamic GLM fit saves the names. A fit saved by 0.16.0 or
earlier has none, so its forecasts are not checked against its training design.

Nothing checks the order of a coefficient prior: give its mean and covariance in the
order of the training columns, also when the covariance is a DataFrame. `ForecastSession`
has its own, stricter check ([named predictors](../forecasting-workflows.md#named-predictors-scenarios-and-updates))
and gives its model arrays, so `session.fit` has no names; forecast through the session.
`backtest()` cuts both designs from one `exog`, and raises if the DataFrames of a panel do
not all have the same columns in the same order.

### `NamedDesign`

```py
rmc.NamedDesign(values, features)

NamedDesign.require_features(expected)
```

A design with a name for each column, which a [`ForecastSession`](#forecastsession) checks
at every forecast and update.

- `values`: finite numbers shaped `(time, feature)`, or `(group, time, feature)` for a
  panel. The attribute is a read-only copy.
- `features`: one unique, nonempty string per column.

`require_features(expected)` returns `values` if `features` equals `expected`, in order, and
raises `ValueError` if not. So do a bad shape, name or value, and a DataFrame whose columns
are not `features`. See
[named predictors](../forecasting-workflows.md#named-predictors-scenarios-and-updates).

### `fourier_design`

```py
rmc.fourier_design(count, period, harmonics, start=0)
```

Sine and cosine columns for a seasonal cycle, shaped `(count, columns)`: a sine and a cosine
for each harmonic, without the sine of harmonic `period / 2`, which is always 0.

- `count`: number of rows.
- `period`: time steps in one cycle, an integer of at least 2.
- `harmonics`: from 1 to `period // 2`.
- `start`: the time of the first row. Pass the length of the training series for the rows
  of a forecast.

An argument out of range raises `ValueError`. See
[Fourier seasonality](../regression-forecasting.md#fourier-seasonality-and-short-histories).

### `TimeDesign`

```py
rmc.TimeDesign(terms, length, *, start=0)

TimeDesign.future(steps, *, regressors=None)
TimeDesign.term_slice(term)
TimeDesign.training(*, regressors=None)
```

Design columns that are functions of time, for a training window and the horizon after it.

- `terms`: a nonempty list of [`DesignTerm`](#designterm)s with unique names.
- `length`: rows in the training window, at least 1.
- `start`: the position of its first row.

| Member | Description |
|---|---|
| `training()` | The design of the training window, `(length, width)` |
| `future(steps)` | The design of the `steps` rows after it, `(steps, width)` |
| `names`, `width` | The column names, and how many there are |
| `term_slice(term)` | The slice of columns that belong to the term of that name |
| `terms`, `length`, `start` | The arguments |
| `regressor_names` | The names of the `regressor` terms |
| `changepoints` | Dict from the name of each changepoint term to its positions |

`regressors` is a dict from the name of each regressor term to its values for the rows asked
for, needed whenever the design has one. An invalid design or regressor raises `ValueError`.
See [interventions and changepoints](../interventions.md).

### `DesignTerm`

```py
class rmc.DesignTerm

DesignTerm.changepoints(
    name, *, at=None, count=None, first=None, last=None, fraction=None,
)
DesignTerm.decay(name, at, rate)
DesignTerm.fourier(name, period, harmonics)
DesignTerm.pulse(name, at)
DesignTerm.ramp(name, at)
DesignTerm.regressor(name)
DesignTerm.step(name, at)
```

One block of columns of a [`TimeDesign`](#timedesign). Each static method makes one, and
`name` is its only attribute. The
[table of terms](../interventions.md#the-terms) gives the column each one makes. `at` is an
integer position, before, in or after the training window.

- `decay`: `rate` is strictly between 0 and 1.
- `fourier`: `period` and `harmonics` as in [`fourier_design`](#fourier_design).
- `changepoints`: give either `at`, a list of positions, or `count`, for a grid whose place
  `first`, `last` and `fraction` set; see
  [changepoints in the trend](../interventions.md#changepoints-in-the-trend).
- `regressor`: a column whose values you pass to `training()` and `future()`.

A bad argument raises `ValueError`.

## Forecasts as draws

### `ForecastDraws`

```py
rmc.ForecastDraws(
    observation_samples, mean_samples=None, dates=None, series=None, metadata={},
)

ForecastDraws.aggregate(weights=None)
ForecastDraws.expected_loss(decision, loss, *, steps=None)
ForecastDraws.from_result(result, *, dates=None, series=None)
ForecastDraws.interval(level=0.95, *, kind="observation", cumulative=False)
ForecastDraws.load(path)
ForecastDraws.optimal_decision(loss, *, steps=None, candidates=None, method="auto")
ForecastDraws.save(path)
```

Joint forecast draws in one form, whatever made them. A
[`ForecastSession`](#forecastsession) returns them, `ForecastDraws.from_result(result)`
converts the forecast of any model, and you can build one from your own arrays.

- `observation_samples`: finite draws shaped `(chain, draw, step)` or
  `(chain, draw, series, step)`.
- `mean_samples`: `None`, or conditional means of the same shape.
- `dates`: `None`, or one unique label per step, kept as text.
- `series`: `None`, or one unique label per series.
- `metadata`: a dict. `from_result()` records the `source` type and its
  `uncertainty_kind`.

The arrays are read-only copies.

| Member | Description |
|---|---|
| `observation_mean` | Mean over the draws, `(step,)` or `(series, step)` |
| `cumulative_observation_samples` | Running total over the steps within each draw |
| `interval(level, kind=..., cumulative=...)` | Central interval at each step, as `(lower, upper)`: of the observations, or of the conditional mean with `kind="mean"`; of the total through each step with `cumulative=True` |
| `aggregate(weights=None)` | A new `ForecastDraws` that sums the series within each draw, with one weight per series or 1 for each |
| `optimal_decision()`, `expected_loss()` | [`decide`](decisions-and-reconciliation.md#decide) and [`expected_loss`](decisions-and-reconciliation.md#expected_loss) on these draws |
| `save(path)`, `ForecastDraws.load(path)` | Write and read a NumPy archive without pickled objects |

Bad shapes, labels and arguments raise `ValueError`. So does `aggregate()` without a series
axis, or without weights on the nodes of a [`ReconciledForecast`](decisions-and-reconciliation.md#reconciledforecast),
which already include their totals. `save()` raises `TypeError` for a series label it cannot
store.

### `ForecastSession`

```py
rmc.ForecastSession(model, observations, *, exog=None, exposure=None, fit_kwargs=None)

ForecastSession.forecast(steps, *, exog=None, dates=None, **kwargs)
ForecastSession.update(observations, *, exog=None, exposure=None, **fit_kwargs)
```

Keeps a forecasting model with its data and its current fit. Creating one fits the model.

- `model`: a forecasting model whose `fit()` takes one array: any except the hierarchical
  mean and the runoff model.
- `observations`: `(time,)`, or `(group, time)` for a dynamic GLM.
- `exog`: `None`, an array, a DataFrame or a [`NamedDesign`](#nameddesign).
- `exposure`: `None`, or an array like `observations`, for a dynamic GLM.
- `fit_kwargs`: a dict of other arguments of `fit()`, `coefficient_prior` included.

These are attributes too, with `features`, the names of the columns or `None`, and `fit`, the
current fit.

`forecast(steps)` returns a [`ForecastDraws`](#forecastdraws); `dates` labels its steps, and
other keyword arguments, such as `seed` and `exposure`, go to the fit's `forecast()`.
`update(observations)` appends new times, refits on all the data and returns the new fit.
It needs the `exog` and `exposure` of the new times if the session has them. The session
does not change if the refit fails. A design whose names are missing, different or in
another order raises `ValueError`, and the model's own errors pass through. See
[named predictors, scenarios, and updates](../forecasting-workflows.md#named-predictors-scenarios-and-updates).

### `forecast_scenarios`

```py
rmc.forecast_scenarios(
    fit, scenarios, *, probabilities=None, seed=None, dates=None, **kwargs,
)
```

Forecasts the same fit under several sets of future predictors and returns a
[`ScenarioForecast`](#scenarioforecast).

- `fit`: a fit with predictors, or a [`ForecastSession`](#forecastsession). Named designs
  and DataFrames need a session, which can check the names.
- `scenarios`: a dict from a nonempty label to a design shaped `(steps, feature)`, or
  `(group, steps, feature)`, the same shape for all.
- `probabilities`: `None` for equal ones, or a dict from label to probability, with a sum
  of 1. You supply them; nothing is inferred about them.
- `seed`: `None` to start from the fit's `default_forecast_seed`. Each label gets its own
  seed from it.
- `dates`: labels of the steps. Other keyword arguments go to `forecast()`.

Bad labels, designs and probabilities raise `ValueError`.

### `ScenarioForecast`

```py
rmc.ScenarioForecast(forecasts, probabilities)

ScenarioForecast.mixture(*, draws=1000, seed=42)
```

`forecasts` is a dict from label to [`ForecastDraws`](#forecastdraws), each conditional on
its scenario, and `probabilities` a dict from label to probability.

`mixture()` returns one `ForecastDraws` with a single chain of `draws` paths. For each it
picks a scenario by its probability and then a whole path of that scenario at random, so the
result integrates over the scenarios with the probabilities you gave. Probabilities that do
not match the labels or do not add up to 1, and forecasts of different shapes, raise
`ValueError`.

## Backtests

### `backtest`

```py
rmc.backtest(
    model, observations, *, horizon, initial=None, origins=None, step=1, exog=None,
    exposure=None, fit_kwargs=None, forecast_kwargs=None, levels=(0.5, 0.8, 0.95),
    baseline_period=1, seed=42, errors="raise",
)
```

Refits a model at past times and forecasts from each, using only the observations before it.
The guide is
[compare at historical forecast origins](../forecasting-workflows.md#compare-at-historical-forecast-origins).

- `model`: a forecasting model, or a function that receives a copy of the training
  observations and returns one.
- `observations`: `(time,)`, or `(group, time)` for a panel.
- `horizon`: steps forecast from each origin.
- `initial`, `step`: the first training length, and the distance to the next. Every origin
  with a full horizon after it is used.
- `origins`: the training lengths themselves, in place of `initial` and `step`.
- `exog`, `exposure`: values for all of `observations`; each fold gets its part.
- `fit_kwargs`, `forecast_kwargs`: dicts of other arguments of `fit()` and `forecast()`.
- `levels`: levels of the central intervals that are scored.
- `baseline_period`: the season of the [`naive_forecast`](#naive_forecast) scored beside
  the model, or `None` for no baseline.
- `seed`: each fold's seeds are derived from this and its origin.
- `errors`: `"raise"`, or `"collect"` to keep a failed fold with its message.

It returns a [`BacktestResult`](#backtestresult). Bad arguments raise `ValueError`.

### `BacktestResult`

```py
rmc.BacktestResult(folds, observations=None)

BacktestResult.accuracy(*, period=1, point="mean", by_horizon=True)
BacktestResult.baseline()
BacktestResult.calibration(
    levels=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7,
    0.75, 0.8, 0.85, 0.9, 0.95), *, by_horizon=True,
)
BacktestResult.pit(*, randomized=True, seed=42)
BacktestResult.pit_histogram(bins=10, *, randomized=True, seed=42, by_horizon=False)
BacktestResult.summary(*, baseline=False, by_horizon=True)
```

| Member | Description |
|---|---|
| `folds` | Tuple of [`BacktestFold`](#backtestfold)s, one per origin |
| `observations` | A read-only copy of the series, or `None` |
| `errors`, `baseline_errors` | Dicts from the origin of each failed fold, or failed baseline, to its message |
| `summary()` | Dict of the scores of [`score_forecast`](#score_forecast), averaged over the folds that succeeded; `baseline=True` gives the baseline's. The two can have failed on different folds; [`compare_backtests`](#compare_backtests) scores both on the folds they share |
| `accuracy()` | As [`point_accuracy`](#point_accuracy), over all folds. `mase` uses the training data of each fold |
| `calibration()` | As [`calibration_table`](#calibration_table), over all folds |
| `pit()` | [PIT](#pit) values, `(fold, *target)`; `NaN` for a failed fold |
| `pit_histogram()` | Their counts, `(bins,)`, or `(horizon, bins)` with `by_horizon=True` |
| `baseline()` | The baseline's forecasts as a `BacktestResult` |

With `by_horizon=True` each value has one entry per step of the horizon; without it, one for
all steps. `summary()`, `accuracy()` and `calibration()` return an empty dict when no fold
succeeded. Folds that overlap share outcomes, so their scores are not independent.

### `BacktestFold`

```py
rmc.BacktestFold(
    origin, actual, samples, scores, baseline_scores, diagnostics=None, error=None,
    baseline_error=None, baseline_samples=None,
)
```

| Member | Description |
|---|---|
| `origin` | Length of the training series |
| `actual` | The observations that followed, `(horizon,)` or `(group, horizon)` |
| `samples` | Forecast draws, `(chain, draw, *actual.shape)`, or `None` if the fold failed |
| `scores`, `baseline_scores` | Dicts as [`score_forecast`](#score_forecast) returns, or `None` |
| `diagnostics` | What the fit's `diagnostics()` returned |
| `error`, `baseline_error` | `None`, or the message of the failure |
| `baseline_samples` | Draws of the baseline, or `None` |

### `compare_backtests`

```py
rmc.compare_backtests(
    results, *, levels=(0.5, 0.8, 0.95), period=1, point="mean", by_horizon=False,
)
```

Scores several backtests on the origins that all of them forecast, and returns a
[`BacktestComparison`](#backtestcomparison). The metrics are explained in
[check calibration and sharpness](../forecasting-workflows.md#check-calibration-and-sharpness).

- `results`: a nonempty dict from a name to a [`BacktestResult`](#backtestresult).
- `levels`: levels of the intervals whose coverage and width are reported.
- `period`, `point`: as in [`point_accuracy`](#point_accuracy).

Results with different outcomes at one origin, or with no origin in common, raise
`ValueError`.

### `BacktestComparison`

```py
rmc.BacktestComparison(metrics, origins, excluded)
```

`metrics` is a dict from each name to a dict of metrics, with a number for each, or one per
step with `by_horizon=True`. `origins` has the origins that were scored, and `excluded` a
dict from each name to the other origins in its result. `str()` gives a text table.

## Scores and baselines

In these functions `samples` has the draws, shaped `(draw, *target)` or
`(chain, draw, *target)`, and must be finite and not empty. `actual` has the outcomes, shaped
`target`, with the horizon last, and `NaN` for a missing one. Bad shapes and values raise
`ValueError`. The guide is
[score draws and baselines directly](../forecasting-workflows.md#score-draws-and-baselines-directly).

### `score_forecast`

```py
rmc.score_forecast(samples, actual, levels=(0.5, 0.8, 0.95))
```

Returns a dict of arrays shaped like `actual`: `bias` (predictive mean minus outcome),
`absolute_error` and `squared_error` of that mean, `crps`, `wis`, and `coverage_<level>` (1
if the outcome lies in the central interval, 0 if not) and `width_<level>` for each of
`levels`.

### `crps`

```py
rmc.crps(samples, actual)
```

The continuous ranked probability score of the draws, in the units of the outcome, shaped
like `actual`. Lower is better.

### `interval_score`

```py
rmc.interval_score(actual, lower, upper, alpha=0.05)
```

The score of one central interval given by its bounds: its width, plus `2 / alpha` times the
distance of an outcome outside it. `alpha` is the probability outside, 0.05 for a 95%
interval. `lower` and `upper` must be finite and in order. The three arrays are broadcast
against each other, and lower is better.

### `weighted_interval_score`

```py
rmc.weighted_interval_score(samples, actual, levels=(0.5, 0.8, 0.95))
```

Combines the absolute error of the median with the interval score at each of `levels`,
which must be unique and strictly between 0 and 1. Shaped like `actual`, in its units; lower
is better.

### `pit`

```py
rmc.pit(samples, actual, *, randomized=True, seed=42)
```

The probability integral transform of each outcome: where it falls in its predictive draws,
from 0 to 1, shaped like `actual` and `NaN` for a missing outcome. With `randomized=True`
and `n` draws, of which `below` are smaller than the outcome and `ties` equal to it, the value
is `(below + u * (ties + 1)) / (n + 1)`, where `u` is uniform on [0, 1) and comes from `seed`.
It is exactly uniform when the outcome and the draws are independent draws from one
distribution, for counts and zeros too. MCMC draws are correlated, so even for a correct model
it is only approximately uniform. `randomized=False` gives the share of draws at or below the
outcome. See
[check calibration and sharpness](../forecasting-workflows.md#check-calibration-and-sharpness).

### `pit_histogram`

```py
rmc.pit_histogram(values, bins=10)
```

Counts of PIT values in `bins` equal bins on [0, 1], as integers shaped `(bins,)`. `NaN`
values are left out, and a value outside [0, 1] raises `ValueError`.

### `calibration_table`

```py
rmc.calibration_table(
    samples, actual, levels=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95), *, by_horizon=True,
)
```

How often central predictive intervals held the outcome. Returns a dict of `level`, shaped
`(level,)`, and `coverage`, `coverage_lower`, `coverage_upper` and `width`, shaped
`(horizon, level)`, or `(level,)` with `by_horizon=False`, and `count`, the outcomes
observed. `coverage_lower` and `coverage_upper` are a 95% Wilson interval for the coverage
that treats outcomes as independent. Outcomes along one path or in overlapping folds are not,
which usually makes it too narrow. An outcome equal to a bound counts as inside, so for counts
and amounts with zeros the coverage can exceed the level although the forecast is right; use
[`pit`](#pit) for those.

### `point_accuracy`

```py
rmc.point_accuracy(
    samples, actual, *, training=None, period=1, point="mean", by_horizon=True,
)
```

Accuracy of the mean or the median of the draws, set by `point`. Returns a dict of `mae`,
`rmse`, `wape`, and `count`, one value per step or a single one with `by_horizon=False`.
With `training`, the series before the forecast shaped `(*series, time)`, it adds `mase`,
whose scale is the mean absolute difference between observations `period` steps apart in
`training`. A missing outcome is skipped. Where the denominator of `wape` or `mase` is 0, the
value is 0 for a zero error and infinity otherwise.

### `naive_forecast`

```py
rmc.naive_forecast(observations, steps, *, period=1, draws=1000, seed=42)
```

A baseline: a seasonal random walk without drift. Each step is the value one `period` earlier
on the same path plus a difference between cycles resampled from the past. The mean of
those differences is subtracted first, so a trend in the series is not carried forward.
Returns draws shaped `(1, draws, step)`, or
`(1, draws, *series, step)` for a panel. `observations` is shaped `(*series, time)` and needs
more than `period` times. It does not integrate over uncertainty in the distribution of the
differences.

### `seasonal_naive`

```py
rmc.seasonal_naive(observations, steps, period=1)
```

The last `period` observations repeated for `steps` steps, shaped `(step,)` or
`(*series, step)`. They must all be observed, or it raises `ValueError`.
