# Counts and amounts

Models for panels of counts, for amounts that are often zero, and for events that are
settled over several later periods. Continuous series are on
[forecasting models](forecasting-models.md).

## Dynamic generalized linear models

### `BayesianDynamicGLM`

```py
rmc.BayesianDynamicGLM(
    family="poisson", *, initial_mean=0.0, occurrence_initial_mean=0.0,
    coefficient_sd=1.0, group_sd=0.5, process_sd=0.1, shared_process_sd=0.0,
    observation_sd=1.0, dispersion=5.0,
)

BayesianDynamicGLM.fit(
    y, *, exog=None, exposure=None, chains=4, draws=1000, warmup=1000, thin=1, seed=42,
)
BayesianDynamicGLM.prior_predictive(
    steps, *, groups=1, exog=None, exposure=None, chains=1, draws=1000, seed=42,
)
```

One model for a panel of series: a regression with coefficients pooled across the groups
plus a random-walk state for each group, under a Poisson, negative binomial, hurdle
log-normal or Gaussian response. The guide, with the full specification, is
[dynamic counts, amounts, and pooling](../dynamic-glm.md).

- `family`: `"poisson"`, `"negative_binomial"`, `"hurdle_lognormal"` or `"gaussian"`. The
  four functions below set it for you.
- `initial_mean`: prior mean of the population intercept, on the scale of the linear
  predictor (the log of the mean for counts). `occurrence_initial_mean` is the same for the
  occurrence part of a hurdle, in log odds.
- `coefficient_sd`, `group_sd`: prior standard deviation of the population coefficients,
  and of each group's coefficients around them.
- `process_sd`, `shared_process_sd`: standard deviation of each step of a group's own
  random walk, and of the walk all groups share.
- `observation_sd`: noise of the Gaussian family, or of the log amount in a hurdle.
- `dispersion`: the negative binomial's; the variance is `mu + mu**2 / dispersion`.

`coefficient_sd`, `observation_sd` and `dispersion` must be positive, and the other
standard deviations 0 or more. All of these scales are fixed: the model does not infer
them, and its intervals are conditional on them.

`fit()` takes the [schedule and seed](forecasting-models.md#arguments-and-members-they-share)
of every fit, with `warmup=1000` by default, and

- `y`: shaped `(group, time)`, one row even for a single series. `NaN` marks a missing
  value, and a panel without any observed value gives draws of the prior.
- `exog`: `None`, or `(group, time, feature)`, or a list with one DataFrame per group. An
  intercept is always added.
- `exposure`: `None`, or nonnegative values shaped `(group, time)` that multiply the mean.
  For the two count families only.

It returns a [`DynamicGLMFit`](#dynamicglmfit). `prior_predictive()` simulates `steps` times
for `groups` series from the prior alone and returns a
[`DynamicGLMForecast`](#dynamicglmforecast) shaped `(chains, draws, groups, steps)`.

A bad family, scale or schedule and refused data raise
[`InferenceError`](exceptions.md#inferenceerror). An array with the wrong number of
dimensions raises `ValueError`.

### `BayesianDynamicPoisson`

```py
rmc.BayesianDynamicPoisson(
    *, initial_mean=0.0, occurrence_initial_mean=0.0, coefficient_sd=1.0, group_sd=0.5,
    process_sd=0.1, shared_process_sd=0.0, observation_sd=1.0, dispersion=5.0,
)
```

`BayesianDynamicGLM("poisson", ...)`, for counts whose variance equals their mean given the
linear predictor. It is a function and returns a
[`BayesianDynamicGLM`](#bayesiandynamicglm). The arguments that belong to other families
are accepted and have no effect.

### `BayesianDynamicNegativeBinomial`

```py
rmc.BayesianDynamicNegativeBinomial(
    *, initial_mean=0.0, occurrence_initial_mean=0.0, coefficient_sd=1.0, group_sd=0.5,
    process_sd=0.1, shared_process_sd=0.0, observation_sd=1.0, dispersion=5.0,
)
```

`BayesianDynamicGLM("negative_binomial", ...)`, for counts that vary more than a Poisson.
It is a function and returns a [`BayesianDynamicGLM`](#bayesiandynamicglm).

### `BayesianDynamicHurdleLogNormal`

```py
rmc.BayesianDynamicHurdleLogNormal(
    *, initial_mean=0.0, occurrence_initial_mean=0.0, coefficient_sd=1.0, group_sd=0.5,
    process_sd=0.1, shared_process_sd=0.0, observation_sd=1.0, dispersion=5.0,
)
```

`BayesianDynamicGLM("hurdle_lognormal", ...)`, for amounts that are zero in some periods and
positive in others, with predictors for both parts. It is a function and returns a
[`BayesianDynamicGLM`](#bayesiandynamicglm). For one series without predictors, and with
variances that are inferred, see [`BayesianHurdleLogNormal`](#bayesianhurdlelognormal).

### `BayesianHierarchicalDynamicRegression`

```py
rmc.BayesianHierarchicalDynamicRegression(
    *, initial_mean=0.0, occurrence_initial_mean=0.0, coefficient_sd=1.0, group_sd=0.5,
    process_sd=0.1, shared_process_sd=0.0, observation_sd=1.0, dispersion=5.0,
)
```

`BayesianDynamicGLM("gaussian", ...)`, for continuous panels. It is a function and returns a
[`BayesianDynamicGLM`](#bayesiandynamicglm).

### `DynamicGLMFit`

```py
class rmc.DynamicGLMFit

DynamicGLMFit.diagnostics()
DynamicGLMFit.forecast(steps, *, exog=None, exposure=None, seed=None)
DynamicGLMFit.from_json(json)
DynamicGLMFit.get_samples()
DynamicGLMFit.get_samples_2d()
DynamicGLMFit.state_samples(component=0)
DynamicGLMFit.summary()
DynamicGLMFit.to_arviz()
DynamicGLMFit.to_json()
DynamicGLMFit.warnings()
```

From `BayesianDynamicGLM.fit()`. `summary()`, `diagnostics()`, `warnings()`, `to_arviz()`,
`chains`, `draws`, `observed_count`, `default_forecast_seed` and `sampler_stats` are as on
[every fit](forecasting-models.md#arguments-and-members-they-share).

| Member | Description |
|---|---|
| `param_names` | Names of the scalar draws: `population_beta[c,j]`, `beta[c,g,j]` and `terminal_state[c,g]`, for component `c`, group `g` and coefficient `j`. Coefficient 0 is the intercept. A hurdle has severity as component 0 and occurrence as component 1; the other families have component 0 only |
| `get_samples_2d()`, `get_samples()` | Dict from those names to arrays shaped `(chain, draw)` or `(chain * draw,)` |
| `state_samples(component=0)` | The random-walk state of each group over the training times, `(chain, draw, group, time)` |
| `groups` | Number of groups |
| `forecast(steps, ...)` | Returns a [`DynamicGLMForecast`](#dynamicglmforecast). `exog`, `(group, steps, feature)`, is needed if the fit had it, and so is `exposure`, `(group, steps)` |
| `to_json()`, `DynamicGLMFit.from_json(json)` | Save and load the fit |

Errors are [`InferenceError`](exceptions.md#inferenceerror).

### `DynamicGLMForecast`

```py
class rmc.DynamicGLMForecast

DynamicGLMForecast.interval(level=0.95)
DynamicGLMForecast.mean_interval(level=0.95)
```

| Member | Description |
|---|---|
| `observation_samples` | Draws of the future responses, `(chain, draw, group, step)`, joint over groups and steps |
| `mean_samples` | Conditional mean of each response given that draw's coefficients and state, the same shape |
| `observation_mean`, `mean` | Averages of these two over the draws, `(group, step)` |
| `interval()` | Central predictive interval of each response, two `(group, step)` arrays |
| `mean_interval()` | Central credible interval of the conditional mean, the same shapes |
| `aggregate_observation_samples` | Total of the groups within each draw, `(chain, draw, step)` |
| `occurrence_samples`, `positive_mean_samples` | For a hurdle, the probability of a positive amount and the mean amount given that it is positive, shaped like `mean_samples`, which is their product. `None` for the other families |
| `groups`, `chains`, `draws`, `steps` | The lengths of the axes |
| `interval_kind` | `"pointwise_equal_tailed"` |
| `uncertainty_kind` | `"parameter_integrated_posterior_predictive_conditional_on_fixed_scales"`, or `"parameter_integrated_prior_predictive_conditional_on_fixed_scales"` from `prior_predictive()` |

## Sparse amounts

### `BayesianHurdleLogNormal`

```py
rmc.BayesianHurdleLogNormal(
    process_variance_prior, observation_variance_prior, occurrence_alpha=1.0,
    occurrence_beta=1.0, initial_log_level=0.0, initial_variance=1.0,
    process_variance_upper=1.0, observation_variance_upper=4.0,
)

BayesianHurdleLogNormal.fit(
    observations, chains=4, draws=1000, warmup=500, thin=1, seed=42,
)
BayesianHurdleLogNormal.fit_batch(
    observations, ids, *, models=None, exog=None, coefficient_priors=None, chains=4,
    draws=1000, warmup=None, thin=None, seed=42, threads=1, chunk_size=64,
    errors="raise",
)
```

One series of amounts that are zero in some periods and positive in others. The probability
of a positive amount is constant, and the log of the positive amounts follows a local level.
The guide, with the model, is [sparse amounts](../sparse-amounts.md).

- `process_variance_prior`, `observation_variance_prior`: each an
  [`InverseGammaPrior`](forecasting-models.md#inversegammaprior), in squared log units,
  truncated at the two bounds.
- `process_variance_upper`, `observation_variance_upper`: the bounds, positive. They are
  part of the model and are readable as attributes.
- `occurrence_alpha`, `occurrence_beta`: the Beta prior of the probability of a positive
  amount.
- `initial_log_level`, `initial_variance`: the normal prior of the log level before the
  first observation.

`fit()` takes the [shared arguments](forecasting-models.md#arguments-and-members-they-share)
without predictors, and returns a
[`BayesianHurdleLogNormalFit`](#bayesianhurdlelognormalfit). Observations are 0, positive or
`NaN`, and at least one must be observed. `fit_batch()` is under
[independent batches](forecasting-models.md#independent-batches). Refused data and priors
raise [`InferenceError`](exceptions.md#inferenceerror).

### `BayesianHurdleLogNormalFit`

```py
class rmc.BayesianHurdleLogNormalFit

BayesianHurdleLogNormalFit.diagnostics()
BayesianHurdleLogNormalFit.forecast(steps, seed=None)
BayesianHurdleLogNormalFit.get_samples()
BayesianHurdleLogNormalFit.get_samples_2d()
BayesianHurdleLogNormalFit.summary()
BayesianHurdleLogNormalFit.to_arviz()
BayesianHurdleLogNormalFit.warnings()
```

From `BayesianHurdleLogNormal.fit()`. The draws have the keys `payment_probability`, the
probability of a positive amount, `process_variance`, `observation_variance` and
`terminal_log_level`. `positive_count` is the number of positive amounts, and
`severity_informed_by_data` is `False` when there are none, so that the draws about amounts
are draws of the prior. `chains`, `draws`, `warmup`, `thin`, `time_count`,
`observed_count`, `default_forecast_seed` and `sampler_stats` are as on
[every fit](forecasting-models.md#arguments-and-members-they-share). `forecast()` returns a
[`BayesianHurdleLogNormalForecast`](#bayesianhurdlelognormalforecast).

### `BayesianHurdleLogNormalForecast`

```py
class rmc.BayesianHurdleLogNormalForecast

BayesianHurdleLogNormalForecast.cumulative_interval(level=0.95)
BayesianHurdleLogNormalForecast.interval(level=0.95)
BayesianHurdleLogNormalForecast.mean_interval(level=0.95)
```

The members `observation_samples`, `mean_samples`, `positive_mean_samples`, `mean`,
`observation_mean` and `cumulative_observation_samples` are described in
[sparse amounts](../sparse-amounts.md). The samples are shaped `(chain, draw, step)` and the
two means `(step,)`. `interval()` and `cumulative_interval()` are central
posterior-predictive intervals of the amount at each step and of the total through it, and
`mean_interval()` a credible interval of the conditional mean. `chains`, `draws`, `steps`,
`interval_kind` and `uncertainty_kind` are as on
[every forecast](forecasting-models.md#arguments-and-members-they-share).

### `hurdle_lognormal_logp`

```py
rmc.hurdle_lognormal_logp(y, payment_probability, log_level, log_variance)
```

Log density of one amount under a hurdle log-normal. It takes numbers, not arrays, and
returns a float.

- `y`: the amount, 0 or more.
- `payment_probability`: the probability of a positive amount, from 0 to 1.
- `log_level`, `log_variance`: the mean and the variance, not the standard deviation, of
  the log of a positive amount. `log_variance` must be positive.

It returns `-inf` for an outcome the probability rules out, and raises
[`InferenceError`](exceptions.md#inferenceerror) for an argument out of range. See
[sparse amounts](../sparse-amounts.md).

## Payment runoff

### `DirichletMultinomialRunoff`

```py
rmc.DirichletMultinomialRunoff(alpha, *, total_shape=2.0, total_rate=0.1)

DirichletMultinomialRunoff.fit(
    counts, origins, valuation, totals=None, *, draws=1000, warmup=500, chains=4,
    seed=42,
)
```

Completes a triangle of event counts by cohort and lag. The guide, with the data contract
and the model, is [payment-count runoff](../runoff.md). It is for counts of events; an
amount of money is not one.

- `alpha`: the Dirichlet prior of the lag probabilities, at least two positive numbers. The
  last is for every lag past the others.
- `total_shape`, `total_rate`: the gamma prior of the expected number of events in a cohort
  whose total is unknown. Its mean is `total_shape / total_rate`.

Arguments of `fit()`:

- `counts`: shaped `(cohort, lag)`, with as many columns as `alpha`. New events in each lag,
  not running totals; `NaN` for cells not yet observed.
- `origins`: the integer period in which each cohort starts, and `valuation` the last
  period observed, on the same calendar.
- `totals`: `None`, or a list with the known total of each cohort or `None` where it is
  unknown.
- `draws`, `warmup`, `chains`, `seed`: as on
  [every fit](forecasting-models.md#arguments-and-members-they-share). There is no `thin`,
  and `warmup` is ignored when every total is known.

It returns a [`RunoffFit`](#runofffit). Refused data and priors raise
[`InferenceError`](exceptions.md#inferenceerror).

### `RunoffFit`

```py
class rmc.RunoffFit

RunoffFit.calendar_samples(steps)
RunoffFit.diagnostics()
RunoffFit.summary()
RunoffFit.warnings()
```

The completed cohorts. It has no `forecast()`, `get_samples()` or `to_arviz()`; the draws are
these attributes:

| Member | Description |
|---|---|
| `allocation_samples` | Completed counts, `(chain, draw, cohort, lag)`. Observed cells keep their values |
| `ultimate_samples` | Total events of each cohort, `(chain, draw, cohort)` |
| `tail_samples` | Events in the last column, past the scheduled lags, `(chain, draw, cohort)` |
| `lag_probability_samples` | Lag probabilities, `(chain, draw, lag)` |
| `intensity_samples` | Expected number of events of each cohort, `(chain, draw, cohort)`; `NaN` where the total is known |
| `calendar_samples(steps)` | Events in each of the `steps` periods after `valuation`, over all cohorts, `(chain, draw, step)`. Events in the last column have no date and are left out |
| `origins`, `valuation`, `observed_mask` | The inputs, and which cells were observed, `(cohort, lag)` |
| `sampler`, `sampler_stats` | `"independent_conjugate"` when every total is known and `"collapsed_slice"` otherwise, and details of the run |

The counts are unsigned 64-bit integers. `summary()`, `diagnostics()` and `warnings()` are as
on [`FitResult`](results.md#fitresult).
