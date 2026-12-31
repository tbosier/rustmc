# Forecasting models

Models of one equally spaced series, or of a group of series around shared means, with the
noise variances inferred. The guides are [forecasting workflows](../forecasting-workflows.md)
and, for predictors, [regression and calendar seasonality](../regression-forecasting.md).
Models built from components are on [structural models](structural-models.md), and models of
counts and sparse amounts on [counts and amounts](counts-and-amounts.md).

| Model | Latent parts | Fit | Forecast |
|---|---|---|---|
| [`BayesianLocalLevel`](#bayesianlocallevel) | level | [`BayesianLocalLevelFit`](#bayesianlocallevelfit) | [`BayesianForecastResult`](#bayesianforecastresult) |
| [`BayesianSeasonalLocalLevel`](#bayesianseasonallocallevel) | level, seasonal effects | [`BayesianSeasonalLocalLevelFit`](#bayesianseasonallocallevelfit) | [`BayesianSeasonalForecast`](#bayesianseasonalforecast) |
| [`BayesianLocalLinearTrend`](#bayesianlocallineartrend) | level, slope | [`BayesianLocalLinearTrendFit`](#bayesianlocallineartrendfit) | [`BayesianTrendForecast`](#bayesiantrendforecast) |
| any of these three with `exog` | the same, and coefficients | [`BayesianRegressionFit`](#bayesianregressionfit) | [`BayesianRegressionForecast`](#bayesianregressionforecast) |
| [`BayesianAutoRegression`](#bayesianautoregression) | none | [`BayesianARFit`](#bayesianarfit) | [`BayesianARForecast`](#bayesianarforecast) |
| [`BayesianHierarchicalMean`](#bayesianhierarchicalmean) | population, group and program means | [`BayesianHierarchicalMeanFit`](#bayesianhierarchicalmeanfit) | [`BayesianHierarchicalForecast`](#bayesianhierarchicalforecast) |

## Arguments and members they share

This section holds for the models on this page and, except where an entry says otherwise,
for [`StructuralModel`](structural-models.md#structuralmodel),
[`BayesianHurdleLogNormal`](counts-and-amounts.md#bayesianhurdlelognormal) and
[`BayesianDynamicGLM`](counts-and-amounts.md#bayesiandynamicglm). The entries below list
only what differs.

Forecasting models accept any real numeric array-like for observations, `exog` and
priors: float or integer NumPy arrays in any memory layout, or lists. They follow the
same exact-conversion rule as [`ModelBuilder`](building-models.md#modelbuilder) data, so boolean, complex, string
and object arrays, masked entries, values float64 would round, ragged lists and the
wrong number of dimensions raise a `ValueError` naming the argument. The Python layer
around them (`ForecastSession`, `NamedDesign`, `ForecastDraws`, `backtest()`,
`naive_forecast()` and the scores) refuses masked entries too.

**Arguments of `fit()`.**

- `observations`: the series, shaped `(time,)`, in time order and at equal spacing. `NaN`
  marks a missing value and keeps its place; infinities are refused.
- `chains`, `draws`, `thin`: at least 1. `draws` counts what each chain keeps, and `thin`
  the iterations it runs for each one kept.
- `warmup`: iterations dropped at the start of each chain, 0 or more.
- `seed`: an integer from 0 to 2**64 - 1.
- `exog`, `coefficient_prior`: a design shaped `(time, feature)` and a
  [`GaussianCoefficientPrior`](#gaussiancoefficientprior) with one mean per feature. Give
  both or neither. See [columns of `exog`](forecasting-workflow.md#exog-column-names).

**Members of a fit.**

| Member | Description |
|---|---|
| `forecast(steps, seed=None)` | Forecast the `steps` times after the last observation, at least 1. Without a seed it uses `default_forecast_seed`; see [forecast seeds](forecasting-workflow.md#forecast-seeds) |
| `get_samples_2d()` | Dict of posterior draws, shaped `(chain, draw)` or `(chain, draw, element)` |
| `get_samples()` | The same with the chain and draw axes merged, chain after chain |
| `summary()`, `diagnostics()`, `warnings()` | As on [`FitResult`](results.md#fitresult); see [fit warnings](results.md#fit-warnings-and-batch-triage) |
| `to_arviz()` | The parameter draws and the observed series as an ArviZ container; needs ArviZ |
| `chains`, `draws`, `warmup`, `thin` | The schedule the fit ran |
| `time_count`, `observed_count` | Length of the series, and how many of its values are not missing |
| `default_forecast_seed` | The integer `forecast()` uses when you pass no seed |
| `sampler_stats` | Dict that names the sampler and says which diagnostics it has |

All specialized fits expose `summary()`, `diagnostics()`, `warnings()`, and
`sampler_stats`. Hamiltonian divergences and acceptance are unavailable for Gibbs/FFBS
and exact conjugate sampling, and `warnings()` reports the divergence, E-BFMI and
tree-depth checks as unavailable for them (see
[fit warnings](results.md#fit-warnings-and-batch-triage)). [Independent batches](../forecast-batches.md) preserve cell identity
and return per-cell fits, errors, diagnostics, and forecasts.

For [sparse amounts](../sparse-amounts.md), use `BayesianHurdleLogNormal`; for
[payment-event triangles](../runoff.md), use `DirichletMultinomialRunoff`. Their data,
prior, and inference contracts are documented separately from Gaussian forecasting.

**Members of a forecast.**

| Member | Description |
|---|---|
| `observation_samples` | Draws of the future observations, `(chain, draw, step)`. Each `(chain, draw)` is one path through all steps, noise included |
| `mean_samples` | The conditional mean of each future observation given that draw's parameters and state path, the same shape, without observation noise |
| `observation_mean` | Mean of `observation_samples` over the draws, `(step,)` |
| `interval(level=0.95)` | Lower and upper bounds, two `(step,)` arrays, of the central posterior-predictive interval of each future observation |
| `observation_quantile(probability)` | Quantile of `observation_samples` at each step, `(step,)`. A `BayesianRegressionForecast` does not have it |
| `chains`, `draws`, `steps` | The lengths of the three axes |
| `interval_kind` | `"pointwise_equal_tailed"`: each interval covers one step, not the whole path |
| `uncertainty_kind` | What the draws integrate over. `"parameter_integrated_posterior_predictive"` on this page: the parameters, the terminal state, future process noise and observation noise, given the model and its priors |

`BayesianHierarchicalMean` differs in its shapes and in some members; its entries say how.

**What they raise.**

- [`InferenceError`](exceptions.md#inferenceerror): too few observed values, an infinite
  value, `chains`, `draws`, `thin` or `steps` of 0, a schedule or result above the
  [limits](fitting.md#limits-on-the-sampling-schedule), `exog` without a
  `coefficient_prior` or the reverse, a design with the wrong number of rows, or a
  numerical failure.
- `ValueError`: an array with the wrong number of dimensions or values float64 cannot hold,
  a `level` not strictly between 0 and 1, or a `probability` outside [0, 1].
- `TypeError` for an argument of the wrong Python type, and `OverflowError` for a negative
  seed, step count or schedule.

`InferenceError` is a `ValueError`, so `except ValueError` catches both.

## Priors

### `InverseGammaPrior`

```py
rmc.InverseGammaPrior(shape, scale)
```

A prior on a **variance**, with density proportional to `x^(-shape-1) exp(-scale/x)`.

- `shape`: positive, no unit. The prior mean is `scale / (shape - 1)` for a shape above 1,
  and the mode is `scale / (shape + 1)`.
- `scale`: positive, in squared units of the series.

Both are readable as attributes. A value that is not positive and finite raises
[`InferenceError`](exceptions.md#inferenceerror).

### `GaussianCoefficientPrior`

```py
rmc.GaussianCoefficientPrior(mean, covariance)
```

A joint normal prior on the coefficients of `exog`.

- `mean`: shaped `(feature,)`, in units of the series per unit of the predictor.
- `covariance`: shaped `(feature, feature)`, symmetric and positive definite.

Both are in the order of the training columns, which nothing checks. The attributes `mean`
and `covariance` return copies. A bad shape or covariance raises
[`InferenceError`](exceptions.md#inferenceerror). See
[regression and calendar seasonality](../regression-forecasting.md).

### `ShiftedBetaPrior`

```py
rmc.ShiftedBetaPrior(alpha, beta)
```

The prior on the coefficient of [correlated observation noise](#correlated-observation-noise),
which describes it. `alpha` and `beta` are readable as attributes. A shape outside
[1, 1e6] raises [`InferenceError`](exceptions.md#inferenceerror).

### `NormalInverseGammaPrior`

```py
rmc.NormalInverseGammaPrior(
    coefficient_mean, coefficient_precision, variance_shape, variance_scale,
)
```

The conjugate prior of [`BayesianAutoRegression`](#bayesianautoregression), whose entry
gives the density.

- `coefficient_mean`: shaped `(p + 1,)`, the intercept first and then lags 1 to `p`.
- `coefficient_precision`: shaped `(p + 1, p + 1)`, symmetric and positive definite. The
  prior covariance of the coefficients is the innovation variance times its inverse.
- `variance_shape`, `variance_scale`: positive, the inverse-gamma prior of the innovation
  variance.

All four are readable as attributes, and so is `coefficient_count`, which is `p + 1`. A bad
value raises [`InferenceError`](exceptions.md#inferenceerror).

## Local level

### `BayesianLocalLevel`

```py
rmc.BayesianLocalLevel(
    process_variance_prior, observation_variance_prior, initial_mean=0.0,
    initial_variance=100.0,
)

BayesianLocalLevel.fit(
    observations, chains=4, draws=1000, warmup=500, thin=1, seed=42, *, exog=None,
    coefficient_prior=None,
)
BayesianLocalLevel.fit_batch(
    observations, ids, *, models=None, exog=None, coefficient_priors=None, chains=4,
    draws=1000, warmup=None, thin=None, seed=42, threads=1, chunk_size=64,
    errors="raise",
)
```

`BayesianLocalLevel` estimates the two unknown noise variances in the scalar model

```text
x[-1] ~ Normal(initial_mean, initial_variance)
x[t] = x[t-1] + Normal(0, process_variance)
y[t] = x[t] + Normal(0, observation_variance)
```

- `process_variance_prior`, `observation_variance_prior`: each an
  [`InverseGammaPrior`](#inversegammaprior).
- `initial_mean`, `initial_variance`: the prior of the level before the first observation,
  in units of the series and those units squared. `initial_variance` must be positive. Set
  `initial_mean` near the data: see
  [initial state far from the data](results.md#initial-state-far-from-the-data).

The four arguments are readable as attributes. `fit()` returns a
[`BayesianLocalLevelFit`](#bayesianlocallevelfit), or a
[`BayesianRegressionFit`](#bayesianregressionfit) with `exog`. `fit_batch()` is under
[independent batches](#independent-batches).

Each sweep updates the two variances one at a time with a slice step
([Neal, 2003](https://doi.org/10.1214/aos/1056562461)) on that variance's conditional
given the other, with the level integrated out by a Kalman filter. A retained draw then
samples the terminal level from its filtered distribution.

Priors are deliberately explicit because variance scales depend on the units of the
series:

```python
model = rmc.BayesianLocalLevel(
    process_variance_prior=rmc.InverseGammaPrior(shape=2.5, scale=0.3),
    observation_variance_prior=rmc.InverseGammaPrior(shape=2.5, scale=0.6),
    initial_mean=0.0,
    initial_variance=4.0,
)
fit = model.fit(y, chains=4, draws=1000, warmup=500, seed=42)
forecast = fit.forecast(steps=12, seed=43)

predictive_lower, predictive_upper = forecast.interval(0.95)
state_lower, state_upper = forecast.state_interval(0.95)
```

`InverseGammaPrior(shape, scale)` is a prior on a **variance**, with density
proportional to `x^(-shape-1) exp(-scale/x)`. `fit.get_samples_2d()` returns both
variance and standard-deviation draws plus the terminal latent level, all preserving
`(chain, draw)` shape. `fit.to_arviz()` exports the parameters and observed series for
convergence checks.

`forecast.state_samples` and `forecast.observation_samples` have shape
`(chain, draw, step)` and contain coherent paths. `state_interval()` is a pointwise
equal-tailed latent-state posterior credible interval. `interval()` is a pointwise
equal-tailed posterior-predictive interval for future observations. The latter
integrates parameter uncertainty, terminal-state uncertainty, future process noise,
and observation noise. It is not a simultaneous trajectory band.

`NaN` retains a missing time step and infinities are rejected. Fitting requires at
least two finite observations. This specialized model assumes equally spaced scalar
Gaussian observations. Add known covariates with `fit(..., exog=X,
coefficient_prior=GaussianCoefficientPrior(...))` and supply future `exog` to the
returned regression fit. See [regression and Fourier forecasting](../regression-forecasting.md).
Irregular timestamps are not modeled automatically. Gibbs output remains finite
MCMC output, so inspect multiple-chain convergence and effective sample sizes rather
than treating it as an analytic posterior.

### `BayesianLocalLevelFit`

```py
class rmc.BayesianLocalLevelFit

BayesianLocalLevelFit.diagnostics()
BayesianLocalLevelFit.forecast(steps, seed=None)
BayesianLocalLevelFit.get_samples()
BayesianLocalLevelFit.get_samples_2d()
BayesianLocalLevelFit.summary()
BayesianLocalLevelFit.to_arviz()
BayesianLocalLevelFit.warnings()
```

From `BayesianLocalLevel.fit()`. `forecast()` returns a
[`BayesianForecastResult`](#bayesianforecastresult). The draws have the keys
`process_variance`, `observation_variance`, `process_sd`, `observation_sd` and
`terminal_level`, the level at the last time. It has the attributes `chains`, `draws`,
`warmup`, `thin`, `time_count`, `observed_count`, `default_forecast_seed` and
`sampler_stats` of [every fit](#arguments-and-members-they-share).

### `BayesianForecastResult`

```py
class rmc.BayesianForecastResult

BayesianForecastResult.interval(level=0.95)
BayesianForecastResult.observation_quantile(probability)
BayesianForecastResult.state_interval(level=0.95)
BayesianForecastResult.state_quantile(probability)
```

The forecast of a local level. Besides the members of
[every forecast](#arguments-and-members-they-share) (`observation_samples`,
`mean_samples`, `observation_mean`, `chains`, `draws`, `steps`, `interval_kind`,
`uncertainty_kind`) it has the latent level: `state_samples`, shaped `(chain, draw, step)`,
its mean `state_mean`, `state_quantile()`, and `state_interval()`, a credible interval for
the level that leaves observation noise out.

## Seasonal local level

### `BayesianSeasonalLocalLevel`

```py
rmc.BayesianSeasonalLocalLevel(
    period, level_variance_prior, seasonal_variance_prior, observation_variance_prior,
    initial_level=0.0, initial_seasonal_effects=None, initial_level_variance=100.0,
    initial_seasonal_variance=10.0, observation_noise="iid", ma_coefficient_prior=None,
)

BayesianSeasonalLocalLevel.fit(
    observations, chains=4, draws=1000, warmup=500, thin=1, seed=42, *, exog=None,
    coefficient_prior=None,
)
BayesianSeasonalLocalLevel.fit_batch(
    observations, ids, *, models=None, exog=None, coefficient_priors=None, chains=4,
    draws=1000, warmup=None, thin=None, seed=42, threads=1, chunk_size=64,
    errors="raise",
)
```

`BayesianSeasonalLocalLevel` adds one stochastic sum-to-zero dummy-seasonal component
to a stochastic local level. The level, seasonal, and observation variances have explicit
inverse-gamma priors. Each takes one slice step per sweep with the latent states
integrated out, and a retained draw then samples the terminal state jointly.

- `period`: time steps in one cycle, at least 2.
- `level_variance_prior`, `seasonal_variance_prior`, `observation_variance_prior`: each an
  [`InverseGammaPrior`](#inversegammaprior).
- `initial_level`, `initial_level_variance`: the prior of the level before the first
  observation.
- `initial_seasonal_effects`: `None` for zeros, or `period` values that sum to zero.
- `initial_seasonal_variance`: the prior variance of each of those effects.
- `observation_noise`: `"iid"` or `"ma1"`.
- `ma_coefficient_prior`: a [`ShiftedBetaPrior`](#shiftedbetaprior), only with `"ma1"`,
  where `None` means `ShiftedBetaPrior(2.0, 2.0)`.

`period`, `initial_seasonal_effects`, `observation_noise` and `ma_coefficient_prior` are
readable as attributes. `fit()` returns a
[`BayesianSeasonalLocalLevelFit`](#bayesianseasonallocallevelfit), or a
[`BayesianRegressionFit`](#bayesianregressionfit) with `exog`. `fit_batch()` is under
[independent batches](#independent-batches).

```python
model = rmc.BayesianSeasonalLocalLevel(
    period=12,
    level_variance_prior=rmc.InverseGammaPrior(3.0, 2.0),
    seasonal_variance_prior=rmc.InverseGammaPrior(3.0, 1.0),
    observation_variance_prior=rmc.InverseGammaPrior(3.0, 8.0),
    initial_level=100.0,
    initial_seasonal_effects=np.zeros(12),
    initial_level_variance=25.0,
    initial_seasonal_variance=9.0,
)
fit = model.fit(y, chains=4, draws=1000, warmup=500, seed=42)
forecast = fit.forecast(steps=12, seed=43)
lower, upper = forecast.interval(0.95)
cumulative_lower, cumulative_upper = forecast.cumulative_interval(0.95)
```

The initial seasonal vector is one cycle in forecast order and must sum to zero.
`forecast.level_samples`, `seasonal_samples`, `observation_samples`, and
`cumulative_observation_samples` have shape `(chain, draw, step)`. Cumulative paths are
formed inside each posterior draw before quantiles are calculated.

The fitted model is equally spaced, scalar, Gaussian, and single-seasonal. Seasonal
innovations preserve structural identification but do not force every realized rolling
cycle to sum exactly to zero. Missing values retain their time positions. Fitting
requires three finite observations, one per inferred variance, with no full-cycle
minimum. Short histories can be
strongly sensitive to initial-state and variance priors. The regression extension and
`fourier_design` provide a smaller harmonic model for long periods.

#### Correlated observation noise

Pass `observation_noise="ma1"` when neighboring errors are correlated, for example
when part of a measurement error or a one-off shock spills into the next period. Each error is then `e[t] = eps[t] + theta * eps[t-1]`, where `eps[t]` is
independent `Normal(0, observation_variance)` and `theta` lies in (-1, 1). The default,
`observation_noise="iid"`, is the model above.

```python
import numpy as np
import rustmc as rmc

# A quarterly series whose errors are eps[t] + 0.5 eps[t - 1].
rng = np.random.default_rng(7)
level, effects, previous, y = 10.0, [1.0, -0.5, -0.8], rng.normal(0, 0.5), []
for t in range(120):
    level += rng.normal(0, 0.1)
    effect = -sum(effects) + rng.normal(0, 0.05)
    effects = [effect] + effects[:-1]
    innovation = rng.normal(0, 0.5)
    y.append(level + effect + innovation + 0.5 * previous)
    previous = innovation
y = np.asarray(y)

model = rmc.BayesianSeasonalLocalLevel(
    period=4,
    level_variance_prior=rmc.InverseGammaPrior(3.0, 0.02),
    seasonal_variance_prior=rmc.InverseGammaPrior(3.0, 0.005),
    observation_variance_prior=rmc.InverseGammaPrior(3.0, 0.5),
    initial_level=10.0,
    initial_level_variance=4.0,
    observation_noise="ma1",
    ma_coefficient_prior=rmc.ShiftedBetaPrior(2.0, 2.0),
)
fit = model.fit(y, chains=4, draws=1000, warmup=500, seed=42)
theta = fit.get_samples_2d()["ma_coefficient"]
print(theta.mean(), np.quantile(theta, [0.05, 0.95]))  # about 0.39, [0.20, 0.57]
lower, upper = fit.forecast(steps=4, seed=43).interval(0.9)
```

`ShiftedBetaPrior(alpha, beta)` is the prior on `theta`: `(theta + 1) / 2` follows a
`Beta(alpha, beta)` distribution. Both shapes must be finite, at least 1 and at most
1e6. The sampler cannot represent a `theta` within about 1e-16 of -1 or 1, so it would
lose any prior mass there. A shape below 1 puts unbounded density at an end, and a huge
shape against a small one piles the mass there (`ShiftedBetaPrior(1e20, 1)` has almost
all of it within 1e-19 of 1). With both shapes in range, the mass that close to the ends
is at most about 1e-10. The default, `ShiftedBetaPrior(2.0, 2.0)`, has density proportional to `1 - theta^2`: mean 0,
standard deviation 0.45, a central 90% interval of about (-0.73, 0.73), and zero
density at the non-invertible ends. Raise `alpha` to favor positive correlation and
`beta` to favor negative.

Under `"ma1"`, `observation_variance` is the variance of `eps[t]`, not of `e[t]`; the
error variance is `observation_variance * (1 + theta^2)`. The noise before the first
observation, `eps[-1]`, is drawn from the same distribution as the others.
`get_samples_2d()`, `summary()`, `diagnostics()` and `to_arviz()` add
`ma_coefficient` and `terminal_noise_innovation`, the last `eps` of the history.

Forecast paths continue the noise. The first future error is
`eps[T] + theta * eps[T-1]`, so it is correlated with the last in-sample innovation;
later errors use the path's own simulated `eps`. `forecast.mean_samples` is the level
plus the seasonal effect, plus `theta * eps[T-1]` at the first step only, because that
part of the first error is already known given the draw. Intervals, cumulative paths,
`ForecastDraws`, backtests and batches use these paths unchanged.

The `"ma1"` sampler integrates the states out, as the default one does,
with a square-root Kalman filter on the state augmented by `eps`, which keeps its
precision when some variances are many orders of magnitude below others (within the
limits under "Precision limits" below), and updates the three variances and `theta` one
at a time with slice steps on that marginal likelihood. Each retained draw then samples the terminal state and `eps[T-1]` jointly.
`sampler_stats["sampler"]` names which ran. The default does the same for its three
variances with a smaller state. On series simulated with `theta` 0.4, at periods 4 and
12 with 200 and 1000 points and period 24 with 200, the MA(1) fit took 1.3 to 1.5 times
as long (median of three fits, wall clock on a heavily shared machine, so rough).

`benchmarks/seasonal_ma1_validation.py` fits 24 simulated series (`theta` of -0.6, 0,
0.4 and 0.8, 200 and 1000 points, three seeds, each series from its own random
stream) with 4 chains of 300 warmup and 500 draws. The central 90% intervals covered
the truth in 22 of 24 fits for `theta`, `level_variance` and `observation_variance`,
and in 18 for `seasonal_variance`, whose `InverseGamma(2, 0.001)` prior has its mode
at 0.00033 against a true 0.005; the benchmark did not separate prior pull from other
causes. Mixing was slowest at `theta` -0.6, where `theta` and `observation_variance`
had bulk ESS of 148 to 497 of 2000 draws and R-hat up to 1.032 and 1.028, enough to
raise the fit's R-hat warning. At the other three values every parameter's R-hat was
at most 1.010 and its bulk ESS at least 466. Treat an R-hat warning on `theta` as real and run longer chains.

The same script checks forecasts. With every parameter and the initial state drawn
from the model's own prior, 600 series of 120 points, the pointwise 90% interval
covered 0.910, 0.902, 0.895 and 0.917 of the next four values (Monte Carlo standard
error 0.012). That checks calibration averaged over the prior; an interval that
ignored the data entirely would pass it too, so it says nothing about sharpness. On
400 series each with fixed `theta` of 0.8, -0.6 and 0.4 and the recovery check's
priors, the two options covered 0.848 to 0.912 across the horizons, with standard
errors of 0.014 to 0.018; most figures were below the nominal 0.90, and the lowest,
MA(1) at `theta` 0.8 and the third step, was 2.9 standard errors below it. The two
options were scored on the same series, and the script does not compute a paired
comparison, so these numbers do not show either option covering better. At `theta`
0.8 the MA(1) one-step interval was 10% narrower (mean width 2.33 against 2.60).

Limitations: `"ma1"` cannot be combined with `exog`, in `fit` or `fit_batch`, because
the regression extension assumes independent errors. Only one lag is supported. A fit
needs at least three observed values, two of them neighbors: errors two or more steps
apart share no `eps`, so when every observed value is isolated by missing ones the
likelihood is the same at `theta` and `-theta`, and the fit raises `ValueError`. A series
with only one neighboring pair is accepted, but nothing here shows that one pair, or a
few, identify `theta`; compare its posterior with its prior. With
`theta` near -1 or 1 the error process is close to non-invertible and `theta` is weakly
identified. Draws always lie strictly inside (-1, 1), and the default prior, which is
zero at -1 and 1, keeps them away from both.

Precision limits. The filter and the forecast work in double precision, and three cases
lose it.

- Variances far below the initial ones, with part of the state unobserved. When the
  level, seasonal and observation variances are roughly 27 or more orders of magnitude
  below `initial_level_variance` and `initial_seasonal_variance`, and the observed
  values leave some combination of the level and seasonal states unobserved (for
  example, only some phases of the cycle are ever observed), rounding in the filter acts
  like a spurious observation of that combination. With period 4, the series
  `[0, 0, nan, nan]` repeated four times, the default initial variances, all three
  variances fixed at 1e-40 and `theta` 0.5, the filter's log likelihood is 248.21
  against 258.45 from exact rational arithmetic. It agrees to 1e-11 at variances of
  1e-20 and is off by 0.026 at 1e-30. With period 7, initial variances of 1e20 and the series
  `[0, 0, nan, nan, nan, nan, nan]` repeated three times, the error is 3.7 at variances
  of 1e-13, 0.17 at 1e-11, 0.002 at 1e-9 and 3e-5 at 1e-7. A fit then understates the
  uncertainty in the unobserved combination. The fit below gives the terminal level a
  posterior standard deviation of about 0.00006, where exact conditioning at variances
  of 1e-40 gives 1.80:

  ```python
  ig = rmc.InverseGammaPrior(4.0, 3e-40)
  model = rmc.BayesianSeasonalLocalLevel(4, ig, ig, ig, observation_noise="ma1")
  y = np.array([0.0, 0.0, np.nan, np.nan] * 4)
  fit = model.fit(y, chains=1, warmup=1000, draws=1000, seed=16)
  print(fit.get_samples_2d()["terminal_level"].std())
  ```

- Shocks below the state's rounding step. Forecast paths add each step's level and
  seasonal shocks to the simulated state, and a shock smaller than the state's last
  digit disappears. With period 3, `[0, 0, nan]` repeated four times and the priors
  above, every one-step level draw equaled its terminal level and every one-step level
  plus seasonal effect was exactly 0, so the 90% observation interval, about
  [-1.5, 1.5] x 1e-20, reflects only the noise. The forecast code is shared by both
  options.
- Data far from `initial_level`. The filter measures the level from `initial_level`: it
  subtracts it from each observation before anything else and adds it back to the
  terminal level, so moving the data and `initial_level` together does not change the
  likelihood. Data far from `initial_level` lose the digits that distance costs, so set
  it near the data.

### `BayesianSeasonalLocalLevelFit`

```py
class rmc.BayesianSeasonalLocalLevelFit

BayesianSeasonalLocalLevelFit.diagnostics()
BayesianSeasonalLocalLevelFit.forecast(steps, seed=None)
BayesianSeasonalLocalLevelFit.get_samples()
BayesianSeasonalLocalLevelFit.get_samples_2d()
BayesianSeasonalLocalLevelFit.summary()
BayesianSeasonalLocalLevelFit.to_arviz()
BayesianSeasonalLocalLevelFit.warnings()
```

From `BayesianSeasonalLocalLevel.fit()`. `forecast()` returns a
[`BayesianSeasonalForecast`](#bayesianseasonalforecast). The draws have the keys
`level_variance`, `seasonal_variance`, `observation_variance`, `level_sd`, `seasonal_sd`,
`observation_sd`, `terminal_level` and `terminal_seasonal`, the level and the seasonal
effect at the last time, and with `"ma1"` also `ma_coefficient` and
`terminal_noise_innovation`. The attributes are `period`, `observation_noise` and those of
[every fit](#arguments-and-members-they-share): `chains`, `draws`, `warmup`, `thin`,
`time_count`, `observed_count`, `default_forecast_seed` and `sampler_stats`.

### `BayesianSeasonalForecast`

```py
class rmc.BayesianSeasonalForecast

BayesianSeasonalForecast.cumulative_interval(level=0.95)
BayesianSeasonalForecast.cumulative_observation_quantile(probability)
BayesianSeasonalForecast.interval(level=0.95)
BayesianSeasonalForecast.level_quantile(probability)
BayesianSeasonalForecast.observation_quantile(probability)
BayesianSeasonalForecast.seasonal_quantile(probability)
```

The forecast of a seasonal local level. Besides the members of
[every forecast](#arguments-and-members-they-share) (`observation_samples`,
`mean_samples`, `observation_mean`, `chains`, `draws`, `steps`, `interval_kind`,
`uncertainty_kind`) it has:

| Member | Description |
|---|---|
| `level_samples`, `seasonal_samples` | Draws of the two latent parts, `(chain, draw, step)` |
| `level_mean`, `seasonal_mean` | Their means, `(step,)` |
| `level_quantile()`, `seasonal_quantile()` | Their quantiles at each step, `(step,)` |
| `cumulative_observation_samples` | Running total of the future observations within each path, `(chain, draw, step)` |
| `cumulative_observation_mean`, `cumulative_observation_quantile()` | Its mean and quantiles, `(step,)` |
| `cumulative_interval()` | Central posterior-predictive interval of the total through each step |

## Local linear trend

### `BayesianLocalLinearTrend`

```py
rmc.BayesianLocalLinearTrend(
    level_variance_prior, slope_variance_prior, observation_variance_prior,
    initial_level=0.0, initial_slope=0.0, initial_level_variance=100.0,
    initial_slope_variance=10.0, initial_level_slope_covariance=0.0,
)

BayesianLocalLinearTrend.fit(
    observations, chains=4, draws=1000, warmup=500, thin=1, seed=42, *, exog=None,
    coefficient_prior=None,
)
BayesianLocalLinearTrend.fit_batch(
    observations, ids, *, models=None, exog=None, coefficient_priors=None, chains=4,
    draws=1000, warmup=None, thin=None, seed=42, threads=1, chunk_size=64,
    errors="raise",
)
```

`BayesianLocalLinearTrend` fits the two-state structural model

```text
[level[-1], slope[-1]] ~ Normal(initial_mean, initial_covariance)
level[t] = level[t-1] + slope[t-1] + Normal(0, level_variance)
slope[t] = slope[t-1] + Normal(0, slope_variance)
y[t] = level[t] + Normal(0, observation_variance)
```

All three variance priors are explicit. The initial covariance is configured with level
variance, slope variance, and an optional level/slope covariance and must be strictly
positive definite.

- `level_variance_prior`, `slope_variance_prior`, `observation_variance_prior`: each an
  [`InverseGammaPrior`](#inversegammaprior).
- `initial_level`, `initial_level_variance`: the prior of the level before the first
  observation, in units of the series.
- `initial_slope`, `initial_slope_variance`: the same for the slope, in units per time
  step.
- `initial_level_slope_covariance`: the prior covariance of the two.

The three priors, `initial_level`, `initial_slope` and the 2 by 2 `initial_covariance` are
readable as attributes. A fit needs at least three finite observations. `fit()` returns a
[`BayesianLocalLinearTrendFit`](#bayesianlocallineartrendfit), or a
[`BayesianRegressionFit`](#bayesianregressionfit) with `exog`. `fit_batch()` is under
[independent batches](#independent-batches).

```python
model = rmc.BayesianLocalLinearTrend(
    level_variance_prior=rmc.InverseGammaPrior(3.0, 0.24),
    slope_variance_prior=rmc.InverseGammaPrior(3.0, 0.04),
    observation_variance_prior=rmc.InverseGammaPrior(3.0, 0.70),
    initial_level=0.0,
    initial_slope=0.0,
    initial_level_variance=4.0,
    initial_slope_variance=1.0,
)
fit = model.fit(y, chains=4, draws=1000, warmup=500, thin=1, seed=42)
forecast = fit.forecast(steps=12, seed=43)
predictive_lower, predictive_upper = forecast.interval(0.95)
level_lower, level_upper = forecast.level_interval(0.95)
slope_lower, slope_upper = forecast.slope_interval(0.95)
```

Level, slope, and observation samples each have shape `(chain, draw, step)` and belong
to the same coherent paths. `interval()` is the observation posterior-predictive
interval; `level_interval()` and `slope_interval()` summarize the latent states. The
process innovations are independent (diagonal process covariance). `NaN` retains a
scheduled missing time point. Variance components can be weakly identified near zero,
so inspect multi-chain convergence.

The sampler integrates the states out. Each sweep updates the level, slope and
observation variances in turn, each by one slice-sampling step on its conditional
given the other two, with the likelihood computed exactly by a Kalman filter. Each
retained draw then samples the terminal level and slope from their filtered
distribution.

Up to 0.13.0 the sampler drew the whole state path and then each variance given
those states, and mixed slowly. On simulated series in five regimes and two lengths,
fitted with 4 chains, 300 warmup and 500 draws, the level variance's worst R-hat in
each setting was 1.06 to 2.06, and its smallest bulk ESS 6 to 58 out of 2000 draws.
On the same series no variance's R-hat now exceeds 1.008, and the smallest bulk ESS
in each setting, over the three variances, is 388 to 1538. A fit takes about twice as long. The level variance
mixes least well in the balanced regime at 1000 points and when the observation
variance is near zero, where its smallest bulk ESS is 388 to 479.

`fit(..., exog=X)` uses the joint regression sampler, which updates the variances the
same way with the coefficients integrated out as well (see
[state-variance mixing](results.md#state-variance-mixing)). `benchmarks/llt_variance_mixing.py`
reproduces these numbers.

### `BayesianLocalLinearTrendFit`

```py
class rmc.BayesianLocalLinearTrendFit

BayesianLocalLinearTrendFit.diagnostics()
BayesianLocalLinearTrendFit.forecast(steps, seed=None)
BayesianLocalLinearTrendFit.get_samples()
BayesianLocalLinearTrendFit.get_samples_2d()
BayesianLocalLinearTrendFit.summary()
BayesianLocalLinearTrendFit.to_arviz()
BayesianLocalLinearTrendFit.warnings()
```

From `BayesianLocalLinearTrend.fit()`. `forecast()` returns a
[`BayesianTrendForecast`](#bayesiantrendforecast). The draws have the keys
`level_variance`, `slope_variance`, `observation_variance`, `level_sd`, `slope_sd`,
`observation_sd`, `terminal_level` and `terminal_slope`. It has the attributes `chains`,
`draws`, `warmup`, `thin`, `time_count`, `observed_count`, `default_forecast_seed` and
`sampler_stats` of [every fit](#arguments-and-members-they-share).

### `BayesianTrendForecast`

```py
class rmc.BayesianTrendForecast

BayesianTrendForecast.interval(level=0.95)
BayesianTrendForecast.level_interval(level=0.95)
BayesianTrendForecast.level_quantile(probability)
BayesianTrendForecast.observation_quantile(probability)
BayesianTrendForecast.slope_interval(level=0.95)
BayesianTrendForecast.slope_quantile(probability)
```

The forecast of a local linear trend. Besides the members of
[every forecast](#arguments-and-members-they-share) (`observation_samples`,
`mean_samples`, `observation_mean`, `chains`, `draws`, `steps`, `interval_kind`,
`uncertainty_kind`) it has the two latent parts: `level_samples` and `slope_samples`, shaped
`(chain, draw, step)`, their means `level_mean` and `slope_mean`, `level_quantile()` and
`slope_quantile()`, and the credible intervals `level_interval()` and `slope_interval()`.

## Regression on known predictors

### `BayesianRegressionFit`

```py
class rmc.BayesianRegressionFit

BayesianRegressionFit.diagnostics()
BayesianRegressionFit.forecast(steps, seed=None, *, exog=None)
BayesianRegressionFit.get_samples()
BayesianRegressionFit.get_samples_2d()
BayesianRegressionFit.summary()
BayesianRegressionFit.to_arviz()
BayesianRegressionFit.warnings()
```

What `fit(..., exog=X, coefficient_prior=...)` of the three models above returns. The guide
is [regression and calendar seasonality](../regression-forecasting.md).

`forecast()` needs `exog`, the predictors of the future times shaped `(steps, feature)`
with the columns in training order; without it, or with another number of rows, it raises
[`InferenceError`](exceptions.md#inferenceerror). The predictors are taken as known: the
forecast does not include uncertainty about them. It returns a
[`BayesianRegressionForecast`](#bayesianregressionforecast).

The draws have the variances of the model, under the names its fit without predictors uses,
`coefficients`, shaped `(chain, draw, feature)`, and `terminal_state`, shaped `(chain, draw,
state)`. There are no standard-deviation keys. It has the attributes `chains`, `draws`,
`warmup`, `thin`, `time_count`, `observed_count`, `default_forecast_seed` and
`sampler_stats` of [every fit](#arguments-and-members-they-share).

### `BayesianRegressionForecast`

```py
class rmc.BayesianRegressionForecast

BayesianRegressionForecast.cumulative_interval(level=0.95)
BayesianRegressionForecast.cumulative_observation_interval(probability=0.9)
BayesianRegressionForecast.interval(level=0.95)
BayesianRegressionForecast.observation_interval(probability=0.9)
```

The forecast of a model with predictors, given those predictors. Besides the members of
[every forecast](#arguments-and-members-they-share) (`observation_samples`,
`mean_samples`, `observation_mean`, `chains`, `draws`, `steps`, `interval_kind`,
`uncertainty_kind`) it has:

| Member | Description |
|---|---|
| `regression_samples` | Draws of the contribution of the predictors, `(chain, draw, step)` |
| `level_samples`, `state_samples` | Draws of the level, the same shape, under two names |
| `slope_samples`, `seasonal_samples` | Draws of the slope or the seasonal effect. Reading one the model does not have raises [`InferenceError`](exceptions.md#inferenceerror) |
| `cumulative_observation_samples`, `cumulative_observation_mean` | Running total of the future observations within each path, and its mean at each step |
| `cumulative_interval(level=0.95)` | Central posterior-predictive interval of the total through each step |
| `observation_interval(probability=0.9)`, `cumulative_observation_interval(probability=0.9)` | The same two intervals as `interval()` and `cumulative_interval()`, with another default level |

## Autoregression

### `BayesianAutoRegression`

```py
rmc.BayesianAutoRegression(order, prior)

BayesianAutoRegression.fit(observations, chains=4, draws=1000, seed=42)
BayesianAutoRegression.fit_batch(
    observations, ids, *, models=None, exog=None, coefficient_priors=None, chains=4,
    draws=1000, warmup=None, thin=None, seed=42, threads=1, chunk_size=64,
    errors="raise",
)
```

`BayesianAutoRegression(order=p)` and its shorter alias `BayesianAR` fit any positive
caller-selected order under the conditional Gaussian likelihood

```text
y[t] = intercept + phi[1] y[t-1] + ... + phi[p] y[t-p] + epsilon[t]
epsilon[t] ~ Normal(0, innovation_variance)
```

The explicit conjugate prior is

```text
innovation_variance ~ InverseGamma(variance_shape, variance_scale)
coefficients | innovation_variance
    ~ Normal(coefficient_mean, innovation_variance * coefficient_precision^-1)
```

Coefficients are always `[intercept, lag_1, ..., lag_p]`.

- `order`: the number of lags `p`, at least 1. Readable as an attribute, as is `prior`.
- `prior`: a [`NormalInverseGammaPrior`](#normalinversegammaprior) with `p + 1`
  coefficients.

`fit()` returns a [`BayesianARFit`](#bayesianarfit). It has no `warmup`, `thin` or `exog`,
and refuses missing values. `fit_batch()` is under
[independent batches](#independent-batches) and raises `ValueError` for `warmup` or
`thin`.

```python
order = 3
prior = rmc.NormalInverseGammaPrior(
    coefficient_mean=np.zeros(order + 1),
    coefficient_precision=np.eye(order + 1) * 0.05,
    variance_shape=2.5,
    variance_scale=0.2,
)
model = rmc.BayesianAutoRegression(order=order, prior=prior)
fit = model.fit(y, chains=4, draws=1000, seed=42)
forecast = fit.forecast(steps=12, seed=43)
lower, upper = forecast.interval(0.95)
```

This is a directly observed AR(p), distinct from the latent
`LinearGaussianStateSpace.stationary_ar1()` model with separate process and measurement
noise. The conjugate posterior draws are independent, so there is no warmup or thinning.
`fit.get_samples_2d()` returns `coefficient` with shape `(chain, draw, p + 1)` and
innovation variance/standard deviation with shape `(chain, draw)`; `fit.get_samples()`
merges the chain and draw axes, so `coefficient` is `(chain * draw, p + 1)`. Forecast observation and recursive
conditional-mean paths have shape `(chain, draw, step)`.

The likelihood conditions on the first `p` observations. Input must be complete, finite,
equally spaced, and longer than `p`. Coefficient draws are not restricted to the
stationary region and are never silently clipped; explosive recursive draws return a
numerical error. `interval()` is a pointwise equal-tailed posterior-predictive interval,
not a simultaneous path band.

### `BayesianAR`

```py
rmc.BayesianAR(order, prior)
```

The same class as [`BayesianAutoRegression`](#bayesianautoregression), under a shorter name.

### `BayesianARFit`

```py
class rmc.BayesianARFit

BayesianARFit.diagnostics()
BayesianARFit.forecast(steps, seed=None)
BayesianARFit.get_samples()
BayesianARFit.get_samples_2d()
BayesianARFit.summary()
BayesianARFit.to_arviz()
BayesianARFit.warnings()
```

From `BayesianAutoRegression.fit()`. `forecast()` returns a
[`BayesianARForecast`](#bayesianarforecast). The draws have the keys `coefficient`, shaped
`(chain, draw, p + 1)` with the intercept first, `innovation_variance` and
`innovation_sd`. The attributes are `order`, `regression_count` (the `time_count - p`
observations the likelihood uses), `seed`, `time_count`, `chains`, `draws`,
`default_forecast_seed` and `sampler_stats`. `diagnostics()` names the coefficients
`intercept`, `lag_1` and so on.

### `BayesianARForecast`

```py
class rmc.BayesianARForecast

BayesianARForecast.conditional_mean_interval(level=0.95)
BayesianARForecast.conditional_mean_quantile(probability)
BayesianARForecast.interval(level=0.95)
BayesianARForecast.observation_quantile(probability)
```

The forecast of an autoregression. It has the members of
[every forecast](#arguments-and-members-they-share): `observation_samples`,
`mean_samples`, `observation_mean`, `chains`, `draws`, `steps`, `interval_kind` and
`uncertainty_kind`. `conditional_mean_samples` is another name for `mean_samples`: the mean
of each step given the coefficients and the path up to that step. `conditional_mean` is its
average over the draws, and `conditional_mean_quantile()` and `conditional_mean_interval()`
its quantiles and central interval, `(step,)` each. That interval is about the conditional
mean, not about an observation.

## Hierarchical mean

### `BayesianHierarchicalMean`

```py
rmc.BayesianHierarchicalMean(
    group_variance_prior, program_variance_prior, observation_variance_prior,
    population_mean_prior=0.0, population_variance_prior=100.0,
)

BayesianHierarchicalMean.fit(
    series, group_index, program_names=None, group_names=None, chains=4, draws=1000,
    warmup=500, thin=1, seed=42,
)
```

`BayesianHierarchicalMean` fits all supplied programs in one posterior:

```text
population_mean ~ Normal(population_mean_prior, population_variance_prior)
group_mean[g] ~ Normal(population_mean, group_variance)
program_mean[p] ~ Normal(group_mean[group_index[p]], program_variance)
y[p, t] ~ Normal(program_mean[p], observation_variance)
```

The three variances have explicit `InverseGammaPrior(shape, scale)` priors. The
specialized conjugate Gibbs kernel draws exact full conditionals, so it does not send
NUTS/HMC through the funnel geometry of a centered hierarchy. Centered Gibbs chains can
still be highly autocorrelated when a variance component approaches zero. This remains
finite MCMC: use multiple chains and inspect `fit.summary()` or `fit.diagnostics()` for
rank-normalized R-hat, bulk/tail ESS, and MCSE, especially with few groups or sparse
programs.

- `group_variance_prior`, `program_variance_prior`, `observation_variance_prior`: each an
  [`InverseGammaPrior`](#inversegammaprior).
- `population_mean_prior`, `population_variance_prior`: the normal prior of the population
  mean, in units of the series and those units squared.

The five are readable as attributes. Arguments of `fit()` that other models do not have:

- `series`: a list with one 1-D array per program, which may differ in length.
- `group_index`: one integer per program, its group, using every number from 0 up to the
  number of groups less 1.
- `program_names`, `group_names`: unique names, or `None` for `program_0` and so on, and
  `group_0` and so on.

`fit()` returns a [`BayesianHierarchicalMeanFit`](#bayesianhierarchicalmeanfit).

```python
model = rmc.BayesianHierarchicalMean(
    group_variance_prior=rmc.InverseGammaPrior(3.0, 20.0),
    program_variance_prior=rmc.InverseGammaPrior(3.0, 10.0),
    observation_variance_prior=rmc.InverseGammaPrior(3.0, 25.0),
    population_mean_prior=100.0,
    population_variance_prior=400.0,
)
fit = model.fit(
    [program_a, program_b, program_c],
    group_index=[0, 0, 1],
    program_names=["a", "b", "c"],
    group_names=["division-a", "division-b"],
    chains=4,
    warmup=500,
    draws=1_000,
    seed=42,
)
forecast = fit.forecast(steps=12, seed=43)
```

Series are genuinely ragged and each may contain one or more finite observations.
`NaN` positions are ignored by the likelihood, infinities are rejected, and input
program order is preserved. Conditional on the variance draws, the program posterior
mean weights its sample mean by
`n * program_variance / (n * program_variance + observation_variance)`. A one-point
program therefore receives more groupward shrinkage than an otherwise comparable long
program. How strongly either program leans on its group depends on the learned ratio of
program to observation variance; the shrinkage strength is inferred rather than manually
assigned.

`fit.get_samples_2d()` returns scalar population/variance/standard-deviation arrays
shaped `(chain, draw)`, group means shaped `(chain, draw, group)`, and program means
shaped `(chain, draw, program)`. `fit.get_samples()` returns the same arrays with the
chain and draw axes merged, chains concatenated. `time_counts`, `observed_counts`, `group_index`,
`program_names`, and `group_names` preserve the ragged hierarchy metadata.
Hierarchical validation and numerical failures raise `InferenceError`, which subclasses
`ValueError`.

Forecast `state_samples` and `observation_samples` have shape
`(chain, draw, program, step)`. Selecting `[:, :, program, :]` produces the same
`(chain, draw, step)` layout as other fitted forecast objects. Rollups must be formed
inside each joint draw:

```python
company_draws = forecast.observation_samples.sum(axis=2)
division_draws = forecast.group_observation_samples  # chain, draw, group, step
assert np.array_equal(company_draws, forecast.total_observation_samples)
```

Forecast storage is contiguous per posterior draw and does not retain a redundant copy
of the static state at every step. To fail predictably instead of risking process OOM,
one fit is limited to 50 million retained parameter values and one forecast call to 25
million materialized observation values. Refit with fewer retained chains/draws, or
reduce the forecast horizon, if a guard is reached.

`BayesianHierarchicalMean` pools a static intercept only. Time ordering does not affect
the fit, and future observations are conditionally iid around each program mean. For a
pooled level that moves over time, see `BayesianHierarchicalDynamicRegression` in
[dynamic GLMs](../dynamic-glm.md). This model does not
pool trends or seasonal shapes and is not a stochastic local-level model. A common
within-program observation variance and shared group/program variances are assumed;
variance priors can materially influence singleton programs and weakly populated groups.

### `BayesianHierarchicalMeanFit`

```py
class rmc.BayesianHierarchicalMeanFit

BayesianHierarchicalMeanFit.diagnostics()
BayesianHierarchicalMeanFit.forecast(steps, seed=None)
BayesianHierarchicalMeanFit.get_samples()
BayesianHierarchicalMeanFit.get_samples_2d()
BayesianHierarchicalMeanFit.summary()
BayesianHierarchicalMeanFit.warnings()
```

From `BayesianHierarchicalMean.fit()`. `forecast()` returns a
[`BayesianHierarchicalForecast`](#bayesianhierarchicalforecast). The draws have the keys
`population_mean`, `group_variance`, `program_variance`, `observation_variance`,
`group_sd`, `program_sd`, `observation_sd`, `group_mean` and `program_mean`. There is no
`to_arviz()`.

`program_count` and `group_count` are the sizes of the hierarchy, and `program_names`,
`group_names` and `group_index` describe it. `time_counts` and `observed_counts` have the
length and the number of observed values of each series, and `total_observed_count` the sum
of the latter. `inference_method` is `"conjugate_gibbs"`. `chains`, `draws`, `warmup`,
`thin`, `default_forecast_seed` and `sampler_stats` are as on
[every fit](#arguments-and-members-they-share).

### `BayesianHierarchicalForecast`

```py
class rmc.BayesianHierarchicalForecast

BayesianHierarchicalForecast.interval(level=0.95)
BayesianHierarchicalForecast.observation_quantile(probability)
BayesianHierarchicalForecast.state_interval(level=0.95)
BayesianHierarchicalForecast.state_quantile(probability)
```

The joint forecast of every program. Its arrays have a program axis before the steps.

| Member | Description |
|---|---|
| `observation_samples` | Draws of the future observations, `(chain, draw, program, step)` |
| `state_samples`, `mean_samples` | Draws of each program's mean at each step, the same shape. The mean does not change over the steps |
| `group_observation_samples` | Total of each group's programs within each draw, `(chain, draw, group, step)` |
| `total_observation_samples` | Total of all programs within each draw, `(chain, draw, step)` |
| `observation_mean`, `state_mean` | Means over the draws, `(program, step)` |
| `observation_quantile()`, `state_quantile()` | Quantiles, `(program, step)` |
| `interval()` | Central posterior-predictive interval of each program's future observations, two `(program, step)` arrays |
| `state_interval()` | Central credible interval of each program's mean, the same shapes |
| `program_count`, `group_count`, `program_names`, `group_names`, `group_index` | The hierarchy, as on the fit |
| `chains`, `draws`, `steps`, `interval_kind`, `uncertainty_kind` | As on [every forecast](#arguments-and-members-they-share) |

[`reconcile`](decisions-and-reconciliation.md#reconcile) accepts it directly.

## Independent batches

`fit_batch()` fits one model to many series, each on its own. `BayesianLocalLevel`,
`BayesianSeasonalLocalLevel`, `BayesianLocalLinearTrend`, `BayesianAutoRegression` and
`BayesianHurdleLogNormal` have it. The guide is
[independent batches](../forecast-batches.md).

- `observations`: a list of 1-D arrays, one for each cell, which may differ in length.
- `ids`: one unique string per cell.
- `models`: `None`, or one model per cell, to give cells their own priors. A cell can have
  any of the five classes, whatever the class the call is made on.
- `exog`, `coefficient_priors`: `None`, or a list with one design and one prior per cell,
  or `None` in both for a cell without predictors. An autoregression or hurdle cell with
  predictors fails with [`InferenceError`](exceptions.md#inferenceerror).
- `warmup`, `thin`: `None` for 500 and 1.
- `seed`: the seed of each cell is `forecast_cell_seed(seed, id)`, so it does not depend on
  the other cells or their order.
- `threads`: cells fitted at the same time, 1 to 4,096. The draws do not depend on it.
- `chunk_size`: cells handed to the threads at a time, at least 1.
- `errors`: `"raise"` stops at the first failure and raises it, naming the cell.
  `"collect"` goes on and records it.

Duplicate IDs, lists of different lengths and options out of range raise `ValueError`
whatever `errors` is.

### `ForecastBatchFit`

```py
class rmc.ForecastBatchFit

ForecastBatchFit.diagnostics()
ForecastBatchFit.flagged(ignore=None)
ForecastBatchFit.forecast(
    steps, *, exog=None, seed=None, threads=1, chunk_size=64, errors="raise",
)
ForecastBatchFit.warnings()
```

| Member | Description |
|---|---|
| `ids` | The cell IDs, in the order given |
| `results` | The fits in that order, `None` for a failed cell |
| `errors` | Dict from the ID of each failed cell to its message |
| `diagnostics()`, `warnings()` | Dict from each ID to the list its fit returns, `None` for a failed cell |
| `flagged(ignore=None)` | IDs of the fitted cells that fail a check; see [fit warnings](results.md#fit-warnings-and-batch-triage) |
| `forecast(steps, ...)` | Forecast every fitted cell and return a [`ForecastBatchForecast`](#forecastbatchforecast) |

`batch[id]` returns the fit of one cell. It raises `KeyError` for an unknown ID and
[`InferenceError`](exceptions.md#inferenceerror), with the message, for a failed cell. In
`forecast()`, `exog` is a list with one future design per cell. Without a `seed` each cell
uses its own fit's `default_forecast_seed`; with one, it uses
`forecast_cell_seed(seed, id, "forecast")`. When a cell of the batch has failed,
`forecast()` raises its error unless you pass `errors="collect"` here too.

### `ForecastBatchForecast`

```py
class rmc.ForecastBatchForecast
```

`ids`, `results` and `errors` are as on [`ForecastBatchFit`](#forecastbatchfit), with
forecasts in place of fits, and `batch[id]` returns one cell's forecast. A cell whose fit
failed has `None` in `results` and its fit's message in `errors`. [`reconcile`](decisions-and-reconciliation.md#reconcile)
accepts it when the IDs are the names of a hierarchy's nodes.
