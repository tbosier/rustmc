# Structural and state-space models

Two layers. A [`StructuralModel`](#structuralmodel) adds up named components, such as a
level, a trend, seasonal harmonics and regressors, and infers their noise variances; its
guide is [structural composition](../structural-forecasting.md). A
[`LinearGaussianStateSpace`](#lineargaussianstatespace) is a Kalman filter for a system
whose parameters you supply, and infers none of them.

## Structural composition

### `StructuralModel`

```py
rmc.StructuralModel(components, observation_variance, student_df=None)

StructuralModel.fit(
    observations, *, exog=None, chains=4, draws=1000, warmup=500, thin=1, seed=42,
    store_states=False,
)
StructuralModel.from_json(value)
StructuralModel.prior_predict(steps, *, exog=None, draws=1000, seed=43)
StructuralModel.to_json()
```

- `components`: a list of [`StructuralComponent`](#structuralcomponent)s with unique,
  nonempty names. The mean of an observation is the sum of their contributions.
- `observation_variance`: a [`VarianceParameter`](#varianceparameter); a fixed one must be
  positive.
- `student_df`: `None` for Gaussian errors, or the fixed degrees of freedom of Student-t
  errors, above 1. `observation_variance` is then the squared scale, not the variance.

`component_names` lists the components in order and `dimension` is the number of latent
states. `to_json()` and `StructuralModel.from_json(value)` save and load the specification.

`fit()` takes the [shared arguments](forecasting-models.md#arguments-and-members-they-share),
without a `coefficient_prior`, because each regression component has its own prior. Its
`exog` is shaped `(time, column)`, with the columns of the regression components in order,
and a missing observation needs its row too. `store_states=True` keeps the latent states at
every time. It needs one finite observation for each inferred variance, and at least one. It
returns a [`StructuralFit`](#structuralfit).

`prior_predict()` simulates `steps` times from the prior alone, from the initial states
onwards, and returns a [`StructuralForecast`](#structuralforecast) with one chain. Its
`uncertainty_kind` is `"parameter_integrated_prior_predictive"`.

The specification raises [`StateSpaceError`](exceptions.md#statespaceerror), and `fit()` and
`prior_predict()` raise [`InferenceError`](exceptions.md#inferenceerror).

### `StructuralComponent`

```py
class rmc.StructuralComponent

StructuralComponent.ar(name, coefficients, innovation, initial_mean, initial_covariance)
StructuralComponent.level(name, innovation, initial_mean, initial_variance)
StructuralComponent.regression(name, initial_mean, initial_covariance, innovations=None)
StructuralComponent.seasonal(name, period, harmonics, innovation, initial_variance)
StructuralComponent.trend(
    name, level_innovation, slope_innovation, initial_mean, initial_covariance,
    damping=1.0,
)
```

One named component. Each static method makes one, and `name` is its only attribute.

| Method | States | Arguments |
|---|---|---|
| `level()` | 1 | `initial_mean` and `initial_variance` of the level before the first observation |
| `trend()` | 2: level, slope | `initial_mean` of length 2 and a 2 by 2 `initial_covariance`; `damping` in (0, 1], fixed |
| `seasonal()` | 2 for each harmonic | `period` in time steps, fractions allowed; `harmonics` with `2 * harmonics < period`; `initial_variance` of each state, around a mean of 0 |
| `regression()` | 1 for each column | `initial_mean` and `initial_covariance` of the coefficients; `innovations` is `None` for constant coefficients, or one `VarianceParameter` per coefficient |
| `ar()` | the number of coefficients | `coefficients`, fixed and stable; `initial_mean` and `initial_covariance` of the states |

`innovation`, `level_innovation` and `slope_innovation` are
[`VarianceParameter`](#varianceparameter)s for the noise that moves the state at each step;
a fixed 0 holds it still. Initial variances and covariances must be positive definite. A bad
value raises [`StateSpaceError`](exceptions.md#statespaceerror). The transitions are in
[structural composition](../structural-forecasting.md).

### `VarianceParameter`

```py
class rmc.VarianceParameter

VarianceParameter.fixed(value)
VarianceParameter.inverse_gamma(shape, scale)
```

A variance in a structural model.

- `fixed(value)`: known, 0 or more, in squared units of the state or series.
- `inverse_gamma(shape, scale)`: inferred, with the prior
  [`InverseGammaPrior`](forecasting-models.md#inversegammaprior) describes. Both must be
  positive.

A bad value raises [`StateSpaceError`](exceptions.md#statespaceerror).

### `StructuralFit`

```py
class rmc.StructuralFit

StructuralFit.diagnostics()
StructuralFit.forecast(steps, *, exog=None, seed=None)
StructuralFit.from_json(value)
StructuralFit.get_samples()
StructuralFit.get_samples_2d()
StructuralFit.summary()
StructuralFit.to_json()
StructuralFit.warnings()
```

From `StructuralModel.fit()`. `summary()`, `diagnostics()`, `warnings()`, `chains`, `draws`,
`default_forecast_seed` and `sampler_stats` are as on
[every fit](forecasting-models.md#arguments-and-members-they-share). There is no
`to_arviz()`.

| Member | Description |
|---|---|
| `param_names` | Names of the scalar draws: one per innovation variance, `<component>.innovation[i]`, then `observation_variance` and `terminal_state[i]` |
| `get_samples_2d()`, `get_samples()` | Dict from those names to arrays shaped `(chain, draw)` or `(chain * draw,)` |
| `variance_draws`, `variance_names` | The variances in one array, `(chain, draw, dimension + 1)`, and the names of its last axis. Fixed variances are included |
| `terminal_states` | States at the last time, `(chain, draw, dimension)` |
| `states` | States from before the first observation to the last time, `(chain, draw, time + 1, dimension)`. Needs `store_states=True` |
| `historical_components` | Contribution of each component at each time, `(chain, draw, time, component)`. Needs `store_states=True` |
| `component_names`, `model` | The component names, and the `StructuralModel` |
| `to_json()`, `StructuralFit.from_json(value)` | Save and load the fit. The observations are not saved |

`forecast()` needs `exog`, shaped `(steps, column)`, when the model has regression
components, and returns a [`StructuralForecast`](#structuralforecast). Errors, those of
`from_json()` included, are [`InferenceError`](exceptions.md#inferenceerror).

### `StructuralForecast`

```py
class rmc.StructuralForecast
```

| Member | Description |
|---|---|
| `observation_samples`, `mean_samples` | Draws of the future observations and of their latent means, `(chain, draw, step)` |
| `cumulative_observation_samples` | Running total of the future observations within each path, `(chain, draw, step)` |
| `component_samples` | Contribution of each component, `(chain, draw, step, component)`. They sum to `mean_samples` |
| `state_samples` | The latent states, `(chain, draw, step, dimension)` |
| `component_names`, `chains`, `draws`, `steps` | The names of the component axis, and the lengths of the others |
| `uncertainty_kind` | `"parameter_integrated_posterior_predictive"` from a fit |

It has no `interval()`. Take quantiles over the first two axes, or wrap it with
[`ForecastDraws.from_result()`](forecasting-workflow.md#forecastdraws). The older names
`observation_paths`, `mean_paths`, `cumulative_observation_paths`, `component_paths` and
`state_paths` return the same arrays with a `DeprecationWarning`.

## Linear Gaussian state-space models

### `LinearGaussianStateSpace`

```py
rmc.LinearGaussianStateSpace(
    transition, observation, process_covariance, observation_variance, initial_mean,
    initial_covariance,
)

LinearGaussianStateSpace.filter(observations)
LinearGaussianStateSpace.forecast(observations, steps, *, future_observation_rows=None)
LinearGaussianStateSpace.local_level(
    process_variance, observation_variance, initial_mean=0.0, initial_variance=1.0,
)
LinearGaussianStateSpace.local_linear_trend(
    level_variance, trend_variance, observation_variance, initial_level=0.0,
    initial_trend=0.0, initial_level_variance=1.0, initial_trend_variance=1.0,
)
LinearGaussianStateSpace.seasonal_local_level(
    period, level_variance, seasonal_variance, observation_variance, initial_level=0.0,
    initial_seasonal_effects=None, initial_level_variance=1.0,
    initial_seasonal_variance=1.0,
)
LinearGaussianStateSpace.smooth(observations)
LinearGaussianStateSpace.stationary_ar1(
    coefficient, process_variance, observation_variance,
)
LinearGaussianStateSpace.with_observation_rows(observation_rows)
```

`LinearGaussianStateSpace` implements a Kalman filter and Rauch--Tung--Striebel
smoother for an arbitrary-dimensional latent state and a single scalar observation per
time point. Arrays use the conventional model

```text
x[t] = transition @ x[t-1] + process noise
y[t] = observation[t] @ x[t] + observation noise
```

The transition is the same at every time step. The observation row is the same at every
time step unless you set per-time rows; see [what may vary with
time](#what-may-vary-with-time) below.

`initial_mean` and `initial_covariance` describe `x[-1]`, immediately before the
first observation. The filter applies one transition/process-noise prediction before
updating on `y[0]`. This convention also applies when forecasting an empty history.

Construct a general model with NumPy arrays, or use the `local_level()`,
`local_linear_trend()`, `seasonal_local_level()`, and zero-mean `stationary_ar1()`
constructors. `filter(y)` returns predicted and filtered state means/covariances plus
the observed-data log likelihood. `smooth(y)` returns the filtered and smoothed state
moments and the same log likelihood; it does not carry the predicted moments, so keep
the `filter(y)` result if you need those. `forecast(y, steps)` returns a
`ForecastResult` holding future latent-state and observation means/variances. A `NaN` observation is treated as missing
and causes a prediction-only step; infinities are rejected.

`forecast.observation_covariance` contains the joint covariance across future scalar
observations. `cumulative_observation_means`, `cumulative_observation_variances`, and
`cumulative_interval(level=0.95)` summarize prefix totals without discarding
cross-horizon dependence. `forecast.interval(level=0.95)` returns lower and upper pointwise Gaussian
predictive bounds. Its `uncertainty_kind` is `"conditional_fixed_parameters"`:
the interval includes filtered-state, future-process, and observation noise, but
does not include uncertainty about the supplied system parameters. It is therefore
a conditional predictive interval, not yet a parameter-integrated Bayesian credible
interval.

`seasonal_local_level(period=..., ...)` builds a sum-to-zero dummy-seasonal system.
Its supplied seasonal and level variances remain fixed; it does not estimate them.
The optional `initial_seasonal_effects` is one complete cycle in forecast order and
must sum to zero.

Shapes, for a state of dimension `n`:

- `transition`, `process_covariance`, `initial_covariance`: `(n, n)`.
- `observation`, `initial_mean`: `(n,)`.
- `observation_variance`: a positive number.
- `observations`: `(time,)`; `steps` is the horizon.
- `observation_rows`: `(time, n)`; `future_observation_rows`: `(steps, n)`.

`dimension` is `n`. `filter()` returns a [`KalmanFilterResult`](#kalmanfilterresult),
`smooth()` a [`KalmanSmootherResult`](#kalmansmootherresult) and `forecast()` a
[`ForecastResult`](#forecastresult). `with_observation_rows()` returns a new model. Invalid
parameters or data raise [`StateSpaceError`](exceptions.md#statespaceerror), and an array
of the wrong dimensions or type raises `ValueError`.

#### What may vary with time

Some of the system may vary with time and some may not. The observation row may vary:
`with_observation_rows(rows)` supplies one row per training time. A model built that
way then *requires* `forecast(y, steps, future_observation_rows=R)`: calling
`forecast(y, steps)` on it raises rather than silently reusing the constant row, and `R`
must have exactly `steps` rows. If both are DataFrames, their
[column names](forecasting-workflow.md#exog-column-names) must agree. See
[time-varying observation rows](../regression-forecasting.md#fixed-parameter-time-varying-observation-rows).
The transition matrix, the process covariance, and the initial mean and covariance are
constant for the whole series and horizon; there is no API to vary them. In the Rust
core the per-time observation variance of the training series can also vary, through
`with_observation_variances` (the structural Student-t fits use its in-place
counterpart); forecasts still use the constant observation variance, and none of this
is exposed in Python, where the observation variance is a single constant.

Whether or not the rows vary, the parameters are supplied, not estimated. Noise is
Gaussian and the observation is univariate. Process covariance may be positive
semidefinite so deterministic state shifts are representable; initial covariance must
be positive definite, and observation variance must be positive. This API does not
estimate system parameters, support multivariate observations, or integrate a Kalman
likelihood into `ModelBuilder`.

Filtering, smoothing, and forecasting release the Python GIL after converting the
input NumPy array.

### `KalmanFilterResult`

```py
class rmc.KalmanFilterResult
```

What `filter()` returns, for `time` observations and a state of dimension `n`:

- `predicted_means`, `predicted_covariances`: the moments of each state given the
  observations before it, `(time, n)` and `(time, n, n)`.
- `filtered_means`, `filtered_covariances`: the same given the observations up to and
  including its own.
- `log_likelihood`: the log density of the observed values, a float.

### `KalmanSmootherResult`

```py
class rmc.KalmanSmootherResult
```

What `smooth()` returns: `smoothed_means` and `smoothed_covariances`, the moments of each
state given every observation, `(time, n)` and `(time, n, n)`, with `filtered_means`,
`filtered_covariances` and `log_likelihood` as on
[`KalmanFilterResult`](#kalmanfilterresult).

### `ForecastResult`

```py
class rmc.ForecastResult

ForecastResult.cumulative_interval(level=0.95)
ForecastResult.interval(level=0.95)
```

The forecast of a [`LinearGaussianStateSpace`](#lineargaussianstatespace), as moments of
normal distributions and not draws. Everything in it is conditional on the parameters you
supplied.

| Member | Description |
|---|---|
| `state_means`, `state_covariances` | Moments of the future states, `(steps, n)` and `(steps, n, n)` |
| `observation_means`, `observation_variances` | Moments of the future observations, `(steps,)` each |
| `observation_covariance` | Their joint covariance over the horizon, `(steps, steps)` |
| `interval()` | Central predictive interval of each future observation, two `(steps,)` arrays |
| `cumulative_observation_means`, `cumulative_observation_variances` | Moments of the total through each step, `(steps,)` each |
| `cumulative_interval()` | Central predictive interval of the total through each step |
| `uncertainty_kind` | `"conditional_fixed_parameters"` |
