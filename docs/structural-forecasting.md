# Composable structural forecasts

This page covers `StructuralModel`, which builds a forecasting model out of named
components — level, trend, one or more seasonalities, regressors, AR residuals — that
you add and combine yourself. Use it for a continuous series whose structure you can
describe but no single named constructor matches. For a series that one of
`BayesianLocalLevel`, `BayesianLocalLinearTrend`, `BayesianSeasonalLocalLevel` or
`BayesianAR` already fits, those are simpler; see
[forecasting workflows](forecasting-workflows.md).

`StructuralModel` adds named independent Gaussian state blocks to one observation
mean. It supports a local level, linear or damped trend, multiple harmonic
seasonalities (including fractional periods), static and random-walk regression,
and fixed stable AR(p) residuals. The observation family is Gaussian by default;
`student_df=5` selects Student-t errors with fixed degrees of freedom. The supported
range is finite `student_df > 1`, so every conditional observation mean exists.

```python
import numpy as np
from rustmc import StructuralComponent as C, StructuralModel, VarianceParameter as V

model = StructuralModel([
    C.trend("baseline", V.inverse_gamma(3, .1), V.fixed(.001),
            initial_mean=[10., 0.], initial_covariance=[[4., 0.], [0., .1]],
            damping=.98),
    C.seasonal("weekly", period=7, harmonics=2,
               innovation=V.fixed(0), initial_variance=1.),
    C.seasonal("annual", period=365.25, harmonics=3,
               innovation=V.inverse_gamma(4, .01), initial_variance=.5),
    C.regression("promotion", initial_mean=[0.], initial_covariance=[[4.]]),
    C.regression("price", initial_mean=[-1.], initial_covariance=[[1.]],
                 innovations=[V.inverse_gamma(4, .01)]),
    C.ar("residual", coefficients=[.4], innovation=V.fixed(.05),
         initial_mean=[0.], initial_covariance=[[.2]]),
], observation_variance=V.inverse_gamma(3, .2), student_df=5)

n = 40
exog = np.column_stack([np.arange(n) % 5 == 0, np.linspace(0, 1, n)])
y = 10 + exog[:, 0] - exog[:, 1]
fit = model.fit(y, exog=exog, chains=2, draws=200, warmup=200,
                thin=1, seed=42, store_states=True)
future_exog = np.column_stack([np.zeros(7), np.ones(7)])
forecast = fit.forecast(7, exog=future_exog, seed=43)
interval = np.quantile(forecast.observation_samples, [.05, .5, .95], axis=(0, 1))
```

Use a level or a trend for the baseline, according to the intended model. Each
component needs a unique name. Regression columns follow regression-component
order and then coefficient order inside each component; future exog must contain
exactly the same columns, which is [checked](reference/forecasting-workflow.md#exog-column-names) if both are
DataFrames. Static regression is the default; pass one innovation variance per
coefficient to select dynamic coefficients. No intercept or centering is added. All
states have explicit proper Gaussian initial priors describing `x[-1]`, immediately
before the first observation. Each observation first advances the state once. NaN
observations are missing, and still require their exog row. Fitting needs one finite
observation per inverse-gamma variance, and at least one even when every variance is
fixed.

`VarianceParameter.inverse_gamma(shape, scale)` uses density proportional to
`v**(-shape-1) * exp(-scale/v)` on positive variance. Fixed zero innovations are
allowed and remain exactly zero. Initial covariances are independent of innovation
variances and must be positive definite. The trend transition is
`level[t] = level[t-1] + damping * slope[t-1] + noise` and
`slope[t] = damping * slope[t-1] + noise`; damping is fixed in `(0, 1]`.
Seasonal pairs rotate by `2*pi*k/period`. `2 * harmonics` must be strictly less than
`period`; a larger value is rejected rather than accepted and aliased, which also rules
out the redundant Nyquist pair. Each pair coordinate gets its own independent
innovation variance parameter, even when constructed with the same inverse-gamma
specification. AR coefficients and Student-t degrees of freedom are fixed,
validated inputs. AR initial states use the supplied covariance, which need not
be the stationary covariance. A zero-innovation component can imply singular
state transitions. Those models are fitted: backward conditioning works on
covariance roots, so a direction a deterministic transition removes is dropped
exactly instead of surviving as rounding noise. The strictly positive definite
requirement applies to the initial covariance only.

Each sweep updates every inferred variance with a slice step given the others, with
the states integrated out by a Kalman filter; missing times still advance the states.
A harmonic whose two innovation variances are both inferred gets one more step, on how
their sum splits between them, because the data often determine the sum and not the
split. A retained draw then samples the terminal state, or the whole trajectory from
`x[-1]` when `store_states=True`, by forward filtering and backward sampling (FFBS).
Student-t observations add a Gamma precision per observation. Their variances are
updated given the precisions, and the precisions given a sampled trajectory. Thus their observation variance parameter
is the squared Student-t scale; the marginal observation-error variance equals
`scale_squared * df/(df-2)` when `df > 2` and is not finite for smaller df.
Inverse-gamma scale priors can still make parameter-integrated moments infinite;
conditional mean draws are not a promise that every marginal moment exists.

`fit.diagnostics()` and `fit.summary()` report rank-normalized R-hat, bulk/tail ESS,
and MCSE for every innovation/noise variance and terminal state. They do not cover
every historical state or latent Student-t precision. `get_samples_2d()` returns
named `(chain, draw)` arrays, and `get_samples()` flattens these axes.
`sampler_stats` identifies the kernel and fixed Student-t degrees of freedom.
`chains`, `draws`, and `steps` on a forecast expose its leading axes and horizon.

Oversized working/retained array requests raise a validation error before allocation
at a 25-million-value bound. Predictive Gamma precision underflow/overflow aborts
the request instead of replacing the draw.
FFBS conditions in covariance-root coordinates, so singular predictive state
covariances are supported. A deterministic AR block with both zero innovation
variance and a singular transition can be simulated, fitted, forecast, and
replayed from JSON; its sampled state trajectories reproduce the transition
exactly. What still has to be strictly positive definite is the initial
covariance of each component, and the observation variance must be strictly
positive. A backward conditioning step that fails numerically raises instead of
returning an approximate draw. No posterior values are clipped. Numerical overflow or invalid conditionals raise
an error. Mixing can still be slow for weakly identified models, for example several
components that explain the same variation; inspect convergence across chains and
calibrate initial and innovation priors.

`fit.variance_draws` has shape `(chain, draw, dimension + 1)` with labels in
`fit.variance_names`; the final column is observation variance. Fixed innovation
columns remain present. `fit.terminal_states` preserves paired terminal states.
With `store_states=True`, `fit.states` has shape
`(chain, draw, training_count + 1, dimension)` and
`fit.historical_components` has shape `(chain, draw, training_count, component)`.
The historical decomposition excludes `x[-1]` and sums to fitted latent means.

Forecasts retain each joint state/variance draw for the whole future path:

- `state_samples`: `(chain, draw, horizon, dimension)`.
- `component_samples`: `(chain, draw, horizon, component)`, labels in `component_names`.
- `mean_samples`, `observation_samples`, `cumulative_observation_samples`:
  `(chain, draw, horizon)`.

The older names `state_paths`, `component_paths`, `mean_paths`, `observation_paths`
and `cumulative_observation_paths` return the same arrays with a `DeprecationWarning`
and will be removed in a later release.

Component contributions sum to the latent observation mean. Cumulative paths sum
future observations, retaining shared parameter uncertainty and all horizon
covariance. `model.prior_predict(steps, exog=..., draws=..., seed=...)` samples
initial states and variances from their actual priors before advancing through
the horizon. It returns the same forecast type with one chain axis. Use it to
check scales before fitting.

Fitting, forecasting, and prior prediction draw from separate random number streams,
so the same seed may be passed to `fit()`, `forecast()`, and `prior_predict()` without
any of them replaying another's draws. This changed in 0.13.0:
seeded forecast output differs from 0.12.0 for every seed, not only for seeds shared
with a fit, and 0.12.0's seeded forecasts overstated predictive spread.

Models and fits support `to_json()` and class-level `from_json(text)` with
versioned, validated formats. A fit includes model priors, posterior variances,
paired terminal states, training observation rows, optional state history, the result of
the [initial state check](reference/results.md#initial-state-far-from-the-data), and the
seed it was fitted with, so a restored fit's `forecast()` without a seed draws what
the original's did. A fit is written as version 3 of the `rustmc.structural` format,
which releases up to 0.16.0 cannot load. It records the column names of an exog given as a
DataFrame. It also records the number of chains and draws, and `from_json` refuses an
artifact that holds a different number. Version 1 artifacts still
load; they do not record a seed, so their forecasts default to `seed=43`, and they are
saved again as version 1. They do not record the counts either, so a missing chain in
one goes unnoticed.
Loading preserves floating-point values and seeded forecasts exactly within one
version of rustmc; seeded draws are not promised to be stable across versions. The native
fit intentionally does not store original observed values, except that a fit which fails
the initial state check keeps the first one for its message and does not save it. Retain
them in your application if you want to refit after new data arrive. Existing specialized
forecasting presets remain available.
