# API Reference

Per-class arguments, output shapes, and stated limits. This is a lookup page, not a
tutorial: it assumes you have already fitted something in
[Get started](getting-started.md) and now need the exact behaviour of one call.

Coverage is not complete. These public names are documented only in their guides:

- [Structural composition](structural-forecasting.md): `StructuralModel` and
  `VarianceParameter`.
- [Dynamic counts, amounts, and pooling](dynamic-glm.md): `BayesianDynamicGLM`,
  `BayesianDynamicPoisson`, `BayesianDynamicNegativeBinomial`,
  `BayesianDynamicHurdleLogNormal` and `DynamicGLMFit`.
- [Evaluation and workflows](forecasting-workflows.md): `ForecastSession`, `backtest`,
  `forecast_scenarios`, `naive_forecast`, `seasonal_naive`, `score_forecast`, `crps`,
  `interval_score` and `weighted_interval_score`.
- [Independent batches and diagnostics](forecast-batches.md): `forecast_cell_seed`.
- [Sparse amounts](sparse-amounts.md): `hurdle_lognormal_logp`.
- [Forecast reconciliation](reconciliation.md): `Hierarchy`, `reconcile` and
  `ReconciledForecast`.

Each section states what a model does not do as well as what it does. Those limits are
deliberate and current; where a thing is not supported, it says so next to the thing.

## Linear Gaussian state-space models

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

### What may vary with time

Some of the system may vary with time and some may not. The observation row may vary:
`with_observation_rows(rows)` supplies one row per training time. A model built that
way then *requires* `forecast(y, steps, future_observation_rows=R)`: calling
`forecast(y, steps)` on it raises rather than silently reusing the constant row, and `R`
must have exactly `steps` rows. If both are DataFrames, their
[column names](#exog-column-names) must agree. See
[time-varying observation rows](regression-forecasting.md#fixed-parameter-time-varying-observation-rows).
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

## Joint hierarchical means for ragged series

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
chain and draw axes merged, chains concatenated, as for every fit. `time_counts`, `observed_counts`, `group_index`,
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
[dynamic GLMs](dynamic-glm.md). This model does not
pool trends or seasonal shapes and is not a stochastic local-level model. A common
within-program observation variance and shared group/program variances are assumed;
variance priors can materially influence singleton programs and weakly populated groups.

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
see [independent batches](forecast-batches.md).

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

## Bayesian local-level forecasting

`BayesianLocalLevel` estimates the two unknown noise variances in the scalar model

```text
x[-1] ~ Normal(initial_mean, initial_variance)
x[t] = x[t-1] + Normal(0, process_variance)
y[t] = x[t] + Normal(0, observation_variance)
```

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
returned regression fit. See [regression and Fourier forecasting](regression-forecasting.md).
Irregular timestamps are not modeled automatically. Gibbs output remains finite
MCMC output, so inspect multiple-chain convergence and effective sample sizes rather
than treating it as an analytic posterior.

## Bayesian seasonal local-level forecasting

`BayesianSeasonalLocalLevel` adds one stochastic sum-to-zero dummy-seasonal component
to a stochastic local level. The level, seasonal, and observation variances have explicit
inverse-gamma priors. Each takes one slice step per sweep with the latent states
integrated out, and a retained draw then samples the terminal state jointly.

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

### Correlated observation noise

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

All specialized fits expose `summary()`, `diagnostics()`, `warnings()`, and
`sampler_stats`. Hamiltonian divergences and acceptance are unavailable for Gibbs/FFBS
and exact conjugate sampling, and `warnings()` reports the divergence, E-BFMI and
tree-depth checks as unavailable for them (see
[fit warnings](#fit-warnings-and-batch-triage)). [Independent batches](forecast-batches.md) preserve cell identity
and return per-cell fits, errors, diagnostics, and forecasts.

For [sparse amounts](sparse-amounts.md), use `BayesianHurdleLogNormal`; for
[payment-event triangles](runoff.md), use `DirichletMultinomialRunoff`. Their data,
prior, and inference contracts are documented separately from Gaussian forecasting.

## Bayesian local-linear-trend forecasting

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
[state-variance mixing](#state-variance-mixing)). `benchmarks/llt_variance_mixing.py`
reproduces these numbers.

## Bayesian autoregression AR(p)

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

## `ModelBuilder`

```python
builder = rmc.ModelBuilder(data=None, dims=None)
```

Constructs a model. Data can be bound at build time or passed later to `rmc.sample()`,
`rmc.batch_sample()`, or `rmc.sample_prior_predictive()`. `dims` maps a data key to a
named population dimension; keys left out use the compatibility dimension `"obs"`.

Bound data may hold columns the model does not use. A key passed to one of those three
functions must be one the model reads, as an observed value, index, vector or matrix; it
replaces the bound column of the same name. Any other key raises `ValueError`, with the
closest key the model reads when there is a near one. That includes a column the builder
has bound but the model does not use, since replacing it could not change the result.
Select the columns before passing a dict that holds more. A `CompiledModel` checks the
columns bound in the builder as well, so there a spare one raises at the first `sample()`
or `bind()`. Only `bind(data, strict=False)` skips the check: it ignores every key the
model does not read, a misspelled one included.

Data values must be 1-D or 2-D arrays (or lists) of real numbers. Integer arrays are
accepted when every value is exactly representable as a float64. Scalars, arrays
with more than two dimensions, boolean, string, bytes, object or complex arrays,
`True`/`False` inside a list or another sequence, masked arrays with a masked entry, and
long doubles or integers that float64 would round are rejected with an error naming the
key rather than converted. Convert an object column with `.astype(float)`; mark a missing
value with `NaN` where the model allows one.

<a id="matrix-column-names"></a>
**Matrix columns.** `beta @ "X"` multiplies columns by position. When `X` is a pandas or
polars DataFrame, the fit keeps its column names, in memory and when saved. `predict()`,
`posterior_predictive()` and `deterministics()` then raise `ValueError` for a DataFrame
whose columns have other names or another order, and show both lists. They never reorder;
select the training columns yourself, as in `future[["price", "temp"]]`.

- Names are compared only when both matrices have them. If either one is an array, the
  columns are used in the order given and nothing is checked.
- Names are compared as text, and the labels `1` and `1.0` are the same name.
- Columns labeled 0, 1, ..., as pandas labels those of an array, count as unnamed.
- Fitting to a DataFrame with two columns of the same name raises, because a change in
  their order would not show.
- Each fit is checked against the data it was fitted to. Another dataset with its columns
  in another order is a valid dataset for `bind()`, `sample()` and `sample_batch()`, and
  its coefficients are in that order: `beta[0]` belongs to its first column. Keep one
  order across datasets whose coefficients you compare.

The builder also has `data(name, dim=None)`, `potential(name, expression)` for a bare
log-density term (the expression must be scalar), and `deterministic(name, expression)`
for a named quantity recorded alongside the draws. See
[custom models](custom-models.md).

### Priors

| Method | Distribution | Notes |
|--------|-------------|-------|
| `normal_prior(name, mu, sigma)` | Normal(mu, sigma) | `mu` and `sigma` may be `float` or earlier `ParamRef` values |
| `half_normal_prior(name, sigma)` | HalfNormal(sigma) | `sigma` may be `float` or earlier `ParamRef` |
| `exponential_prior(name, rate)` | Exponential(rate) | `rate` may be `float` or earlier `ParamRef` |
| `log_normal_prior(name, mu, sigma)` | LogNormal(mu, sigma) | `mu` and `sigma` may be `float` or earlier `ParamRef` |
| `student_t_prior(name, nu, mu=0.0, sigma=1.0)` | StudentT(nu, mu, sigma) | scalar only |
| `gamma_prior(name, alpha, beta)` | Gamma(alpha, beta) | scalar only |
| `beta_prior(name, alpha, beta)` | Beta(alpha, beta) | scalar only |
| `uniform_prior(name, lower=0.0, upper=1.0)` | Uniform(lower, upper) | scalar only |
| `vector_normal_prior(name, n, mu=0.0, sigma=1.0)` | Normal(mu, sigma)^n | explicit vector block |
| `bernoulli_prior(name, p=0.5)` | Bernoulli(p) | discrete; see the note below |
| `poisson_prior(name, lam)` | Poisson(lam) | discrete; see the note below |

All scalar prior methods return a `ParamRef`. `vector_normal_prior()` returns a `VectorParamRef`.

The two discrete priors are not merely a poor fit for gradient-based inference; they
are refused by it. A model declaring a Bernoulli or Poisson prior raises `ValueError`
from `builder.compile()`, `rmc.sample()`, and `rmc.batch_sample()`. They are usable
only with `sample_prior_predictive()`. Posterior inference needs continuous parameters
or an explicit marginalization you write yourself.

### Hierarchical priors and automatic non-centering

Scalar hierarchical priors are supported for:

- `normal_prior()` with parameter-valued `mu` and/or `sigma`
- `half_normal_prior()` with parameter-valued `sigma`
- `exponential_prior()` with parameter-valued `rate`
- `log_normal_prior()` with parameter-valued `mu` and/or `sigma`

When a scalar `normal_prior()` depends on another parameter through `mu` or `sigma`,
rustmc automatically compiles it as a non-centered latent where appropriate. Users still
see the logical parameter name in summaries, diagnostics, ArviZ export, and predictive
workflows.

Vector-valued hierarchical priors are not yet supported.

### Likelihoods

| Method | Family | Linear predictor | Extra parameter |
|--------|--------|------------------|-----------------|
| `normal_likelihood(name, mu_expr, sigma, observed_key)` | Normal | `mu_expr` | `sigma` is `float` or `ParamRef` |
| `bernoulli_logit_likelihood(name, eta_expr, observed_key)` | Bernoulli with logit link | `eta_expr` | none |
| `poisson_log_likelihood(name, eta_expr, observed_key)` | Poisson with log link | `eta_expr` | none |
| `exponential_likelihood(name, eta_expr, observed_key)` | Exponential with log-rate link | `eta_expr` | none |
| `log_normal_likelihood(name, mu_expr, sigma, observed_key)` | LogNormal | `mu_expr` | `sigma` is `float` or `ParamRef` |
| `negative_binomial_likelihood(name, eta_expr, alpha, observed_key)` | NegativeBinomial with log-mean link | `eta_expr` | `alpha` is `float` or `ParamRef` |

Likelihood expressions accept:

- a bare `ParamRef`
- `beta * "x"`
- `alpha + beta * "x"`
- `beta @ "X"` for matrix-vector regression
- additive constants such as `alpha + beta * "x" + 1.0`

That list is the fused fast paths, not the whole vocabulary. Expressions also support
`-`, `/`, `**` and unary negation, and the methods `.exp()`, `.log()`, `.sqrt()`,
`.sigmoid()`, `.tanh()`, `.softplus()`, `.sin()`, `.cos()` and `.sum()`.
`beta["group_key"]` selects one element of a vector parameter per observation, keyed
by an integer-valued data column. [Custom models](custom-models.md) has the details.

### `build()`

```python
model = builder.build()
```

Returns a `ModelSpec`, the opaque handle passed to the sampling and predictive APIs.

### `compile()`

```python
compiled = builder.compile()
```

Returns a `CompiledModel` containing immutable graph structure and a `DataSchema`, without
concrete observation payloads. Matrix column counts and parameter shapes are structural;
the observation row count belongs to each binding.

## `CompiledModel`

| Member | Description |
|--------|-------------|
| `param_names` | Structural parameter names |
| `required_keys` | Predictor, response, and matrix keys required by the schema |
| `structure_id` | Process-local identity useful for checking structure reuse |
| `bind(data, id="0", strict=True, check_finite=True)` | Validate data and return a `BoundModel` |
| `sample(data_or_binding, **sampler_options)` | Sample one validated dataset and return `FitResult` |
| `pathfinder(data_or_binding, **options)` | Approximate the posterior of one dataset with Pathfinder and return `PathfinderResult`; see [Pathfinder](#compiledmodelpathfinder) |
| `sample_batch(datasets, ids=None, shared=None, **sampler_options)` | Sample many datasets and return `BatchFit` in input order |
| `sample_iter(datasets, chunk_size=16, retention="full", completed_ids=(), parameters=None, **sampler_options)` | Fit a lazy stream of `(id, data)` pairs one chunk at a time and yield a `BatchItem` per dataset not skipped as completed; see [streaming batches](streaming-batches.md) |

`BoundModel` exposes `id` and `n_obs` and can be reused only with the `CompiledModel`
that created it. In `sample_batch()`, keys supplied through `shared` are converted once
and cannot be shadowed by a per-dataset dictionary. A dataset given as a `BoundModel`
already holds every key, so any `shared` key is an error for that dataset. Dataset IDs
must be unique and match the number of datasets.

`BatchFit.ids` preserves caller order; `len(batch_fit)` returns the dataset count and
`batch_fit[i]` returns a `BatchResult`. `batch_fit.flagged()` lists the successful
cells that fail a check (see [fit warnings](#fit-warnings-and-batch-triage)).

`sample_batch(..., errors=...)` chooses what happens when one dataset fails to bind or
sample. The default `errors="raise"` propagates the first failure. With
`errors="collect"`, every cell is attempted and `BatchFit.errors` returns a
`{dataset_id: message}` mapping containing only the failed cells, so an empty mapping
means every cell succeeded. Successful cells are retrieved normally; `batch_fit.get(id)`
and `batch_fit[i]` on a failed cell raise `ValueError` carrying that cell's ID and
message rather than returning a placeholder. `len(batch_fit)` still counts every dataset,
failed cells included. Any other value of `errors` raises `ValueError`.

```python
batch = compiled.sample_batch(
    [good_data, malformed_data], ids=["a", "broken"], errors="collect",
)
batch.errors                 # {"broken": "..."}
fit = batch.get("a")         # BatchResult
batch.get("broken")          # raises ValueError: dataset 'broken': ...
```

### Context-manager contract

`ModelBuilder`, `CompiledModel`, `BoundModel`, and `BatchFit` may be used with
`with` when lexical scoping improves readability:

```python
with rmc.ModelBuilder() as builder:
    beta = builder.normal_prior("beta", 0.0, 1.0)
    builder.normal_likelihood("obs", beta * "x", 1.0, "y")

with builder.compile() as compiled:
    with compiled.bind(data, id="store-17") as bound:
        fit = compiled.sample(bound)
```

Entering returns the same object and exiting propagates exceptions. No object is
closed or invalidated, so the builder, compiled model, binding, and batch result
remain usable afterward. There is no ambient or thread-local current model:
model declarations must always be called on the intended builder. Context syntax
does not compile a builder or bind data automatically.

## `rmc.sample()`

```python
fit = rmc.sample(
    model_spec,
    data=None,
    chains=4,
    draws=1000,
    warmup=500,
    seed=42,
    threads=0,
    step_size=0.0,
    target_accept=0.8,
    sampler="nuts",
    max_tree_depth=10,
    num_leapfrog_steps=15,
    show_progress=True,
    init=None,
    metric="auto",
)
```

Returns a `FitResult`.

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
  unrelated draws (see [forecast seeds](#forecast-seeds)).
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

## `CompiledModel.pathfinder()`

```python
found = compiled.pathfinder(
    data,
    num_paths=4,
    draws=1000,
    num_psis_draws=1000,
    num_elbo_draws=25,
    history_size=5,
    max_lbfgs_iters=1000,
    seed=42,
    threads=0,
    psis_resample=True,
    init=None,
    init_alpha=1e-3,
    tol_obj=1e-12,
    tol_rel_obj=1e4,
    tol_grad=1e-8,
    tol_rel_grad=1e7,
    tol_param=1e-8,
)
```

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

### When it fails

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

### How far to trust it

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

### `init="pathfinder"`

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

## `rmc.batch_sample()`

```python
results = rmc.batch_sample(
    models,  # list[(ModelSpec, data_dict)]
    chains=1,
    draws=500,
    warmup=300,
    seed=42,
    sampler="nuts",
    step_size=0.0,
    target_accept=0.8,
    max_tree_depth=8,
    num_leapfrog_steps=15,
    show_progress=True,
    metric="auto",
)
```

Returns a list of `BatchResult`, one per model.

Unlike the original throughput-only path, batch sampling now supports multiple chains per
model and both NUTS and fixed-trajectory HMC. Use `chains > 1` when reliability matters more
than absolute batch throughput.

## `FitResult`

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
| `predict(data=None, seed=42, expected=False, sizes=None)` | `dict[str, np.ndarray]` | Predictive draws on `(chain, draw, obs)` axes. [Custom models](custom-models.md) explains what sets the length of `obs`, and [matrix columns](#matrix-column-names) what is checked of a DataFrame |
| `deterministics(data=None, sizes=None)` | `dict[str, np.ndarray]` | Draws of each declared `deterministic()`, on `(chain, draw)` or `(chain, draw, obs)` axes |
| `log_likelihood()` | `dict[str, np.ndarray]` | Pointwise log-likelihood shaped `(chain, draw, obs)` per likelihood |
| `to_arviz(include_ppc=False, ppc_samples=None, ppc_seed=42, include_log_likelihood=True)` | ArviZ inference container | Convert to ArviZ's version-native container (`InferenceData` on 0.x, `DataTree` on 1.x) with observed data, optionally including predictive draws and pointwise log-likelihood. `sample_stats` holds `diverging`, `step_size`, `energy` and, for NUTS, `tree_depth` and `reached_max_treedepth`, so `az.bfmi()` works on it |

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

## `rmc.sample_prior_predictive()`

```python
prior_pred = rmc.sample_prior_predictive(
    model,
    data=None,
    n_samples=500,
    seed=42,
)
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

## `BatchResult`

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

## `ParamRef` and `Expr` operators

```python
beta * "x"             # elementwise scalar predictor
alpha + beta * "x"     # additive linear predictor
beta @ "X"             # matrix-vector regression
beta + 1.0             # additive constant
1.0 + beta * "x"       # constant plus expression
```

Direct use as the likelihood expression is also valid:

```python
mu_global = builder.normal_prior("mu_global", mu=0.0, sigma=5.0)
sigma_group = builder.half_normal_prior("sigma_group", sigma=2.0)
mu_group = builder.normal_prior("mu_group", mu=mu_global, sigma=sigma_group)
builder.normal_likelihood("obs", mu_expr=mu_group, sigma=1.0, observed_key="y")
```

That scalar hierarchical pattern compiles to the non-centered form described under
[hierarchical priors](#hierarchical-priors-and-automatic-non-centering): the sampled
coordinate is a standard normal `raw`, and the value reported under the declared name is
`mu + sigma * raw`. Vector priors are not rewritten this way, because
`vector_normal_prior` takes constant hyperparameters; write a pooled vector block
explicitly as `sigma * z[key]`.

## Decisions from predictive draws

See [Decisions from forecast draws](decisions.md) for a worked example.

```python
rmc.decide(draws, loss, *, steps=None, candidates=None, method="auto") -> Decision
rmc.expected_loss(draws, decision, loss, *, steps=None) -> ExpectedLoss
ForecastDraws.optimal_decision(loss, *, steps=None, candidates=None, method="auto") -> Decision
ForecastDraws.expected_loss(decision, loss, *, steps=None) -> ExpectedLoss
```

`draws` is an array shaped `(draw,)`, `(chain, draw)` or `(chain, draw, horizon)`, a
`ForecastDraws`, or a forecast result with `observation_samples`. With a horizon,
`steps` (zero-based) chooses the steps to total within each path; it may be omitted
only when the horizon is one step. `loss` is `AsymmetricLinearLoss(*, under, over)`,
`SquaredLoss()`, `AbsoluteLoss()`, `PiecewiseLinearLoss(shortfall, loss)`, or a
callable `loss(decision, outcomes)` returning one loss per draw of the `(chain, draw)`
array `outcomes`, each depending only on the decision and its own draw. `candidates`
must be finite and strictly increasing; by default they are up to 201 evenly spaced
points from the smallest draw to the largest. `method="auto"`
uses the closed form (quantile, mean or median) when the loss has one, and `"grid"`
always takes the best candidate.

`Decision` has `decision`, `method`, `quantile`, `expected_loss`,
`expected_loss_mcse`, `expected_loss_ess`, `candidates`, `curve` (average loss at each
candidate), `batch_decisions` (shaped `(chain, block)`), `decision_mcse` (`nan` for
a grid search) and `on_grid_edge`. `ExpectedLoss` has `decision`, `value`, `mcse` and `ess`. Refused
arguments raise `ValueError`; a loss or total that is not finite raises
`InferenceError`; an exception raised by a loss function propagates unchanged.

## Exceptions

All three rustmc exception classes subclass `ValueError`, so `except ValueError`
catches any of them.

- `rustmc.InferenceError`: a Bayesian model refused its priors, configuration or
  data, or failed numerically. This covers every forecasting model (local level,
  seasonal, trend, AR, hierarchical mean, hurdle, regression, structural fitting,
  dynamic GLM and runoff), their priors, their `fit`, `forecast` and `fit_batch`
  cells, and the accessors of the fits and forecasts they return.
- `rustmc.StateSpaceError`: the fixed-parameter `LinearGaussianStateSpace` layer and
  structural model specifications (`VarianceParameter`, `StructuralComponent`,
  `StructuralModel` and its JSON).
- `rustmc.ParameterError`: an invalid parameter or expression in `ModelBuilder`,
  including mixing references from two builders.
- Plain `ValueError`: argument checks every model shares, such as array conversion,
  column names, interval levels, quantile probabilities, batch options, `fourier_design`,
  `DesignTerm` and `TimeDesign` ([interventions and changepoints](interventions.md)),
  and every refusal from forecast reconciliation (`Hierarchy`, `reconcile`).

Forecasting models accept any real numeric array-like for observations, `exog` and
priors: float or integer NumPy arrays in any memory layout, or lists. They follow the
same exact-conversion rule as `ModelBuilder` data above, so boolean, complex, string
and object arrays, masked entries, values float64 would round, ragged lists and the
wrong number of dimensions raise a `ValueError` naming the argument. The Python layer
around them (`ForecastSession`, `NamedDesign`, `ForecastDraws`, `backtest()`,
`naive_forecast()` and the scores) refuses masked entries too.

<a id="exog-column-names"></a>
**Columns of `exog`.** A coefficient belongs to a position in the design. When the
training `exog` is a pandas or polars DataFrame, the fit keeps its column names, and a
forecast from a DataFrame whose columns have other names or another order raises
`ValueError` and shows both lists. Columns are never reordered. The rules for names are
those of a [matrix in a graph model](#matrix-column-names): an array on either side is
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
has its own, stricter check ([named predictors](forecasting-workflows.md#named-predictors-scenarios-and-updates))
and gives its model arrays, so `session.fit` has no names; forecast through the session.
`backtest()` cuts both designs from one `exog`, and raises if the DataFrames of a panel do
not all have the same columns in the same order.

## Result types

Fitting and forecasting calls return named types, and each guide describes the members
of the types it returns. `FitResult`, `BatchResult`, `BatchFit`,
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
either way. Check the fit's own page. `ForecastDraws`, `NamedDesign`, `ScenarioForecast`,
`BacktestResult` and `BacktestFold` are ordinary dataclasses you may also construct
yourself, which is how you score draws that rustmc did not produce.

Not everything returns a wrapper. `fit.predict()`, `fit.deterministics()`,
`fit.get_samples()`, `fit.get_samples_2d()`, `fit.log_likelihood()` and
`fit.posterior_predictive()` return plain dicts of NumPy arrays, and the evaluation
helpers return NumPy arrays or dicts of them, except `compare_backtests`, which
returns a `BacktestComparison` whose `metrics` are such dicts and whose `str()` is a
text table.
