# Dynamic count, intermittent amount, and pooled regression forecasts

This page covers `BayesianDynamicGLM`, for forecasting a panel of related series
together rather than one at a time. Use it when you have many groups — stores, SKUs,
regions — that share a regression relationship but each drift on their own, and when
the observations are counts, intermittent amounts, or Gaussian. For a single series,
see [forecasting workflows](forecasting-workflows.md); for independent fits of the
same model to many series with no pooling, see
[independent batches](forecast-batches.md).

`BayesianDynamicGLM` fits a panel with a shared uncertain regression population,
group deviations, and group random walks. Optional common random-walk innovations
represent shocks affecting all groups. Named constructors select the observation
family: `BayesianDynamicPoisson`, `BayesianDynamicNegativeBinomial`,
`BayesianDynamicHurdleLogNormal`, and `BayesianHierarchicalDynamicRegression`
(Gaussian observations). They return the same `BayesianDynamicGLM` class.

```python
import numpy as np
import rustmc

# Every array includes a group axis, even for one series.
y = [[0., 2., 1., np.nan, 4.], [1., 0., 2., 3., 2.]]
exposure = [[1., 2., 1., 1., 3.], [1., 1., 2., 2., 1.]]
model = rustmc.BayesianDynamicNegativeBinomial(
    dispersion=4., process_sd=.15, coefficient_sd=1., group_sd=.4,
    shared_process_sd=.05,
)
fit = model.fit(y, exposure=exposure, chains=4, warmup=1000, draws=1000)
print(fit.summary())
forecast = fit.forecast(3, exposure=[[1., 1., 2.], [1., 2., 2.]])
# (chain, draw, group, horizon); group draws remain paired.
realizations = forecast.observation_samples
conditional_means = forecast.mean_samples
aggregate = forecast.aggregate_observation_samples
interval = np.quantile(realizations, [.025, .975], axis=(0, 1))
```

For predictors, pass finite `exog[group][time][feature]` to `fit` and `forecast`.
An intercept is added automatically. Future design widths must match the fitted
model, and a future design is required when fitting used predictors. Columns are
positional. If the designs are lists with one DataFrame per series, their
[column names](reference/forecasting-workflow.md#exog-column-names) are checked; in arrays, callers must
preserve the order. For hurdle models, the same design enters separate occurrence and
positive severity regressions; a zero effect in either component can be learned
independently.

## Statistical specification

For each component, with an implicit intercept in `x`,

```
population_beta ~ Normal(initial_mean * intercept, coefficient_sd^2 I)
beta_g | population_beta ~ Normal(population_beta, group_sd^2 I)
state_g,0 = 0
state_g,t = state_g,t-1 + shared_process_sd * shared_z_t + process_sd * z_g,t
eta_g,t = x_g,t @ beta_g + state_g,t
```

All `z` are independent standard normals. The first observation follows the first
state innovation; missing periods retain their place in this recursion. Setting
`group_sd=0` makes coefficients fully pooled. Setting `process_sd=0` removes group
state drift, and `shared_process_sd=0` removes future common shocks. Population
uncertainty still creates posterior dependence across groups. Group deviation
scales express a fixed amount of pooling; they are not estimated hyperparameters.

* Poisson: `y ~ Poisson(exposure * exp(eta))`.
* Negative binomial: the same mean `mu`, with `Var(y | eta)=mu+mu^2/dispersion`.
  Forecast simulation uses the exact Gamma-Poisson mixture.
* Gaussian: `y ~ Normal(eta, observation_sd^2)`.
* Hurdle: `P(y>0)=logistic(occurrence_eta)` and
  `log(y) | y>0 ~ Normal(severity_eta, observation_sd^2)`.
  Component 0 is severity, component 1 is occurrence; each has independent
  population/group regression priors and state innovations. Occurrence intercept
  prior mean is `occurrence_initial_mean`; severity uses `initial_mean`.

`coefficient_sd`, `group_sd`, `process_sd`, `shared_process_sd`,
`observation_sd`, and NB `dispersion` are **fixed specifications**, not posterior
draws. Only coefficients and trajectories are learned. Forecasts integrate their
posterior uncertainty and future shocks, conditional on these fixed scales.
The existing `BayesianHurdleLogNormal` has a different specification and remains
available unchanged.

## Inference, missingness, and numerical behavior

Inference uses block elliptical slice sampling around a Gaussian approximation of
the posterior. Before the chains start, a Newton search finds each component's
posterior mode, a quadratic replaces each observation's log likelihood there, and
the resulting Gaussian is factored. It depends on the data and the fixed scales
only, every chain uses the same one, and it does not change during a fit. A sweep
updates the population coefficients with the shared path, then each group's
coefficients with its own path, for each component. The slice likelihood is the
ratio of the exact posterior density to the approximation, so the draws target the
exact posterior. The sweep ends with an exact Gaussian draw of the population
coefficients given the groups'. For the Gaussian family and the hurdle's severity
component the approximation is the posterior and the draws are independent. Bracket
exhaustion aborts with an error. There is no adaptation, target-changing clipping, or
removal of inconvenient posterior draws.

The chains take their steps from the prior instead when the approximation cannot be
used. That happens when factoring it would take too long: from about 1,500 periods with
a positive `shared_process_sd` (930 with 100 groups), from about 1,200 predictors
without one, and sooner in panels with many predictors and also many groups or periods.
It also happens when scales, predictors or responses are too many orders of magnitude
apart for double precision. A hurdle's two components are separate: one without a usable
approximation leaves the other its own. Steps from the prior mix slowly unless counts
are small and series short: at default chain settings the worst R-hat was 1.1 to 4.3 on
the panels with counts of 10 and more in `benchmarks/dynamic_glm_mixing.py`. For a
longer panel with a shared path, use coarser periods or set `shared_process_sd=0`.

`summary()` and `sampler_stats["sampler"]` say what ran, also after a save and load:

| `sampler_stats["sampler"]` | Steps |
| --- | --- |
| `independent_gaussian` | independent draws from a Gaussian posterior |
| `approximation_elliptical_slice` | elliptical slices around the approximation |
| `block_elliptical_slice` | elliptical slices with steps from the prior |

`sampler_stats["fallback_reason"]` is `None` unless a component took its steps from the
prior. Then it is `too large to factor an approximation` or `no usable approximation`,
and the summary repeats it. A hurdle whose components differ names both, as in
`severity independent_gaussian, occurrence approximation_elliptical_slice`. A fit saved
by 0.16.0 or earlier always took its steps from the prior, and its reason is
`saved by an earlier version`.

Scale predictors to a standard deviation near 1, above all when counts are sparse. The
coefficients of a group, or of the population with the shared path, move together in one
slice. A raw predictor in the tens or more, such as a price, can make the
approximation much too wide in its own direction, and the short steps that forces hold
the other coefficients still. In one Poisson panel built to show this, with eight zero
counts and four predictors of size 10,000, the intercept's posterior standard deviation
is 0.96 and the draws gave about 0.07, with R-hat near 3. `warnings()` flags such a fit,
and with predictors of size 1 the same panel passes. Scaling changes the model's prior:
`coefficient_sd` and `group_sd` then describe the effect of one standard deviation of
the predictor instead of one unit.

Two kinds of input for which double precision fails are errors. In a model with
predictors, `exog` values, `coefficient_sd` and `group_sd` can be at most 1e50, in
`forecast` and `prior_predictive` too, because a product that overflows would hide the
sign of the sum it is part of. A fit whose steps come from the prior also stops if a
component's log likelihood is beyond 1e14 at a kept draw, where rounding would widen the
posterior.

With the approximation, the worst R-hat over 63 of that benchmark's 64 panels was
1.008. The smallest bulk ESS of 4,000 draws was 1,953 on panels of three groups, with
counts from 1 to 10,000, and 1,184 on 200 groups of 28 periods whose counts are mostly
zero. Those runs use the default chain settings, but `initial_mean` is the log of the
simulated level in all except 12 count panels. Those use the default 0 with counts near
100 and 1,000 over 10, 50 and 300 periods, and had a worst R-hat of 1.006 and a smallest
bulk ESS of 2,076. The panel left out, "poisson 1 T=20 sixty x", has 60 predictors, 57
observations and counts near 1, and mixes slowly: R-hat 1.1, bulk ESS 29. The panels are
simulated with the model's own random walks and say nothing about data the model does
not describe.
Inspect rank R-hat, bulk/tail ESS, and MCSE, or call `warnings()`, before using any fit.

`fit.diagnostics()` and `summary()` cover population/group coefficients and terminal
states. `fit.state_samples(component=0)` exposes all historical states, which are
not individually covered by the default report. `sampler_stats` reports likelihood
evaluation counts including warmup/thinning (an independent draw counts as one), fixed
scales, and joint group draws. Hamiltonian divergences and acceptance telemetry are
inapplicable.

NaN observations contribute no likelihood. Count zeros remain observed; positive
counts at zero exposure are rejected. Zero exposure deterministically produces zero
counts and supplies no information about the log rate when the observation is zero.
Exposure must be finite and nonnegative at every time, including missing periods.
It is supported only by the two count families. Count observations must be exact
nonnegative integers below `2^53`. All-missing panels generate a prior-target MCMC
fit; `prior_predictive` draws independent prior parameters directly.

A fit made with exposure has a rate per unit of exposure, so `fit.forecast(steps)`
raises until you pass `exposure` with shape `(group, steps)`. The same holds for
`ForecastSession.forecast()` and `forecast_scenarios()`; `backtest()` slices the
exposure you give it for both the fit and the forecast. Pass all ones to forecast the
count at unit exposure. A fit made without exposure has a rate per time step. It
forecasts without exposure, and if you do pass `exposure`, it multiplies that rate: 2
doubles the conditional mean. `prior_predictive` uses unit exposure when you pass none.

Hurdle zeros inform occurrence only. Positive amounts inform both components.
All-zero histories are supported: the severity posterior stays equal to its prior.
`occurrence_samples` contains occurrence probabilities and `positive_mean_samples`
contains `exp(severity_eta + observation_sd^2/2)`; these are available only for hurdle
forecasts. `mean_samples` includes the probability of zero.

Fixed finite Gaussian scales imply finite positive predictive moments at every
finite horizon and finite deterministic design. For observed finite data, each
likelihood is bounded as a function of the Gaussian latent variables; therefore
the posterior remains dominated by a constant times the Gaussian prior. There is
no inverse-gamma variance mixture whose exponential moments could fail to exist.
Mathematical finiteness does not guarantee floating-point representability: overflow,
positive-severity underflow, and unsupported Poisson rates raise an error for the
whole request. Forecast paths are never filtered to manufacture finite summaries.

## Prior predictive checks and persistence

```python
prior = model.prior_predictive(12, groups=2, chains=1, draws=2000, seed=14)
saved = fit.to_json()
restored = rustmc.DynamicGLMFit.from_json(saved)
future = [[1., 1., 2.], [1., 2., 2.]]  # fit used exposure, so its forecasts need it
assert np.array_equal(
    fit.forecast(3, exposure=future, seed=99).observation_samples,
    restored.forecast(3, exposure=future, seed=99).observation_samples,
)
```

The versioned JSON artifact validates posterior dimensions, finite coefficient and
state values, chain/draw counts, and observations. It records the fit's seed, so a
restored fit's `forecast()` without a seed draws what the original's does in the same
release. An artifact saved by 0.16.0 has a seed too, so after loading its default
forecast follows the current rule rather than 0.16.0's fixed `seed=43`. It retains all paired posterior
draws and missing observations, but not training exog/exposure, apart from the column
names of an exog given as DataFrames. Future designs and exposures are supplied
explicitly.

A fit is written as version 2 of the artifact, which records whether the fit had
exposure and which releases up to 0.16.0 cannot load. Version 1 artifacts still load,
and are saved again as version 1. They do not say whether the fit had exposure, so a
Poisson or negative binomial fit loaded from one raises when you forecast without
`exposure`. Pass the future exposure, or all ones if the fit had none.

`to_arviz()` exports named posterior draws and observations. These artifacts resume
forecasting; they do not resume an ESS chain.

Native validation includes an independent quadrature posterior for Poisson with
exposure, a lattice sum of the posterior of two groups over two periods for Poisson,
negative binomial and hurdle, Gaussian hierarchical conditional means/covariance, simulated count
regression and time drift recovery, NB tail/moments, hurdle zero frequency and tail,
and shared-shock horizon covariance. These are targeted checks, not a universal
calibration or mixing guarantee.
