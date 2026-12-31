# Regression and calendar seasonality

This page covers two things you add to an existing forecasting model: external
predictors, through the `exog` argument, and calendar seasonality, through Fourier
terms. Read it if your series responds to something you can measure — price,
promotions, weather — or repeats on a known period. It also documents time-varying
observation rows on `LinearGaussianStateSpace`.

For the basics of fitting and evaluating a forecast, start with
[forecasting workflows](forecasting-workflows.md).

`BayesianLocalLevel`, `BayesianLocalLinearTrend`, and
`BayesianSeasonalLocalLevel` accept keyword-only `exog` and `coefficient_prior`
arguments in `fit`. An exogenous fit returns `BayesianRegressionFit`. Fits without
exogenous data retain their original result classes and sampling paths.

```python
import numpy as np
import rustmc as rmc

# A promotion flag and a price change, and a series that responds to both.
rng = np.random.default_rng(0)
n = 120
promotion = rng.binomial(1, 0.25, n).astype(float)
price_change = rng.normal(0.0, 0.5, n)
level = np.cumsum(rng.normal(0.0, 0.15, n))
y = level + 0.9 * promotion - 0.4 * price_change + rng.normal(0.0, 0.3, n)

model = rmc.BayesianLocalLevel(
    rmc.InverseGammaPrior(3.0, 0.08),
    rmc.InverseGammaPrior(3.0, 0.4),
    initial_mean=0.0, initial_variance=4.0,
)
X = np.column_stack([promotion, price_change]).astype(float)
prior = rmc.GaussianCoefficientPrior(
    mean=np.zeros(2), covariance=np.diag([1.0, 0.25]),
)
fit = model.fit(y, exog=X, coefficient_prior=prior,
                chains=4, draws=2000, warmup=1000, seed=42)

# Future predictors are required, with the columns in their fitting order.
X_future = np.column_stack([
    rng.binomial(1, 0.25, 12).astype(float),
    rng.normal(0.0, 0.5, 12),
])
forecast = fit.forecast(steps=12, exog=X_future, seed=43)
lower, upper = forecast.interval(0.95)
cumulative_lower, cumulative_upper = forecast.cumulative_interval(0.95)
```

Choose coefficient and variance priors for the scales of your observations and
features. Coefficient covariance must be finite, symmetric, and strictly positive
definite. The coefficient prior is independent of the variance priors. Coefficients
remain uncertain and constant through time; the observation design changes.
The coefficients join the structural states as extra states with exactly zero process
noise. Each sweep updates every variance with a slice step given the others, with all of
those states integrated out by a Kalman filter. A retained draw then samples the
coefficients and the terminal structural state jointly.

Training `exog` must have shape `(len(y), features)` and contain finite numbers,
including at missing observations. `NaN` in `y` preserves the calendar position;
infinite observations are rejected. Fitting requires one finite observation per
inferred variance, the observation variance included: two for a local level, three
for a local linear trend or a stochastic seasonal.
Every forecast requires finite future `exog` with shape `(steps, features)`.
Columns have positional identity: supply them in the same order used for fitting.
If both designs are DataFrames, `forecast()` raises when their
[column names](reference/forecasting-workflow.md#exog-column-names) or the order of them differ. It cannot
detect swapped columns in an array. Constant or collinear columns are allowed under
proper priors, but their separate effects can remain weakly identified, especially
alongside a structural level or trend.

`get_samples_2d()` retains variance arrays with shape `(chains, draws)`,
`coefficients` with shape `(chains, draws, features)`, and `terminal_state` with
shape `(chains, draws, structural_dimension)`. Every forecast uses its corresponding
joint coefficient, terminal-state, and variance draw. Forecast sample arrays have
shape `(chains, draws, steps)`:

- `regression_samples` is the contribution `X_future @ beta`.
- `level_samples` (also `state_samples`) is the structural level.
- `slope_samples` or `seasonal_samples` exposes the applicable structural component.
- `mean_samples` is the complete conditional mean, including regression.
- `observation_samples` includes future observation noise.
- `cumulative_observation_samples` sums the same observation path over time.

Intervals are pointwise equal-tailed posterior-predictive intervals. Forecasts are
conditional on supplied future features; random future feature scenarios are not
modeled. Static uncertain coefficients do not implement time-varying coefficients.
Each filter pass costs approximately `O(T * (structural_dimension + features)^2)`, and a
sweep makes several passes per variance. Designs with many features therefore need
measured runtime planning.

## Fourier seasonality and short histories

`fourier_design(count, period, harmonics, start=0)` produces sine/cosine calendar
columns. Use an explicit small number of harmonics and regularizing coefficient
priors. This is fixed harmonic seasonality; it differs from stochastic dummy
seasonality in `BayesianSeasonalLocalLevel`.

The result has shape `(count, 2 * harmonics)`, with columns ordered
`sin(1), cos(1), sin(2), cos(2), ...`, and no intercept column. The one exception is
the Nyquist harmonic: when `2 * harmonics == period` its sine is identically zero and
is omitted, so `fourier_design(5, 12, 6)` has 11 columns, not 12. `harmonics` must lie
between 1 and `period // 2`, and `period` must be at least 2. `start` shifts the phase,
so `fourier_design(12, period, harmonics, start=len(y))` continues the training design
without a discontinuity.

```python
period, harmonics = 12, 2
X = rmc.fourier_design(len(y), period, harmonics)
prior = rmc.GaussianCoefficientPrior(np.zeros(X.shape[1]),
                                     0.5 * np.eye(X.shape[1]))
fit = model.fit(y, exog=X, coefficient_prior=prior)
X_future = rmc.fourier_design(12, period, harmonics, start=len(y))
forecast = fit.forecast(12, exog=X_future)
```

To build Fourier columns together with intervention, changepoint and your own
regressor columns, with future rows that line up with the training rows, use
`TimeDesign`; see [interventions and changepoints](interventions.md).

`start` is the integer calendar index of the first row. Continue the training origin
into forecasting, including missing observations. Harmonics must be between one and
`floor(period / 2)`. Column order is `sin(1), cos(1), sin(2), cos(2), ...`; at the
even-period Nyquist harmonic, only its cosine is included. For example, period 12
with 6 harmonics has 11 columns. No intercept is added automatically.

The stochastic seasonal model also accepts short histories with at least three finite
observations; there is no full-cycle or period-dependent finite-count requirement.
This permits 12- and 18-month annual histories and short weekly histories. It does
not establish that the data identify seasonality. Assess sensitivity to initial-state,
coefficient, and variance priors and compare rolling-origin forecasts against a
simple baseline. Truncated Fourier models reduce state dimension for long periods.

## Fixed-parameter time-varying observation rows

`LinearGaussianStateSpace.with_observation_rows(rows)` returns a model with one
finite observation vector per training time. Filtering, smoothing, and FFBS use the
matching row, including across missing observations. Supply future rows explicitly:

```python
# One finite observation row per training time, shaped (time, state_dim). Here a
# known seasonal exposure scales the level rather than entering as a predictor.
fixed_model = rmc.LinearGaussianStateSpace.local_level(0.1, 0.3)
season = 2.0 * np.pi * np.arange(len(y)) / 12.0
Z_train = (1.0 + 0.25 * np.sin(season)).reshape(-1, 1)
future_season = 2.0 * np.pi * (len(y) + np.arange(12)) / 12.0
Z_future = (1.0 + 0.25 * np.sin(future_season)).reshape(-1, 1)

varying = fixed_model.with_observation_rows(Z_train)
smoothed = varying.smooth(y)
forecast = varying.forecast(y, steps=12, future_observation_rows=Z_future)
```

The future row count must equal `steps`; every row width must equal state dimension.
If both sets of rows are DataFrames, `forecast()` also checks their
[column names](reference/forecasting-workflow.md#exog-column-names).
Joint forecast covariance uses both corresponding horizon rows. Transition and
process matrices remain constant. These fixed-parameter forecasts still condition on
the supplied variances, unlike the fitted Bayesian regression forecasts.
