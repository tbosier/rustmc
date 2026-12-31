# Get started

This page takes you from installation to a fitted model you can read: a small
regression, its diagnostics, and a prediction with uncertainty. It assumes you know
what a prior and a posterior are, and nothing about rustmc. Ten minutes.

Install the Python package with `pip install rustmc`. NumPy is required; ArviZ and
Matplotlib are optional through `pip install "rustmc[viz]"`.

## Estimate an instrument's gain

```python
import numpy as np
import rustmc as rmc

rng = np.random.default_rng(42)
x = np.linspace(-2, 2, 100)
y = 0.3 + 1.2 * x + rng.normal(0, 0.2, len(x))

model = rmc.ModelBuilder()
offset = model.normal_prior("offset", 0.0, 1.0)
gain = model.normal_prior("gain", 1.0, 0.5)
noise = model.half_normal_prior("noise", 0.5)
model.normal_likelihood("reading", offset + gain * "x", noise, "y")
compiled = model.compile()
fit = compiled.sample(
    {"x": x, "y": y}, chains=4, warmup=1000, draws=1000,
    seed=42, show_progress=False,
)
print(fit.summary())
```

```text
4 chains × 1000 draws per chain

Parameter        mean      std     hdi_3%    hdi_97%   ess_bulk   ess_tail    r_hat  mcse_mean
──────────────────────────────────────────────────────────────────────────────────────────────
offset         0.2898   0.0154     0.2622     0.3185       3917       2606   1.0003   0.000245
gain           1.1790   0.0135     1.1535     1.2039       3447       2391   1.0011   0.000230
noise          0.1561   0.0114     0.1354     0.1782       3459       2679   1.0006   0.000196
──────────────────────────────────────────────────────────────────────────────────────────────
Mean accept rate: 0.92  │  Divergences: 0
```

The data were made with an offset of 0.3 and a gain of 1.2, and the 94% intervals
(`hdi_3%` to `hdi_97%`) contain both. The fit estimates the offset, gain, and measurement
noise together. Choose
priors in the units of your measurements.

Inspect R-hat, bulk/tail effective sample size, Monte Carlo error, and divergences.
R-hat near one and enough effective samples are necessary checks, not proof that the
model describes your data. Compare predictive draws with observations too.

```python
prediction = fit.predict({"x": np.array([-1.0, 0.0, 1.0])}, seed=43)
interval = np.quantile(prediction["reading"], [0.025, 0.975], axis=(0, 1))
print(interval)
```

Draws have `(chain, draw, observation)` axes. `expected=True` returns conditional
means; the default also samples observation noise.

![One hundred readings against the input, with the 50% and 90% ranges for a new reading as nested bands around a straight line.](assets/figures/calibration-day.svg#only-light)
![One hundred readings against the input, with the 50% and 90% ranges for a new reading as nested bands around a straight line.](assets/figures/calibration-night.svg#only-dark)

Reuse `compiled` for another instrument. Use a [batch](examples/repeated-calibration.md)
for independent fits or one [partial-pooling model](examples/site-effects.md) for
related groups. See [custom models](custom-models.md) for the full construction API.

## Two ways of sampling

A model that you write with `ModelBuilder` compiles to a graph, and NUTS or HMC samples it.
The forecasting models do not use that graph. Each has a sampler of its own that uses the
structure of the model: Gibbs steps over the variances with the states integrated out,
exact draws, or elliptical slice sampling.

The same code computes R-hat, effective sample size and Monte Carlo error for both, so
`summary()`, `diagnostics()` and `warnings()` read the same way. The rest differs:

- A graph fit has `predict()`, which returns a dict of arrays. A forecasting fit has
  `forecast(steps)`, which returns a forecast object. `RunoffFit` has neither. The guide to
  each model says what it returns.
- A forecasting fit has no divergences and no acceptance rate, so those fields are `None`.
- Where the draws are exact and independent there is no warmup. `sampler_stats` says which
  sampler ran.

For source builds, follow the repository's
[contributing guide](https://github.com/tbosier/rustmc/blob/main/CONTRIBUTING.md).
