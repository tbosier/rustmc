---
hide:
  - navigation
---

# Bayesian forecasts and models that you run again and again

<div class="lede" markdown>
rustmc fits small Bayesian models from Python and does the sampling in Rust. It is made
for repeated work: a forecast for each product, a calibration for each instrument, a new
fit every Monday. You get thousands of possible futures instead of one number, so a total
or a cost keeps its uncertainty.
</div>

```bash
pip install rustmc
```

<div class="hero" markdown>
![Monthly sales of US liquor stores. The last 24 months are a forecast with its 50% and 90% ranges, and dots show what happened. Most dots lie in the lower half of the range.](assets/figures/retail-forecast-day.svg#only-light){ .large }
![Monthly sales of US liquor stores. The last 24 months are a forecast with its 50% and 90% ranges, and dots show what happened. Most dots lie in the lower half of the range.](assets/figures/retail-forecast-night.svg#only-dark){ .large }
![Monthly sales of US liquor stores. The last 24 months are a forecast with its 50% and 90% ranges, and dots show what happened. Most dots lie in the lower half of the range.](assets/figures/retail-forecast-phone-day.svg#only-light){ .small }
![Monthly sales of US liquor stores. The last 24 months are a forecast with its 50% and 90% ranges, and dots show what happened. Most dots lie in the lower half of the range.](assets/figures/retail-forecast-phone-night.svg#only-dark){ .small }
</div>

<div class="caption" markdown>
Sales of US beer, wine and liquor stores, forecast two years ahead from the eight years
before. Dots are what happened. The axis starts at $4 billion. This one went well: 21 of the 24 months fell inside
the 90% range. Over ten starting dates it was 79% of months, and the
[example](examples/retail-sales.md) shows where the model fails and why.
</div>

## Which model fits your data

| What you have | Model | Guide |
|---|---|---|
| A series with a trend, seasons, or drivers such as price | `StructuralModel` | [Structural forecasts](structural-forecasting.md) |
| A level that drifts, with or without one season | `BayesianLocalLevel`, `BayesianSeasonalLocalLevel` | [Forecasting workflows](forecasting-workflows.md) |
| Counts for related groups, such as orders by store | `BayesianDynamicGLM` | [Dynamic counts and pooling](dynamic-glm.md) |
| Many zeros and an occasional amount | `BayesianHurdleLogNormal` | [Sparse amounts](sparse-amounts.md) |
| Events that are paid over several later periods | `DirichletMultinomialRunoff` | [Payment runoff](runoff.md) |
| Forecasts that must add up to a total | `reconcile` | [Reconciliation](reconciliation.md) |
| A promotion or a price change to measure | `StructuralModel` | [Interventions](interventions.md) |
| A regression, or a model of your own | `ModelBuilder` | [Get started](getting-started.md), then [custom models](custom-models.md) |

Whichever you choose, [compare it with a simple baseline](forecasting-workflows.md#compare-at-historical-forecast-origins)
on past dates before you rely on it.

## The code for this forecast

Download [liquor-store-sales.csv](assets/data/liquor-store-sales.csv) to run it. The model
adds up a trend and a season on the logarithm of sales.

```python
import numpy as np
from rustmc import StructuralComponent as C, StructuralModel, VarianceParameter as V

sales = np.genfromtxt("liquor-store-sales.csv", delimiter=",", skip_header=1, usecols=1)
history = np.log(sales[-120:-24])  # eight years; the last two are held out

model = StructuralModel(
    [
        C.trend("trend", V.inverse_gamma(3, 0.0004), V.fixed(0),
                initial_mean=[history[0], 0], initial_covariance=[[0.04, 0], [0, 0.0004]]),
        C.seasonal("season", period=12, harmonics=5, innovation=V.fixed(0),
                   initial_variance=0.04),
    ],
    observation_variance=V.inverse_gamma(3, 0.0008),
)
fit = model.fit(history, chains=4, warmup=1000, draws=1000, seed=1)
paths = np.exp(fit.forecast(24, seed=2).observation_samples)  # (chain, draw, month)

year = paths[:, :, :12].sum(axis=2)
low, middle, high = np.quantile(year, [0.05, 0.5, 0.95])
print(f"next 12 months: ${middle:,.0f}M, 90% range ${low:,.0f}M to ${high:,.0f}M")
print(f"what happened:  ${sales[-24:-12].sum():,.0f}M")
```

```text
next 12 months: $71,684M, 90% range $67,444M to $76,066M
what happened:  $68,290M
```

The range for the year comes from adding up each path first. Adding the ends of the monthly
ranges would give a range that is too wide.

## When to use something else

rustmc suits you if you know the model and fit it often. It does not suit you if you are
still looking for the model. Its modeling language is small on purpose: a handful of
distributions, elementwise arithmetic, group indexing and matrix products.
[PyMC](https://www.pymc.io) and [Stan](https://mc-stan.org) cover far more and have much
larger communities. They are the right start for a model that you have not written before.

rustmc is alpha software. The Python package is supported on Python 3.9 to 3.14 and needs
only NumPy. The Rust API still changes.
