"""Forecast retail sales, and check the forecast against what happened.

Sales of beer, wine and liquor stores in the United States have a strong season, a
steady rise, and one shock that nobody forecast. This example fits eight years of
monthly sales, forecasts the next two years, and then repeats that at ten dates to see
whether the ranges can be trusted.

The [data](../assets/data/liquor-store-sales.csv) are from the Monthly Retail Trade Survey
of the US Census Bureau: NAICS 4453, millions of dollars, not adjusted for season or
prices. FRED publishes them as series MRTSSM4453USN.
"""
# %% [markdown]
# ## Data
#
# The model adds a level, a trend and a season, so it fits the logarithm of sales. A
# season that adds 0.4 to the logarithm multiplies sales by about 1.5, in any year.

# %%
from pathlib import Path

import numpy as np
from rustmc import StructuralComponent as C, StructuralModel, VarianceParameter as V

data = Path(__file__).resolve().parent.parent / "docs/assets/data/liquor-store-sales.csv"
month = np.genfromtxt(data, delimiter=",", skip_header=1, usecols=0, dtype=str)
sales = np.genfromtxt(data, delimiter=",", skip_header=1, usecols=1)
print(f"{len(sales)} months, {month[0]} to {month[-1]}")

# %% [markdown]
# ## Model
#
# A trend for the level and its growth, and a season made of five waves that repeat every
# 12 months. The growth and the season are learned, and stay the same over the eight
# years. The level may drift from month to month.
#
# How far the level may drift decides how fast the range widens, so the prior on it needs
# care. This one had the best score of eight that were compared on forecasts made from 2000
# to 2012. Every result below comes from later years.

# %%
YEARS, AHEAD = 8, 24


def forecast(end, seed=1):
    """Sales paths for the 24 months after `end`, from the 8 years before it."""
    history = np.log(sales[end - 12 * YEARS : end])
    model = StructuralModel(
        [
            C.trend(
                "trend",
                V.inverse_gamma(3, 0.0004),  # how far the level drifts in a month
                V.fixed(0),  # one growth rate for the whole history
                initial_mean=[history[0], 0.0],
                initial_covariance=[[0.04, 0.0], [0.0, 0.0004]],
            ),
            C.seasonal("season", period=12, harmonics=5, innovation=V.fixed(0),
                       initial_variance=0.04),
        ],
        observation_variance=V.inverse_gamma(3, 0.0008),
    )
    fit = model.fit(history, chains=4, warmup=1000, draws=1000, seed=seed)
    failed = [w for w in fit.warnings() if w["status"] == "fail"]
    paths = fit.forecast(AHEAD, seed=seed + 1).observation_samples
    return np.exp(paths.reshape(-1, AHEAD)), failed


# %% [markdown]
# ## Two years ahead
#
# The last 24 months are held out. Each of the 4,000 paths is one possible future, so a
# total for a year is the sum along each path, and its range follows from those sums.
# Adding up the ends of the monthly ranges would give a range that is too wide.
#
# ![Monthly sales from 2016 with a 24 month forecast. The held-out months lie inside the 90% range.](../assets/figures/retail-forecast-day.svg#only-light)
# ![Monthly sales from 2016 with a 24 month forecast. The held-out months lie inside the 90% range.](../assets/figures/retail-forecast-night.svg#only-dark)

# %%
end = len(sales) - AHEAD
paths, failed = forecast(end)
actual = sales[end:]
low, middle, high = np.quantile(paths, [0.05, 0.5, 0.95], axis=0)
print(f"history to {month[end - 1]}, failed checks: {len(failed)}")
print("month     forecast   90% range         actual")
for i in (1, 7, 13, 19, 23):
    print(f"{month[end + i]}   {middle[i]:7.0f}   {low[i]:6.0f} to {high[i]:6.0f}   {actual[i]:6.0f}")
first = paths[:, :12].sum(axis=1)
print(f"\nfirst 12 months: {np.median(first):.0f}, "
      f"90% range {np.quantile(first, 0.05):.0f} to {np.quantile(first, 0.95):.0f}, "
      f"actual {actual[:12].sum():.0f}")

# %% [markdown]
# ## At other dates
#
# One good forecast says little. The same model at ten dates, two years ahead each time:
#
# ![The same forecast made at six dates. The one made in October 2019 misses the jump in sales of spring 2020.](../assets/figures/retail-dates-day.svg#only-light)
# ![The same forecast made at six dates. The one made in October 2019 misses the jump in sales of spring 2020.](../assets/figures/retail-dates-night.svg#only-dark)

# %%
print("history to   in 50% range   in 90% range   median error")
inside = np.zeros(2, dtype=int)
for back in range(9, -1, -1):
    end = len(sales) - AHEAD - 12 * back
    paths, failed = forecast(end)
    actual = sales[end : end + AHEAD]
    q = np.quantile(paths, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    half = np.sum((actual >= q[1]) & (actual <= q[3]))
    most = np.sum((actual >= q[0]) & (actual <= q[4]))
    inside += half, most
    error = np.median(np.abs(q[2] / actual - 1))
    note = "failed checks" if failed else ""
    print(f"{month[end - 1]}   {half:7d} of 24   {most:6d} of 24   {error:12.1%}   {note}".rstrip())
print(f"all months   {inside[0] / 240:12.0%}   {inside[1] / 240:12.0%}")

# %% [markdown]
# A 90% range should hold 90% of months. Of the 92 months here that came before March 2020,
# only one is outside its range. Then sales jumped, and no model fitted in October 2019 could
# know. The later misses have another cause. Growth fell from 9% a year to about 1% after
# 2021, and this model assumes one growth rate for all eight years, so it carries the fast
# years forward with too much confidence.
#
# Good diagnostics did not warn about any of this. They say that the sampler found the
# posterior of this model, not that the model fits the business. Only the comparison with
# what happened shows that, so run it on your own series before you use a range. The guide
# to [forecasting workflows](../forecasting-workflows.md) has the tools for it.
