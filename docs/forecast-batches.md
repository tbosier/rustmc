# Independent forecasting batches and diagnostics

This page covers fitting one forecasting model to many series in a single call, with
each series fitted independently and identified by a stable ID. Read it if you forecast
hundreds or thousands of series on a schedule and need per-series failures collected
rather than fatal.

These fits share no information between series. When series should inform each other,
use the pooled panel model in [dynamic GLMs](dynamic-glm.md) instead.

`BayesianLocalLevel`, `BayesianSeasonalLocalLevel`, `BayesianLocalLinearTrend`,
`BayesianAR`, and `BayesianHurdleLogNormal` expose native independent-cell fitting:

```python
import numpy as np
import rustmc as rmc

prior = rmc.InverseGammaPrior(3.0, 0.4)
model = rmc.BayesianLocalLevel(
    process_variance_prior=prior, observation_variance_prior=prior,
)
batch = model.fit_batch(
    [np.array([0.2, 0.4, np.nan, 0.7]), np.array([1.0, 0.9, 1.2])],
    ids=["north", "south"],
    chains=4, draws=500, warmup=250, seed=42,
    threads=4, chunk_size=32, errors="collect",
)
print(batch.ids, batch.errors)
print(batch["north"].summary())
forecast = batch.forecast(12, seed=43, threads=4, errors="collect")
paths = forecast["north"].observation_samples  # chain × draw × horizon
```

Without `seed`, `batch.forecast()` forecasts each cell with that cell's own
`default_forecast_seed`, derived from the cell's fit seed, so
`batch.forecast(12)["north"]` has the same draws as `batch["north"].forecast(12)`.
With `seed`, cell `id` forecasts with `forecast_cell_seed(seed, id, "forecast")`, as
before. Either way a cell's seed depends only on the seeds and its ID, so its draws do
not depend on `threads`, `chunk_size` or the other cells.

`ids` are required, unique, exact UTF-8 strings; returned order matches input order.
`models=[model_for_north, model_for_south]` supplies per-cell priors and structural
configuration, including different seasonal periods or AR orders. An entry of
`None` uses the calling model. Histories may be ragged. Missing observations retain
their time positions for the state-space models; AR continues to require finite
histories. Sampling controls are shared across the call. AR uses exact independent
conjugate draws, so it has no warmup or thinning: in a mixed batch `warmup` and
`thin` apply to the Gibbs cells only (500 and 1 when omitted), and a batch of only
AR cells refuses either one.

`errors="collect"` returns successful fits alongside a mapping of cell ID to error
text. Both validation and numerical errors are isolated; failed entries in `.results`
are `None`, and indexing a failed ID raises its error. `errors="raise"` stops
scheduling work after an observed failure; already-running workers may finish.
Duplicate IDs, wrong batch lengths, or invalid execution options always raise.
`batch.diagnostics()` maps successful IDs to parameter reports and failed IDs to
`None`; `batch.warnings()` maps them to fit warnings the same way, and
`batch.flagged()` lists the successful IDs with a failed check (see
[fit warnings](reference.md#fit-warnings-and-batch-triage)). A seasonal local-level
cell with the default independent noise, with or without `exog`, and a
local-linear-trend cell fitted with `exog` are always flagged, for their [known limitation](reference.md#slow-state-variance-mixing). Forecast errors follow the same contract, including previous fit failures.

One private Rayon pool serves the entire call, including nested chain work. `threads`
and `chunk_size` must be positive; the default worker limit is one. Native execution
releases the GIL. `chunk_size` bounds cells dispatched simultaneously; it **does not**
bound retained output memory. Fit objects retain all posterior parameter draws, and
forecast objects retain all joint paths. For bounded retention, submit slices of a
larger workload, persist their summaries or draws, then release each batch before
submitting the next slice. Accessing `.results` or an individual fit/forecast creates
a new Python object that shares the cell's draws or paths rather than copying them;
array attributes such as `observation_samples` are still fresh NumPy copies.

Seeds depend on `(seed, cell_id, domain)` followed by each sampler's existing
model/domain/chain derivation, never cell position or worker scheduling. The cell
encoding is version-one FNV-1a over ASCII `rustmc-cell-v1`, the 64-bit little-endian
seed, the 64-bit little-endian UTF-8 ID byte length, ID bytes, and domain bytes
(`fit` or `forecast`). `forecast_cell_seed(seed, cell_id, domain="fit")` exposes this
contract for single-cell reproduction. Keep seeds and IDs unchanged when reordering,
chunking, subsetting, or resuming. Different chains and cells use distinct streams;
64-bit hashes have the usual theoretical collision possibility. IDs are not Unicode
normalized. Exact numerical reproducibility is guaranteed for the same build and
platform; floating-point libraries can differ across platforms.

Batch forecasts preserve each model's paired posterior parameters and coherent future
path. Aggregation across cells represents independent series and introduces no shared
shocks or hierarchical dependence. To make the forecasts of a hierarchy's nodes add
up, see [forecast reconciliation](reconciliation.md), which also explains what
independent draws mean there.

All five fitted models and hierarchical Gibbs fits expose `summary()`, `diagnostics()`,
`warnings()`, and a `sampler_stats` dictionary. Parameter reports reuse rank-normalized folded split
R-hat, bulk/tail ESS, mean MCSE, and 94% empirical HDIs. These HDIs summarize parameter
draws; forecast intervals retain their existing equal-tailed semantics. Local and trend
reports cover learned variances and retained terminal states. Seasonal reports include
**every** terminal seasonal state coordinate; AR reports cover all coefficients and
innovation variance. Historical latent states are not retained by these models.

Slice-within-Gibbs and exact conjugate sampling have no Hamiltonian divergences or Metropolis
acceptance rate: both statistics are `None`. `numerical_failures=0` describes a successful
fit; numerical failures terminate the affected cell and appear separately in batch
errors. Nonfinite traces, parameters whose draws never move, and chains of fewer than
four draws have unavailable convergence metrics (`None` in Python), the same rule
HMC/NUTS fits follow. Chains that each sit still at a different value are not hidden:
they report an infinite R-hat and a small ESS. A one-chain fit can have split
diagnostics, but `independent_chain_comparison=False` makes clear that it cannot
compare independent chains. Finite diagnostics do not prove convergence,
identification, or model adequacy.

Regression batches accept `exog=[X_cell, ...]` and
`coefficient_priors=[GaussianCoefficientPrior(...), ...]`. Both lists align with
`ids`; `None` entries select an ordinary non-regression cell. Designs may differ in
history length and coefficient count across cells. Supply the corresponding
`exog=[X_future_cell, ...]` to `batch.forecast(steps, ...)`. Missing or malformed
future designs are per-cell errors; a design is also rejected for a cell fitted
without regression. Static Fourier designs from `fourier_design` use this same
contract, preserving their time origin in the future rows. Regression diagnostics
include every coefficient, variance, and terminal structural state coordinate.

Batch calls reject more than 25,000,000 retained scalar values (approximately 200 MB
of raw float storage, excluding containers), using conservative component counts.
Each cell also checks its sampler's workspace against this limit: two square matrices
of the state dimension per chain, and for regressions one design row per time step. Oversized individual cells produce collected errors; a combined retained
budget overflow is a batch-level error. Checked products reject counts/horizons
that would otherwise overflow allocation sizes. These are allocation guards, not
an exact peak-RSS guarantee. Use smaller caller-managed batches to retain larger
workloads, and reduce draws or model dimension for a single oversized cell.
