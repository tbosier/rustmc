# Decisions and reconciliation

Two things to do with the draws of a forecast: choose the action with the lowest expected
loss, and make the forecasts of a hierarchy add up. The guides are
[decisions from forecast draws](../decisions.md) and
[forecast reconciliation](../reconciliation.md).

## Decisions from predictive draws

See [Decisions from forecast draws](../decisions.md) for a worked example.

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

### `decide`

```py
rmc.decide(draws, loss, *, steps=None, candidates=None, method="auto")
```

Returns a [`Decision`](#decision): the closed form for a loss that has one, and otherwise the
candidate with the lowest average loss over the draws. The arguments are described
[above](#decisions-from-predictive-draws). A quantile of the draws is interpolated between
two of them, so its average loss can be slightly above the lowest one; the
[guide](../decisions.md) gives the bound.

### `expected_loss`

```py
rmc.expected_loss(draws, decision, loss, *, steps=None)
```

Returns an [`ExpectedLoss`](#expectedloss), the average loss of the finite number
`decision` over the draws. The other arguments are those of [`decide`](#decide).

### `Decision`

```py
class rmc.Decision
```

What `decide()` returns.

| Attribute | Description |
|---|---|
| `decision` | The decision, a float in units of the outcome |
| `method` | How it was found: `"quantile"`, `"mean"`, `"median"` or `"grid"` |
| `quantile` | The probability of the quantile, or `None` for the other methods |
| `expected_loss` | Average loss of the decision over the draws |
| `expected_loss_mcse`, `expected_loss_ess` | Monte Carlo standard error and effective sample size of that average |
| `candidates`, `curve` | The candidates, and the average loss of each, `(candidate,)` |
| `batch_decisions` | The decision computed from each part of each chain alone, `(chain, block)` |
| `decision_mcse` | Monte Carlo standard error of the decision, from those; `nan` for a grid search |
| `on_grid_edge` | `True` if a grid search chose the first or last candidate |

The standard errors measure only the error from using finitely many draws, not whether the
model is right.

### `ExpectedLoss`

```py
class rmc.ExpectedLoss
```

What `expected_loss()` returns: `decision`, the decision scored, `value`, its average loss,
and `mcse` and `ess`, the Monte Carlo standard error and effective sample size of that
average.

### `AsymmetricLinearLoss`

```py
rmc.AsymmetricLinearLoss(*, under, over)
```

`under * (y - a)` when the outcome `y` is above the decision `a`, and `over * (a - y)` when it
is below. Its best decision is the `under / (under + over)` quantile of the outcome, which
is the attribute `quantile`. `under` and `over` are readable as attributes too. They must be
finite, not negative and not both 0, or it raises `ValueError`.

### `SquaredLoss`

```py
rmc.SquaredLoss()
```

`(y - a) ** 2`. Its best decision is the mean of the outcome.

### `AbsoluteLoss`

```py
rmc.AbsoluteLoss()
```

`abs(y - a)`. Its best decision is the median of the outcome.

### `PiecewiseLinearLoss`

```py
rmc.PiecewiseLinearLoss(shortfall, loss)
```

A loss that is linear between knots, and continues along its first and last segments past
them. `decide` searches the candidates for its best decision.

- `shortfall`: at least two values of `y - a`, strictly increasing.
- `loss`: the loss at each, as many values.

Both are readable as attributes. Bad knots raise `ValueError`.

## Reconciliation

### `Hierarchy`

```py
rmc.Hierarchy(summing_matrix, node_names=None)

Hierarchy.from_labels(labels, *, total="total", separator="/")
```

Which series add up to which.

- `summing_matrix`: 0s and 1s shaped `(node, bottom series)`, the aggregates first and the
  identity matrix last.
- `node_names`: one unique name per row, or `None` for `node_0` and so on.

`Hierarchy.from_labels(labels)` builds one from a path of strings for each bottom series,
such as `("east", "store 1")`, all of the same length. It names each node by its path, joined
with `separator`, and the top node `total`.

| Attribute | Description |
|---|---|
| `node_names`, `node_count` | All nodes, in the order of the rows |
| `aggregate_names`, `aggregate_count` | The aggregates, which come first |
| `bottom_names`, `bottom_count` | The bottom series |
| `summing_matrix` | A copy of the matrix |
| `is_nested` | Whether the nodes form one tree |
| `levels`, `parents` | Depth and parent of each node, or `None` when the hierarchy is not nested. The top node has level 0 and parent `None` |

An invalid hierarchy raises `ValueError`. See
[describe the hierarchy](../reconciliation.md#describe-the-hierarchy).

### `reconcile`

```py
rmc.reconcile(draws, hierarchy=None, *, method, residuals=None, history=None)
```

Changes the draws of every node so that they add up within each draw, and returns a
[`ReconciledForecast`](#reconciledforecast).

- `draws`: an array shaped `(chain, draw, node, step)` in the order of
  `hierarchy.node_names`; a dict from node name to `(chain, draw, step)`; a
  [`ForecastDraws`](forecasting-workflow.md#forecastdraws) with a series axis; a
  [`ForecastBatchForecast`](forecasting-models.md#forecastbatchforecast) whose IDs are the
  node names; or a
  [`BayesianHierarchicalForecast`](forecasting-models.md#bayesianhierarchicalforecast).
- `hierarchy`: a [`Hierarchy`](#hierarchy). Only the last kind of draws can do without one.
- `method`: `"bottom_up"`, `"top_down_average_proportions"`,
  `"top_down_forecast_proportions"`, `"ols"`, `"wls_struct"`, `"wls_var"` or
  `"mint_shrink"`; see [choose a method](../reconciliation.md#choose-a-method).
- `residuals`: for `"wls_var"` and `"mint_shrink"`, one-step forecast errors shaped
  `(time, node)`, or a dict from node name.
- `history`: for `"top_down_average_proportions"`, the observed bottom series shaped
  `(time, bottom series)`, or a dict from bottom name.

Every refusal raises `ValueError`, including `residuals` or `history` given to a method that
does not use them. Draw `(c, d)` of every node must belong to one joint draw: see
[draws must be joint draws](../reconciliation.md#draws-must-be-joint-draws).

### `ReconciledForecast`

```py
class rmc.ReconciledForecast

ReconciledForecast.interval(level=0.95)
ReconciledForecast.node_samples(name)
ReconciledForecast.observation_quantile(probability)
```

| Member | Description |
|---|---|
| `observation_samples` | Draws of every node that add up, `(chain, draw, node, step)` |
| `node_samples(name)` | Draws of one node, `(chain, draw, step)`; `ValueError` for an unknown name |
| `observation_mean` | Means, `(node, step)` |
| `observation_quantile()` | Quantiles, `(node, step)` |
| `interval()` | Central interval of each node at each step, two `(node, step)` arrays |
| `hierarchy`, `node_names`, `node_count` | The nodes |
| `method` | The method used |
| `shrinkage_intensity` | The weight `"mint_shrink"` gave the diagonal, from 0 to 1; `None` for other methods |
| `chains`, `draws`, `steps`, `interval_kind` | As on [every forecast](forecasting-models.md#arguments-and-members-they-share) |
| `uncertainty_kind` | That of the forecast passed in, or `None` for an array or dict |
