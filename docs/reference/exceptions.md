# Exceptions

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
- `rustmc.ParameterError`: a parameter reference `ModelBuilder` cannot resolve, such as
  one from another builder. Its other refusals, such as a `sigma` of 0 or less, raise
  plain `ValueError`.
- Plain `ValueError`: argument checks every model shares, such as array conversion,
  column names, interval levels, quantile probabilities, batch options, `fourier_design`,
  `DesignTerm` and `TimeDesign` ([interventions and changepoints](../interventions.md)),
  and every refusal from forecast reconciliation (`Hierarchy`, `reconcile`).

`TypeError` and `OverflowError` are not `ValueError`s. Python raises the first for an
argument of the wrong type, and the second for a negative number where a count or seed is
needed, or one too large for 64 bits.

### `InferenceError`

```py
class rmc.InferenceError(ValueError)
```

Forecasting models raise it: see
[what they raise](forecasting-models.md#arguments-and-members-they-share). So does a loss that
is not finite in [`decide`](decisions-and-reconciliation.md#decide) and
[`expected_loss`](decisions-and-reconciliation.md#expected_loss). The message says what was
refused. A graph model raises `ValueError` instead.

### `StateSpaceError`

```py
class rmc.StateSpaceError(ValueError)
```

Raised by [`LinearGaussianStateSpace`](structural-models.md#lineargaussianstatespace) for
invalid parameters, data or numerical updates, and by the specification of a
[`StructuralModel`](structural-models.md#structuralmodel).

### `ParameterError`

```py
class rmc.ParameterError(ValueError)
```

Raised by [`ModelBuilder`](building-models.md#modelbuilder) for a reference it cannot resolve:
one from another builder, two parameters of the same name, or arithmetic on a whole vector
parameter.
