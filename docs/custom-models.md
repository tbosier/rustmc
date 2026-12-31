# Custom graph models

This page is the full `ModelBuilder` construction API: the expression language,
population dimensions, group indexing, custom log-density terms, prediction, and
saving a model to disk. Read it once you have fitted the model in
[Get started](getting-started.md) and want to write your own.

These models are fitted by NUTS or HMC. The forecasting models are built and fitted
differently; see [forecasting workflows](forecasting-workflows.md) instead.

`ModelBuilder` expressions compile to the native differentiable graph. Parameters,
constants, and data expressions support `+`, `-`, `*`, `/`, power, negation,
`exp()`, `log()`, `sqrt()`, `sigmoid()`, `tanh()`, `softplus()`, `sin()`, and
`cos()`. Vector arithmetic is elementwise, scalars broadcast, and `sum()` reduces
a vector to a scalar. Mixing references from different builders is rejected.
The existing `beta * "x"` and `beta @ "X"` forms retain their fused linear and
matrix multiplication kernels.

Declare population dimensions using `ModelBuilder(..., dims={data_key: dimension})`.
Unspecified keys use the compatibility dimension `"obs"`. Each dimension has an
independent row count, validated whenever data is bound. Equal row counts do not
make distinct named dimensions interchangeable. `m.data("x", dim="customers")`
also declares a data expression's dimension. Parameter indexing uses a data key,
for example `z["group"]`; indices must be finite integers within the vector
parameter's declared bounds.

A bare data-key string is accepted wherever an expression operand is, so a gathered
parameter can multiply a predictor directly: `beta["group"] * "x"` gives each group its
own slope on `x`. `builder.data("x")` is the explicit spelling of the same operand, and
is the one to use when a dimension needs declaring with `dim=`.

```python
import numpy as np
import rustmc

observed = {
    "group": np.array([0, 1, 0]),
    "x": np.array([1., 2., 3.]),
    "amount": np.array([2., 4., 3.]),
    "occurred": np.array([0., 1., 0., 1., 1.]),
}
m = rustmc.ModelBuilder(observed, dims={
    "group": "severity", "x": "severity", "amount": "severity",
    "occurred": "occurrence",
})
mu = m.normal_prior("mu", 0., 2.)
tau = m.half_normal_prior("tau", 1.)
z = m.vector_normal_prior("z", 2, 0., 1.)
beta = m.normal_prior("beta", 0., 1.)
predictor = mu + tau*z["group"] + beta*m.data("x")
m.normal_likelihood("severity_response", predictor, 1., "amount")
m.bernoulli_logit_likelihood("occurrence_response", mu, "occurred")
m.deterministic("expected_amount", predictor)
compiled = m.compile()
fit = compiled.sample(observed, chains=2, draws=500, warmup=500,
                      show_progress=False)

future = {"group": np.array([1, 0]), "x": np.array([4., 5.])}
expected = fit.predict(future, expected=True, sizes={"occurrence": 4})
realized = fit.predict(future, seed=123, sizes={"occurrence": 4})
```

`predict` returns named arrays with `(chain, draw, observation)` axes. Expected
responses condition on each parameter draw; realized responses additionally draw
observation noise. Future predictors determine their dimensions' sizes; `sizes`
sets dimensions with no future predictors. Response arrays are not required. One that is
in `data` must be finite, but its values do not affect the predictions. Its length sizes a
dimension that has neither predictors nor an entry in `sizes`; with none of the three, the
training size is kept.
A matrix given as a DataFrame must have the training DataFrame's columns in the same
order; see [matrix columns](reference/building-models.md#matrix-column-names).

A response that the model also reads as data is an exception: as a predictor in any
likelihood, or in a deterministic or a potential. `data` must hold it, like any other
predictor, and its values decide what is computed from it. In a backtest, pass values that
were known at the forecast origin. The response observed later would give the forecast part
of the outcome it is scored on.

`posterior_predictive(data=...)` retains the legacy flattened `(sample, observation)`
shape and optional posterior subsampling. Generic prediction applies a fitted graph
to new data; recursive state propagation belongs to the structural forecasting API.

`fit.deterministics()` returns scalar `(chain, draw)` or vector
`(chain, draw, observation)` arrays. It also accepts future `data` and `sizes`.
Parameter, response, and deterministic output names must be unique, including
expanded vector parameter names. `fit.metadata` reports kernel, axes, chain/draw
counts, and observation dimension sizes.

Use `m.potential("name", scalar_expression)` to add a supported native log-density
term. Reduce vector contributions explicitly with `.sum()`. For example,
`m.potential("penalty", -0.1*(beta**4))` changes the target density. A potential
supplies no random generator, so `sample_prior_predictive` rejects models containing
potentials instead of silently ignoring them. The ordinary prior predictive API
includes named deterministics for models without potentials.

`compiled.log_density(data, position)` returns the scalar target and its gradient;
`position` uses unconstrained coordinates in `compiled.param_names` order. This is
useful for independent finite-difference checks. User-defined native Rust targets
can use the separate `LogDensity` interface.

`compiled.to_json()` produces the `rustmc.graph-model` version 1 declarative
artifact. `rustmc.CompiledModel.from_json(text)` recompiles and validates it. The
artifact stores dimensions, matrix widths, priors, likelihoods, potentials, and
deterministics; training payloads and binding defaults are excluded. A restored
model must be bound to data before fitting. This is now the only compiled-model
artifact format: the older data-owning Rust `CompiledModelArtifact` and the
`rustmc_core::compiled_model` module it lived in have been removed.

An expression may nest at most 12,000 operations, and one more raises `ValueError`.
A sum built in a loop, `mu = mu + b * "x"`, nests one operation per term. For more
terms than that, put the coefficients in a vector parameter and use a matrix product,
`beta @ "X"`, which nests nothing at any width, or add the terms in groups and then
add the groups. `to_json()` refuses a model that `from_json()` would not load.

## Saving a fitted graph model

`fit.to_json()` creates a `rustmc.graph-fit` artifact, version 4 or 5, and
`rustmc.FitResult.from_json(text)` restores it. This fitted artifact includes the
compiled declarative model, keyed training data, every stored chain/draw position,
parameter names/order, and sampler telemetry. Unlike a compiled-model artifact,
it contains observed data. The format is defined in the Rust core, so the same file
loads in Rust with `rustmc_core::model::ModelFit::from_json`, and saving is
deterministic: one fit always produces the same bytes. `fit.model` provides the compiled model with those
training defaults, so it can be bound and fitted again independently.

```python
from pathlib import Path

Path("fit.json").write_text(fit.to_json())
restored = rustmc.FitResult.from_json(Path("fit.json").read_text())
replayed = restored.predict(future, seed=123, sizes={"occurrence": 4})
```

Given identical future inputs and prediction seed, restored predictions reproduce
the original arrays exactly. Stored positions include the native sampler result's
**constrained graph parameters** and exact **unconstrained sampler positions**
when parameter transforms are present. The latter preserve valid tail draws even
when a constrained value rounds to a transform boundary. Display variables and
deterministics are reconstructed from the model. RNG and adaptation state are not
stored, so the format replays predictions and diagnostics rather than resuming an
interrupted chain.

Loading recompiles the declarative model, binds and validates training dimensions,
checks parameter identity, position shape/support, finite target values/gradients,
and diagnostic chain/draw dimensions. Divergent transitions may contain nonfinite
energy errors; these use explicit JSON string tokens instead of nonstandard numeric
literals. Other numeric payloads must be finite. JSON loading executes no pickled
objects or user code. The version 1 compiled-model format remains unchanged.

Version 1 fits remain readable when their constrained values can be inverted to
finite valid positions; their original coordinates cannot be recovered exactly
after a rounded transformation. Saving a restored version 1 fit upgrades it to
version 2 using the reconstructed coordinates.

Version 3 adds the energy of every transition and, for NUTS, the maximum tree depth
the chains ran with, which E-BFMI and tree-depth saturation are computed from (see
[fit warnings](reference/results.md#fit-warnings-and-batch-triage)). Versions 1 and 2 store
neither, so a fit restored from one reports those two checks as unavailable, and
saving it writes version 2 again, which readers older than version 3 can still load.
A version 1 or 2 artifact that carries energies is refused.

Version 4 adds, for each NUTS transition, why its tree stopped: a U-turn, a
divergence or the tree-depth limit. A NUTS fit restored from version 3 has none, so
it reports `max_tree_depth_hits` as `None`, and saving it writes version 3 again.
An artifact before version 4 that carries termination reasons is refused, and so is
one whose reasons disagree with their trees: a divergence on a transition not
flagged divergent, or an exhausted depth on a tree below the limit or with fewer
than `2^depth - 1` leapfrog steps.

Version 5 adds the column names of matrices that were given as DataFrames, so that a
restored fit still checks the columns it predicts from. A fit without any is saved as it
was before, in version 4 or the older one its telemetry allows. Fits restored from
versions 1 to 4 have no names, and their predictions accept the columns in any order. An
artifact before version 5 that carries names is refused, and so is a version 5 artifact
without any, or with repeated names or a number of names other than the matrix's width.
