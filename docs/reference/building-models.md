# Building models

A `ModelBuilder` collects priors, likelihoods and data keys. `build()` or `compile()`
turns it into something you can fit, and expressions of parameters say how they combine.
The guide is [custom graph models](../custom-models.md). [Fitting](fitting.md) has the
calls that sample these models, and [results and diagnostics](results.md) what they
return.

## Models

### `ModelBuilder`

```py
rmc.ModelBuilder(data=None, dims=None)

ModelBuilder.bernoulli_logit_likelihood(name, eta_expr, observed_key)
ModelBuilder.bernoulli_prior(name, p=0.5)
ModelBuilder.beta_prior(name, alpha, beta)
ModelBuilder.build()
ModelBuilder.compile()
ModelBuilder.data(name, dim=None)
ModelBuilder.deterministic(name, expression)
ModelBuilder.exponential_likelihood(name, eta_expr, observed_key)
ModelBuilder.exponential_prior(name, rate)
ModelBuilder.gamma_prior(name, alpha, beta)
ModelBuilder.half_normal_prior(name, sigma)
ModelBuilder.log_normal_likelihood(name, mu_expr, sigma, observed_key)
ModelBuilder.log_normal_prior(name, mu, sigma)
ModelBuilder.negative_binomial_likelihood(name, eta_expr, alpha, observed_key)
ModelBuilder.normal_likelihood(name, mu_expr, sigma, observed_key)
ModelBuilder.normal_prior(name, mu, sigma)
ModelBuilder.poisson_log_likelihood(name, eta_expr, observed_key)
ModelBuilder.poisson_prior(name, lam)
ModelBuilder.potential(name, expression)
ModelBuilder.student_t_prior(name, nu, mu=0.0, sigma=1.0)
ModelBuilder.uniform_prior(name, lower=0.0, upper=1.0)
ModelBuilder.vector_normal_prior(name, n, mu=0.0, sigma=1.0)
```

Constructs a model. Data can be bound at build time or passed later to `rmc.sample()`,
`rmc.batch_sample()`, or `rmc.sample_prior_predictive()`. `dims` maps a data key to a
named population dimension; keys left out use the compatibility dimension `"obs"`.

- `data`: `None`, or a dict from key to a 1-D or 2-D array with one row per observation.
- `dims`: `None`, or a dict from data key to dimension name. Keys that share a dimension
  must have the same number of rows.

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
[custom models](../custom-models.md).

`data()` and `deterministic()` return an [`Expr`](#expr); `potential()` and the likelihood
methods return `None`.

A builder raises [`ParameterError`](exceptions.md#parametererror) for a reference that
belongs to another builder, and at `build()` or `compile()` for two parameters of the same
name. It raises `ValueError` for a hyperparameter out of range, an expression where a
number or a `ParamRef` is needed, and a vector-valued `potential()`, and `TypeError` for an
argument of the wrong Python type.

#### Priors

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

`sigma`, `rate`, `nu`, `alpha`, `beta` and `lam` must be positive, `lower` must be below
`upper`, `p` must lie in [0, 1], and `n`, the number of elements, must be at least 1. The
`beta` of `gamma_prior` is a rate, so the mean is `alpha / beta`.

#### Hierarchical priors and automatic non-centering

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

#### Likelihoods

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
by an integer-valued data column. [Custom models](../custom-models.md) has the details.

`name` is the key under which `predict()` and `log_likelihood()` return this likelihood's
draws, and `observed_key` is the data key of the response. When a dataset is bound, the
response must be 0 or 1 for the Bernoulli, nonnegative integers for the Poisson and
negative binomial, nonnegative for the exponential and positive for the log-normal;
anything else raises `ValueError`. So does a missing (`NaN`) value in any key. A model
without a likelihood can be sampled, and gives draws of its priors, reweighted by any
`potential()`.

#### `build()`

```python
model = builder.build()
```

Returns a `ModelSpec`, the opaque handle passed to the sampling and predictive APIs.

#### `compile()`

```python
compiled = builder.compile()
```

Returns a `CompiledModel` containing immutable graph structure and a `DataSchema`, without
concrete observation payloads. Matrix column counts and parameter shapes are structural;
the observation row count belongs to each binding.

#### Context-manager contract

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

### `ModelSpec`

```py
class rmc.ModelSpec
```

A model definition from `ModelBuilder.build()`, with the data its builder had bound. It has
no public members. Pass it to [`sample`](fitting.md#sample),
[`batch_sample`](fitting.md#batch_sample) or
[`sample_prior_predictive`](fitting.md#sample_prior_predictive).

### `CompiledModel`

```py
class rmc.CompiledModel

CompiledModel.bind(data, id="0", strict=True, check_finite=True)
CompiledModel.from_json(text)
CompiledModel.log_density(data, position)
CompiledModel.pathfinder(
    data, num_paths=4, draws=1000, num_psis_draws=1000, num_elbo_draws=25,
    history_size=5, max_lbfgs_iters=1000, seed=42, threads=0, psis_resample=True,
    init=None, init_alpha=0.001, tol_obj=1e-12, tol_rel_obj=10000.0, tol_grad=1e-08,
    tol_rel_grad=10000000.0, tol_param=1e-08,
)
CompiledModel.sample(
    data, chains=4, draws=1000, warmup=500, seed=42, threads=0, step_size=0.0,
    target_accept=0.8, sampler="nuts", max_tree_depth=10, num_leapfrog_steps=15,
    show_progress=True, init=None, metric="auto",
)
CompiledModel.sample_batch(
    datasets, ids=None, shared=None, chains=1, draws=500, warmup=300, seed=42,
    sampler="nuts", step_size=0.0, target_accept=0.8, max_tree_depth=8,
    num_leapfrog_steps=15, show_progress=True, threads=1, chunk_size=64, errors="raise",
    seed_policy="cell_id_v1", init=None, metric="auto",
)
CompiledModel.sample_iter(datasets, **options)
CompiledModel.to_json()
```

A compiled model from `ModelBuilder.compile()`, to fit to one dataset after another
without compiling again.

| Member | Description |
|--------|-------------|
| `param_names` | Structural parameter names |
| `required_keys` | Predictor, response, and matrix keys required by the schema |
| `structure_id` | Process-local identity useful for checking structure reuse |
| `bind(data, id="0", strict=True, check_finite=True)` | Validate data and return a `BoundModel` |
| `sample(data_or_binding, **sampler_options)` | Sample one validated dataset and return `FitResult` |
| `pathfinder(data_or_binding, **options)` | Approximate the posterior of one dataset with Pathfinder and return `PathfinderResult`; see [Pathfinder](fitting.md#compiledmodelpathfinder) |
| `sample_batch(datasets, ids=None, shared=None, **sampler_options)` | Sample many datasets and return `BatchFit` in input order |
| `sample_iter(datasets, chunk_size=16, retention="full", completed_ids=(), parameters=None, **sampler_options)` | Fit a lazy stream of `(id, data)` pairs one chunk at a time and yield a `BatchItem` per dataset not skipped as completed; see [streaming batches](../streaming-batches.md) |

It also has these members:

| Member | Description |
|--------|-------------|
| `dimensions` | Dict from each key the schema requires to its dimension name |
| `log_density(data, position)` | The unnormalized log posterior density and its gradient, as `(float, array)`, at one point. `position` holds one unconstrained value per entry of `param_names`, and the gradient has its shape |
| `to_json()`, `CompiledModel.from_json(text)` | Save the model as text, without data, and load it again; see [saving a fitted graph model](../custom-models.md#saving-a-fitted-graph-model) |

`required_keys` lists a key once for each place the model uses it, so one used twice
appears twice. `bind(strict=False)` ignores keys the model does not read.
`bind(check_finite=False)` has no effect from Python: a value that is not finite raises
`ValueError` either way. `sample()` takes the arguments of [`sample`](fitting.md#sample),
`pathfinder()` has [its own section](fitting.md#compiledmodelpathfinder), and
`sample_iter()` is described under [`sample_iter`](fitting.md#sample_iter).

`sample_batch()` returns a [`BatchFit`](results.md#batchfit). These are its arguments
beyond those of `sample()`:

- `datasets`: a list of dicts or `BoundModel`s.
- `ids`: a list of names, or `None` for `"0"`, `"1"` and so on. The `id` of a `BoundModel`
  is not used.
- `shared`: a dict of arrays that every dataset uses.
- `threads`: how many datasets are fitted at the same time, from 1 to 4,096.
- `chunk_size`: how many datasets are handed to the threads at a time, at least 1.
- `seed_policy`: `"cell_id_v1"` derives each dataset's seed from `seed` and its ID, so a
  dataset's draws do not depend on its position. `"position_v0"` gives dataset `i` the seed
  `seed + (i << 32)`, as `batch_sample` does.
- `init`: `None`, or a dict from dataset ID to the starting positions `sample()` takes.

`BoundModel` exposes `id` and `n_obs` and can be reused only with the `CompiledModel`
that created it. In `sample_batch()`, keys supplied through `shared` are converted once
and cannot be shadowed by a per-dataset dictionary. A dataset given as a `BoundModel`
already holds every key, so any `shared` key is an error for that dataset. Dataset IDs
must be unique and match the number of datasets.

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

A missing, misspelled or badly shaped key raises `ValueError`, as does a sampler option out
of range.

### `BoundModel`

```py
class rmc.BoundModel
```

One dataset, checked against one `CompiledModel` by its `bind()`. `id` is the string given
to `bind()`, and `n_obs` the number of rows. Any other `CompiledModel` refuses it with
`ValueError`.

## Expressions

### `ParamRef`

```py
class rmc.ParamRef

ParamRef.cos()
ParamRef.exp()
ParamRef.log()
ParamRef.sigmoid()
ParamRef.sin()
ParamRef.softplus()
ParamRef.sqrt()
ParamRef.sum()
ParamRef.tanh()
```

A scalar parameter, as the scalar prior methods return it. Use it as a hyperparameter of a
later prior or in an expression. Each method applies the function named and returns an
[`Expr`](#expr). `beta @ "X"` with a scalar `beta` gives it one independent element for
each column of `X`, named `beta[0]`, `beta[1]` and so on, and needs `X` bound in the
builder; without that, `compile()` raises `ValueError` and asks for a
`vector_normal_prior()`.

### `VectorParamRef`

```py
class rmc.VectorParamRef
```

The parameter vector that `vector_normal_prior()` returns. It has no methods.
`v["group_key"]` picks one element for each row, by the integers in that data column,
counted from 0, and `v @ "X"` multiplies a matrix with as many columns as `v` has elements.
Both give an `Expr`. Other arithmetic on the vector raises
[`ParameterError`](exceptions.md#parametererror).

### `Expr`

```py
class rmc.Expr

Expr.cos()
Expr.exp()
Expr.log()
Expr.sigmoid()
Expr.sin()
Expr.softplus()
Expr.sqrt()
Expr.sum()
Expr.tanh()
```

An expression of parameters, data keys and numbers. It has one value, or one for each row.
`+`, `-`, `*`, `/`, `**` and unary `-` combine it with other expressions, `ParamRef`s,
numbers, and data keys given as strings. Each method returns a new `Expr`: `sigmoid()` is
`1 / (1 + exp(-x))`, `softplus()` is `log(1 + exp(x))`, and `sum()` adds the rows up.

#### `ParamRef` and `Expr` operators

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
