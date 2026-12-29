"""Named forecast draws, scenario forecasts, portable storage, and refit updates."""
from __future__ import annotations

from collections import abc
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .evaluation import _floats, _quantiles, _refuse_masked


def _conditional_mean_samples(result: Any) -> np.ndarray | None:
    """The conditional expected response draws of a native forecast, or None.

    Every native forecast names these draws ``mean_samples``. Unknown results
    without that attribute get no mean draws.
    """
    return getattr(result, "mean_samples", None)


def _cumulative(values: np.ndarray) -> np.ndarray:
    """Running totals along the horizon, as the native cumulative forecasts.

    ForecastDraws keeps only arrays (possibly aggregated or mixed across
    scenarios), not the native forecast, so the native accessors are not
    available here.
    """
    with np.errstate(over="raise", invalid="raise"):
        try:
            return values.cumsum(axis=-1)
        except FloatingPointError as error:
            raise ValueError("cumulative forecast exceeds finite floating-point range") from error


def _saved_label(label: Any) -> Any:
    """A series label as JSON holds it: tuples as lists, NumPy numbers as the equal Python ones."""
    def plain(part: Any) -> Any:
        if isinstance(part, tuple):
            return [plain(inner) for inner in part]
        # Not every NumPy scalar: a nanosecond datetime64's item() is a bare integer.
        value = part.item() if isinstance(part, np.generic) and part.dtype.kind in "biuf" else part
        if value is None or isinstance(value, (str, int)) or (isinstance(value, float) and np.isfinite(value)):
            return value
        raise TypeError(f"cannot save {label!r} as a series label; use strings, integers, finite floats of up to "
            "64 bits, None or tuples of them")
    return plain(label)


def _loaded_label(label: Any) -> Any:
    """Undo ``_saved_label``. A label is hashable, so a list can only have been a tuple."""
    return tuple(_loaded_label(part) for part in label) if isinstance(label, list) else label


@dataclass(frozen=True)
class NamedDesign:
    values: np.ndarray
    features: tuple[str, ...]

    def __post_init__(self) -> None:
        values = _floats(self.values, "design", copy=True)
        names = tuple(self.features)
        if values.ndim not in (2, 3) or values.shape[-1] != len(names) or not np.isfinite(values).all():
            raise ValueError("design must be finite (..., time, feature) data matching feature names")
        if len(set(names)) != len(names) or any(not isinstance(name, str) or not name for name in names):
            raise ValueError("feature names must be unique nonempty strings")
        columns = _feature_names(self.values)
        # A label 1.0 is named "1" here, but str(1.0) names it as well.
        if columns is not None and names != columns and names != _feature_names(self.values, str):
            raise ValueError(f"the DataFrame's columns {columns!r} do not match the features {names!r}; "
                "select its columns in the order of the features, or pass an array")
        values.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "features", names)

    def require_features(self, expected: Sequence[str]) -> np.ndarray:
        _require_features(self.features, expected)
        return self.values


def _require_features(names: tuple[str, ...], expected: Sequence[str]) -> None:
    if tuple(expected) != names:
        raise ValueError(f"future features {names!r} must match training order {tuple(expected)!r}")


def _label_name(label: Any) -> str:
    """The text of a column label; a whole number has one, as an int or a float, as in pandas."""
    whole = isinstance(label, (float, np.floating)) and float(label).is_integer()
    return str(int(label) if whole else label)


def _feature_names(design: Any, name: Callable[[Any], str] = _label_name) -> tuple[str, ...] | None:
    """The names a design carries, or None: a NamedDesign's features or a DataFrame's columns.

    ``columns``, ``dtypes`` and ``to_numpy`` identify a pandas or polars DataFrame without importing
    either. An xarray DataArray has no ``dtypes``, but has ``columns`` if a dimension is called that.
    A Series has one dimension, and ``columns`` if an entry is called that.
    Columns labeled 0, 1, ... only say their position, as in a frame made from an array, so they
    count as no names. A panel can be a list, or another sequence, with one DataFrame per series.
    """
    if isinstance(design, NamedDesign):
        return design.features
    if isinstance(design, abc.Sequence) and not isinstance(design, memoryview):
        panel = {None if isinstance(part, abc.Sequence) else _feature_names(part, name) for part in design}
        if len(panel) > 1:
            raise ValueError("every design of a panel must have the same column names in the same order")
        return panel.pop() if panel else None
    if (not all(hasattr(design, attribute) for attribute in ("columns", "dtypes", "to_numpy"))
            or getattr(design, "ndim", 2) != 2):
        return None
    # Names are text, because a missing label (NaN) does not equal itself. The text also tells 0
    # from False and from a NumPy time offset, which are integers equal to it.
    labels = tuple(design.columns)
    if all(isinstance(label, (int, float, np.integer, np.floating)) and _label_name(label) == str(position)
           for position, label in enumerate(labels)):
        return None
    names = tuple(name(label) for label in labels)
    if len(set(names)) != len(names):
        raise ValueError(f"DataFrame column names must be unique to be checked; got {names!r}")
    return names


@dataclass(frozen=True)
class ForecastDraws:
    """Joint paths with leading chain/draw axes and a final horizon axis.

    mean_samples, when present, are conditional expected responses. Observation
    draws also include realization noise. Intervals are pointwise equal-tailed.
    """
    observation_samples: np.ndarray
    mean_samples: np.ndarray | None = None
    dates: tuple[str, ...] | None = None
    series: tuple[Any, ...] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        observations = _floats(self.observation_samples, "observation_samples", copy=True)
        if observations.ndim not in (3, 4) or any(d == 0 for d in observations.shape) or not np.isfinite(observations).all():
            raise ValueError("draws must be finite (chain, draw, [series,] horizon) arrays")
        observations.setflags(write=False)
        object.__setattr__(self, "observation_samples", observations)
        if self.mean_samples is not None:
            means = _floats(self.mean_samples, "mean_samples", copy=True)
            if means.shape != observations.shape or not np.isfinite(means).all():
                raise ValueError("conditional mean draws must match observation draws and be finite")
            means.setflags(write=False)
            object.__setattr__(self, "mean_samples", means)
        if self.dates is not None:
            dates = tuple(str(x) for x in self.dates)
            if len(dates) != observations.shape[-1] or len(set(dates)) != len(dates):
                raise ValueError("dates must provide one unique label per horizon")
            object.__setattr__(self, "dates", dates)
        if self.series is not None:
            series = tuple(self.series)
            if observations.ndim != 4 or len(series) != observations.shape[2] or len(set(series)) != len(series):
                raise ValueError("series labels must uniquely identify the series axis")
            object.__setattr__(self, "series", series)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @classmethod
    def from_result(cls, result: Any, *, dates: Sequence[Any] | None = None, series: Sequence[Any] | None = None) -> ForecastDraws:
        if isinstance(result, ForecastDraws):
            return cls(result.observation_samples, result.mean_samples,
                result.dates if dates is None else tuple(dates),
                result.series if series is None else tuple(series), result.metadata)
        if series is None:
            from ._rustmc import BayesianHierarchicalForecast, ReconciledForecast
            if isinstance(result, BayesianHierarchicalForecast):
                series = result.program_names
            elif isinstance(result, ReconciledForecast):
                series = result.node_names
        return cls(result.observation_samples, _conditional_mean_samples(result),
            None if dates is None else tuple(dates), None if series is None else tuple(series),
            {"source": type(result).__name__, "uncertainty_kind": getattr(result, "uncertainty_kind", "posterior_predictive")})

    @property
    def observation_mean(self) -> np.ndarray:
        count = np.prod(self.observation_samples.shape[:2])
        return (self.observation_samples / count).sum(axis=(0, 1))

    @property
    def cumulative_observation_samples(self) -> np.ndarray:
        return _cumulative(self.observation_samples)

    def interval(self, level: float = 0.95, *, kind: str = "observation", cumulative: bool = False) -> tuple[np.ndarray, np.ndarray]:
        if not np.isfinite(level) or not 0 < level < 1:
            raise ValueError("level must lie strictly between zero and one")
        if kind not in ("observation", "mean"):
            raise ValueError("kind must be 'observation' or 'mean'")
        draws = self.observation_samples if kind == "observation" else self.mean_samples
        if draws is None:
            raise ValueError("this forecast does not expose conditional mean draws")
        if cumulative:
            draws = _cumulative(draws)
        pooled = draws.reshape((-1,) + draws.shape[2:])
        lower, upper = _quantiles(pooled, ((1-level)/2, (1+level)/2))
        return lower, upper

    def aggregate(self, weights: Sequence[float] | None = None) -> ForecastDraws:
        """Sum within each joint panel draw, preserving cross-series dependence."""
        if self.observation_samples.ndim != 4:
            raise ValueError("aggregation requires a series axis")
        if weights is None and self.metadata.get("source") == "ReconciledForecast":
            raise ValueError("these series are the nodes of a reconciled hierarchy, which already "
                "include their totals, so summing them counts each bottom series once per level; "
                "use the total node's draws, or pass weights")
        weight = np.ones(self.observation_samples.shape[2]) if weights is None else _floats(weights, "weights")
        if weight.shape != (self.observation_samples.shape[2],) or not np.isfinite(weight).all():
            raise ValueError("weights must contain one finite value per series")
        mean = None if self.mean_samples is None else np.einsum("cdsh,s->cdh", self.mean_samples, weight)
        return ForecastDraws(np.einsum("cdsh,s->cdh", self.observation_samples, weight), mean, self.dates,
            metadata={**self.metadata, "aggregation_weights": weight.tolist()})

    def expected_loss(self, decision: float, loss: Any, *, steps: Sequence[int] | None = None) -> Any:
        """Expected loss of ``decision`` over the observation draws; see ``rustmc.expected_loss``."""
        from ._rustmc import expected_loss
        return expected_loss(self, decision, loss, steps=steps)

    def optimal_decision(self, loss: Any, *, steps: Sequence[int] | None = None,
        candidates: Any = None, method: str = "auto") -> Any:
        """Decision minimising expected loss over the observation draws; see ``rustmc.decide``."""
        from ._rustmc import decide
        return decide(self, loss, steps=steps, candidates=candidates, method=method)

    def save(self, path: str | Path) -> None:
        """Store a versioned NumPy archive without Python pickle payloads."""
        series = None if self.series is None else [_saved_label(label) for label in self.series]
        metadata = json.dumps({"format": "rustmc.forecast", "version": 1, "dates": self.dates,
            "series": series, "metadata": self.metadata, "has_mean": self.mean_samples is not None}, allow_nan=False)
        arrays = {"observations": self.observation_samples, "metadata": np.array(metadata)}
        if self.mean_samples is not None:
            arrays["means"] = self.mean_samples
        with Path(path).open("wb") as handle:
            np.savez_compressed(handle, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> ForecastDraws:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            if metadata.get("format") != "rustmc.forecast" or metadata.get("version") != 1:
                raise ValueError("unsupported forecast artifact format/version")
            series = metadata["series"]
            return cls(archive["observations"], archive["means"] if metadata["has_mean"] else None,
                metadata["dates"], None if series is None else [_loaded_label(label) for label in series],
                metadata["metadata"])


@dataclass(frozen=True)
class ScenarioForecast:
    forecasts: Mapping[str, ForecastDraws]
    probabilities: Mapping[str, float]

    def mixture(self, *, draws: int = 1000, seed: int = 42) -> ForecastDraws:
        """Draw a mixture of whole paths; scenario weights are independent of posterior parameters."""
        if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 1:
            raise ValueError("draws must be a positive integer")
        # In label order, so that mixtures of separate series at one seed draw the
        # same scenario whatever order each lists them in.
        labels = sorted(self.forecasts, key=str)
        if not labels or set(labels) != set(self.probabilities):
            raise ValueError("scenario probabilities must identify every forecast")
        probabilities = np.array([self.probabilities[label] for label in labels], dtype=float)
        if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0, rtol=1e-10, atol=1e-12):
            raise ValueError("scenario probabilities must be nonnegative and sum to one")
        first = self.forecasts[labels[0]]
        for forecast in self.forecasts.values():
            if forecast.observation_samples.shape[2:] != first.observation_samples.shape[2:] or forecast.dates != first.dates or forecast.series != first.series:
                raise ValueError("scenario target shapes and coordinates must agree")
        rng = np.random.default_rng(seed)
        choices = rng.choice(len(labels), draws, p=probabilities/probabilities.sum())
        output = np.empty((draws,) + first.observation_samples.shape[2:])
        has_mean = all(f.mean_samples is not None for f in self.forecasts.values())
        means = np.empty_like(output) if has_mean else None
        for scenario_index, label in enumerate(labels):
            selected = np.flatnonzero(choices == scenario_index)
            forecast = self.forecasts[label]
            flat = forecast.observation_samples.reshape((-1,) + output.shape[1:])
            positions = rng.integers(len(flat), size=len(selected))
            output[selected] = flat[positions]
            if means is not None:
                means[selected] = forecast.mean_samples.reshape(flat.shape)[positions]
        metadata = {"scenario_labels": labels, "probabilities": probabilities.tolist(), "draw_kind": "scenario_mixture"}
        # The series of a reconciled forecast are hierarchy nodes that include their own
        # totals; keep the marker so aggregate() still refuses to sum them unweighted
        # whenever a reconciled scenario can be drawn.
        if any(probability > 0 and forecast.observation_samples.ndim == 4
               and isinstance(forecast.metadata.get("source"), str)
               and forecast.metadata["source"] == "ReconciledForecast"
               for forecast, probability in zip(map(self.forecasts.get, labels), probabilities)):
            metadata["source"] = "ReconciledForecast"
        return ForecastDraws(output[np.newaxis], None if means is None else means[np.newaxis], first.dates, first.series,
            metadata)


def forecast_scenarios(fit: Any, scenarios: Mapping[str, Any], *, probabilities: Mapping[str, float] | None = None,
    seed: int | None = None, dates: Sequence[Any] | None = None, **kwargs: Any) -> ScenarioForecast:
    """Forecast each specified future design and retain conditional scenario results.

    Scenario ``label`` is forecast with ``forecast_cell_seed(seed, label, "forecast")``.
    Without ``seed`` the base is the fit's ``default_forecast_seed``, derived from
    the seed it was fitted with, so calling this twice on one fit gives the same
    draws. An object without that attribute uses 43, the earlier fixed default.
    """
    from ._rustmc import forecast_cell_seed
    if seed is None:
        fitted = fit.fit if isinstance(fit, ForecastSession) else fit
        seed = getattr(fitted, "default_forecast_seed", 43)
    if not scenarios or any(not isinstance(label, str) or not label for label in scenarios):
        raise ValueError("scenarios must have nonempty string names")
    _refuse_masked(kwargs.get("exposure"), "exposure")
    outputs = {}
    for label, design in scenarios.items():
        values = design.values if isinstance(design, NamedDesign) else _floats(design, "scenario exog")
        if values.ndim not in (2, 3):
            raise ValueError("scenario exog must have time and feature axes")
        if _feature_names(design) is not None and not isinstance(fit, ForecastSession):
            raise ValueError("named scenario designs, DataFrames included, require a ForecastSession to verify training "
                "feature identities; for a fit, pass arrays with their columns in training order")
        result = fit.forecast(values.shape[-2], exog=design if isinstance(fit, ForecastSession) else values,
            seed=forecast_cell_seed(seed, label, "forecast"), **kwargs)
        outputs[label] = ForecastDraws.from_result(result, dates=dates)
    probs = dict(probabilities) if probabilities is not None else {key: 1/len(outputs) for key in outputs}
    result = ScenarioForecast(outputs, probs)
    # Validate weights/shape without consuming or changing caller seeds.
    result.mixture(draws=1, seed=seed)
    return result


class ForecastSession:
    """Maintain data for a forecasting model and refit its parameter posterior on update.

    update is an explicit full Bayesian refit, not a fixed-parameter filtering
    approximation. Existing model and fit objects remain available to the caller.
    """
    def __init__(self, model: Any, observations: Any, *, exog: NamedDesign | Any = None,
        exposure: Any = None, fit_kwargs: Mapping[str, Any] | None = None):
        self.model = model
        self.observations = _floats(observations, "observations", copy=True)
        self.features = _feature_names(exog)
        self.exog = None if exog is None else _floats(exog.values if isinstance(exog, NamedDesign) else exog, "exog", copy=True)
        self.exposure = None if exposure is None else _floats(exposure, "exposure", copy=True)
        self.fit_kwargs = dict(fit_kwargs or {})
        if any(key in self.fit_kwargs for key in ("exog", "exposure")):
            raise ValueError("pass exog/exposure directly so the session retains them for updates")
        self.fit = self._fit(self.observations, self.exog, self.exposure, self.fit_kwargs)

    def _fit(self, observations: np.ndarray, exog: np.ndarray | None, exposure: np.ndarray | None, options: Mapping[str, Any]) -> Any:
        options = dict(options)
        if exog is not None:
            options["exog"] = exog
        if exposure is not None:
            options["exposure"] = exposure
        return self.model.fit(observations, **options)

    def update(self, observations: Any, *, exog: NamedDesign | Any = None, exposure: Any = None, **fit_kwargs: Any) -> Any:
        new_y = _floats(observations, "observations")
        if new_y.ndim != self.observations.ndim or new_y.shape[:-1] != self.observations.shape[:-1] or not new_y.shape[-1]:
            raise ValueError("new observations must preserve series dimensions and add time points")
        if (exog is None) != (self.exog is None) or (exposure is None) != (self.exposure is None):
            raise ValueError("updates must supply the same design/exposure fields used for training")
        new_x = self._future_design(exog)
        if new_x is not None and (new_x.shape[:-2] != new_y.shape[:-1] or new_x.shape[-2] != new_y.shape[-1]):
            raise ValueError("update design must align with new observations")
        new_e = None if exposure is None else _floats(exposure, "exposure")
        if new_e is not None and new_e.shape != new_y.shape:
            raise ValueError("update exposure must align with new observations")
        y = np.concatenate((self.observations, new_y), axis=-1)
        x = None if new_x is None else np.concatenate((self.exog, new_x), axis=-2)
        e = None if new_e is None else np.concatenate((self.exposure, new_e), axis=-1)
        options = {**self.fit_kwargs, **fit_kwargs}
        fitted = self._fit(y, x, e, options)
        # Only mutate session after the complete refit succeeds.
        self.observations, self.exog, self.exposure, self.fit_kwargs, self.fit = y, x, e, options, fitted
        return fitted

    def _future_design(self, exog: Any) -> np.ndarray | None:
        if exog is None:
            return None
        names = _feature_names(exog)
        if self.features is not None:
            if names is None:
                raise ValueError("future exog must be a NamedDesign or a DataFrame with named columns, to verify "
                    "training feature identities")
            _require_features(names, self.features)
        elif names and self.exog is not None:
            raise ValueError("the session was trained without feature names, so the names of this design cannot be "
                "checked; train it on a NamedDesign or a DataFrame, or pass an array with its columns in training order")
        return _floats(exog.values if isinstance(exog, NamedDesign) else exog, "exog")

    def forecast(self, steps: int, *, exog: Any = None, dates: Sequence[Any] | None = None, **kwargs: Any) -> ForecastDraws:
        if exog is not None:
            kwargs["exog"] = self._future_design(exog)
        _refuse_masked(kwargs.get("exposure"), "exposure")
        return ForecastDraws.from_result(self.fit.forecast(steps, **kwargs), dates=dates)
