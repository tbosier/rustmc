"""rustmc's warmup metrics against each other on the head-to-head hierarchical models.

Run: python -m benchmarks.metric_comparison [--output record.json] [--seeds N]
                                            [--metric NAME ...] [--model NAME ...]

Fits the varying-intercept models (500 rows in 20 groups and 5000 rows in 100
groups) and eight schools from ``benchmarks/head_to_head.py`` with rustmc alone,
under each ``metric``, with the head-to-head cell's chains, warmup and draws (4,
1000, 1000) and one thread. Varying-intercept fit ``k`` uses dataset ``k`` and
seed ``data_seed + k``, exactly as the head-to-head study does, so every metric
sees the same datasets and seeds; eight schools has one dataset, so its fits
differ only in the seed.

Per fit it records the smallest bulk ESS over parameters, the largest R-hat,
post-warmup divergences, leapfrog steps (warmup and draws, from the transition
records), leapfrog steps per smallest bulk ESS, wall seconds, and whether the fit
passes this script's gate (R-hat at most 1.01, no divergences, smallest bulk ESS at
least 400; the release checks also look at tail ESS and posterior error, which this
does not), with the same ArviZ statistics the head-to-head study uses. Step-size
searches during warmup are not transitions and are not counted in the leapfrog
steps; see ``docs/reference.md`` for how often each metric runs one.

The rustmc this measures is whichever ``import rustmc`` finds; point PYTHONPATH at
a fresh build (``scripts/dev_pytest.sh`` shows how).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.head_to_head import (
    Cell,
    build_rustmc_model,
    draw_statistics,
    make_data,
    rustmc_data,
    scalar_names,
)
from benchmarks.protocol import BenchmarkConfig, environment_metadata, package_version

METRICS = ("auto", "diag", "dense", "fisher_diag", "low_rank")
MODELS = (("varying_intercept", 500, 20), ("varying_intercept", 5000, 100),
          ("eight_schools", 8, 8))
MAX_RHAT = 1.01
MIN_BULK_ESS = 400.0


def fit_once(compiled, cell: Cell, index: int, metric: str) -> dict[str, Any]:
    bound = rustmc_data(cell, make_data(cell, index))
    start = time.perf_counter()
    fit = compiled.sample(bound, chains=cell.chains, warmup=cell.warmup, draws=cell.draws,
                          seed=cell.data_seed + index, threads=cell.threads,
                          show_progress=False, metric=metric)
    seconds = time.perf_counter() - start
    report = fit.transition_diagnostics()
    samples = fit.get_samples_2d()
    idata = fit.to_arviz(include_log_likelihood=False)
    diverging = np.asarray(idata.sample_stats["diverging"].values)
    draws = {name: np.asarray(samples[name], dtype=float) for name in scalar_names(cell)}
    stats = draw_statistics(draws, diverging)
    steps = int(report["total_leapfrog_steps"])
    passed = (stats["max_rhat"] <= MAX_RHAT and stats["divergences"] == 0
              and stats["min_bulk_ess"] >= MIN_BULK_ESS)
    return {"index": index, "seed": cell.data_seed + index, "metric": metric,
            "seconds": seconds, "leapfrog_steps": steps,
            "leapfrog_steps_per_min_bulk_ess": steps / stats["min_bulk_ess"],
            "passed_gate": bool(passed),
            **{key: stats[key] for key in ("min_bulk_ess", "mean_bulk_ess", "min_tail_ess",
                                           "max_rhat", "divergences")}}


def summarize(fits: list[dict[str, Any]]) -> str:
    def spread(key: str, digits: int = 3) -> str:
        values = [fit[key] for fit in fits]
        return (f"{np.median(values):.{digits}g} [{min(values):.{digits}g}, "
                f"{max(values):.{digits}g}]")

    return (f"min ESS {spread('min_bulk_ess', 4):<24} R-hat {spread('max_rhat', 4):<26} "
            f"div {sum(fit['divergences'] for fit in fits):>4}  steps/minESS "
            f"{spread('leapfrog_steps_per_min_bulk_ess'):<22} s {spread('seconds'):<20} "
            f"pass {sum(fit['passed_gate'] for fit in fits)}/{len(fits)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, help="write the complete JSON record here")
    parser.add_argument("--seeds", type=int, default=6, help="fits per model and metric")
    parser.add_argument("--metric", action="append", choices=METRICS)
    parser.add_argument("--model", action="append", help="only this model name; repeatable")
    args = parser.parse_args(argv)
    metrics = args.metric or list(METRICS)
    import rustmc

    from benchmarks.head_to_head import _revision, file_sha256
    import rustmc._rustmc as extension

    record: dict[str, Any] = {
        "schema": 1,
        "revision": _revision(),
        "extension_sha256": file_sha256(extension.__file__),
        "versions": {name: package_version(name) for name in ("rustmc", "arviz", "numpy")},
        "environment": environment_metadata(replace(BenchmarkConfig(), threads=1)),
        "command": " ".join(sys.argv).replace(str(Path.home()), "~"),
        "gate": {"max_rhat": MAX_RHAT, "divergences": 0, "min_bulk_ess": MIN_BULK_ESS},
        "cells": [],
    }
    print(f"rustmc {rustmc.__version__} from {rustmc.__file__}")
    for model, rows, columns in MODELS:
        if args.model and model not in args.model:
            continue
        cell = replace(Cell(model, rows, columns, threads=1), datasets=args.seeds)
        compiled = build_rustmc_model(cell)
        row: dict[str, Any] = {"cell": cell.name, "chains": cell.chains, "warmup": cell.warmup,
                               "draws": cell.draws, "fits": {}}
        for metric in metrics:
            fits = [fit_once(compiled, cell, index, metric) for index in range(cell.datasets)]
            row["fits"][metric] = fits
            print(f"{cell.name:<38} {metric:<12} {summarize(fits)}")
            sys.stdout.flush()
        record["cells"].append(row)
        if args.output:
            args.output.write_text(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
