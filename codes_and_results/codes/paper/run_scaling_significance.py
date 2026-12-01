#!/usr/bin/env python3
"""Paired question bootstrap for BLOOM correlation scaling."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from build_paper_assets import BLOOM_MODELS, RESULTS, data_ratio, load_model, load_pooled

OUT = RESULTS / "paper" / "experiments"
TABLES = RESULTS / "paper" / "tables"
SEED = 20260721
BOOTSTRAPS = 10_000


def corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def vectors(mode: str) -> tuple[list[int], np.ndarray, np.ndarray]:
    roots = load_pooled("roots_pooled_P.json")
    model_counts = {
        model: {
            "en": load_model(model, "English"),
            "zh": load_model(model, "Chinese"),
        }
        for model, _, _ in BLOOM_MODELS
    }
    qids, p_values, model_values = [], [], []
    for qid, row in sorted(roots.items()):
        p, _ = data_ratio(row, mode)
        if p is None:
            continue
        values = []
        valid = True
        for model, _, _ in BLOOM_MODELS:
            en = model_counts[model]["en"].get(qid, (0, 0, 0))
            zh = model_counts[model]["zh"].get(qid, (0, 0, 0))
            if mode == "en":
                yes, no = en[0], en[1]
            elif mode == "zh":
                yes, no = zh[0], zh[1]
            else:
                yes, no = en[0] + zh[0], en[1] + zh[1]
            if yes + no < 3:
                valid = False
                break
            values.append(yes / (yes + no))
        if valid:
            qids.append(qid)
            p_values.append(float(p))
            model_values.append(values)
    return qids, np.asarray(p_values), np.asarray(model_values)


def percentile_interval(values: np.ndarray) -> list[float]:
    finite = values[np.isfinite(values)]
    return [float(x) for x in np.percentile(finite, [2.5, 97.5])]


def two_sided_sign_p(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    lower = (np.count_nonzero(finite <= 0) + 1) / (len(finite) + 1)
    upper = (np.count_nonzero(finite >= 0) + 1) / (len(finite) + 1)
    return float(min(1.0, 2 * min(lower, upper)))


def analyze_mode(mode: str, rng: np.random.Generator) -> dict[str, Any]:
    qids, p, m = vectors(mode)
    sizes = np.asarray([size for _, size, _ in BLOOM_MODELS], dtype=float)
    log_sizes = np.log10(sizes)
    point_rhos = np.asarray([corr(m[:, j], p) for j in range(m.shape[1])])
    point_delta = float(point_rhos[-1] - point_rhos[0])
    point_slope = float(np.polyfit(log_sizes, point_rhos, 1)[0])
    deltas = np.empty(BOOTSTRAPS)
    slopes = np.empty(BOOTSTRAPS)
    monotonic = np.empty(BOOTSTRAPS, dtype=bool)
    n = len(qids)
    for b in range(BOOTSTRAPS):
        idx = rng.integers(0, n, n)
        rhos = np.asarray([corr(m[idx, j], p[idx]) for j in range(m.shape[1])])
        deltas[b] = rhos[-1] - rhos[0]
        slopes[b] = np.polyfit(log_sizes, rhos, 1)[0]
        monotonic[b] = bool(np.all(np.diff(rhos) >= 0))
    return {
        "mode": mode,
        "n": n,
        "qids": qids,
        "model_labels": [label for _, _, label in BLOOM_MODELS],
        "params_b": sizes.tolist(),
        "point_rhos": point_rhos.tolist(),
        "endpoint_delta_176b_minus_560m": {
            "estimate": point_delta,
            "ci95": percentile_interval(deltas),
            "two_sided_bootstrap_p": two_sided_sign_p(deltas),
            "bootstrap_probability_positive": float(np.mean(deltas > 0)),
        },
        "log10_parameter_slope": {
            "estimate_rho_per_decade": point_slope,
            "ci95": percentile_interval(slopes),
            "two_sided_bootstrap_p": two_sided_sign_p(slopes),
            "bootstrap_probability_positive": float(np.mean(slopes > 0)),
        },
        "point_estimates_monotonic": bool(np.all(np.diff(point_rhos) >= 0)),
        "bootstrap_probability_all_six_monotonic": float(np.mean(monotonic)),
        "bootstrap_resamples": BOOTSTRAPS,
    }


def main() -> int:
    rng = np.random.default_rng(SEED)
    results = {mode: analyze_mode(mode, rng) for mode in ("en", "zh", "pool")}
    payload = {
        "method": (
            "Paired nonparametric bootstrap over questions. Each resample uses "
            "the same question indices for all six BLOOM checkpoints."
        ),
        "seed": SEED,
        "results": results,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    (OUT / "scaling_paired_bootstrap.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (TABLES / "table_scaling_significance.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        fields = [
            "mode", "n", "delta_rho", "delta_ci_low", "delta_ci_high",
            "delta_p", "slope_per_decade", "slope_ci_low", "slope_ci_high",
            "slope_p", "point_monotonic", "bootstrap_monotonic_probability",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for mode, result in results.items():
            delta = result["endpoint_delta_176b_minus_560m"]
            slope = result["log10_parameter_slope"]
            writer.writerow({
                "mode": mode,
                "n": result["n"],
                "delta_rho": delta["estimate"],
                "delta_ci_low": delta["ci95"][0],
                "delta_ci_high": delta["ci95"][1],
                "delta_p": delta["two_sided_bootstrap_p"],
                "slope_per_decade": slope["estimate_rho_per_decade"],
                "slope_ci_low": slope["ci95"][0],
                "slope_ci_high": slope["ci95"][1],
                "slope_p": slope["two_sided_bootstrap_p"],
                "point_monotonic": result["point_estimates_monotonic"],
                "bootstrap_monotonic_probability": (
                    result["bootstrap_probability_all_six_monotonic"]
                ),
            })
    print(json.dumps({
        mode: {
            "n": result["n"],
            "delta": result["endpoint_delta_176b_minus_560m"],
            "slope": result["log10_parameter_slope"],
            "point_monotonic": result["point_estimates_monotonic"],
        }
        for mode, result in results.items()
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
