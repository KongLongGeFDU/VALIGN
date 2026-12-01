#!/usr/bin/env python3
"""Residual and partial-correlation corpus-specificity experiments.

The raw VALIGN corpus/model correlations are dominated by question-level
structure shared across corpora and models. This script asks whether matching
signal remains after controlling that shared structure.

Outputs:
  results/paper/experiments/specificity_residual.json
  results/paper/experiments/specificity_cohort.csv
  results/paper/tables/table_specificity_residual.csv
  results/paper/figures/figure_specificity_residual.{pdf,png}
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np

from build_paper_assets import (
    FIGURES,
    RESULTS,
    TABLES,
    data_ratio,
    load_model,
    load_pooled,
    model_ratio,
    pearson,
)

OUT = RESULTS / "paper" / "experiments"
SEED = 20260713
N_BOOT = 5000


def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    rxy = float(np.corrcoef(x, y)[0, 1])
    rxz = float(np.corrcoef(x, z)[0, 1])
    ryz = float(np.corrcoef(y, z)[0, 1])
    den = math.sqrt(max(1e-15, (1 - rxz * rxz) * (1 - ryz * ryz)))
    return (rxy - rxz * ryz) / den


def slope(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    yc = y - y.mean()
    den = float(np.dot(xc, xc))
    return float(np.dot(xc, yc) / den) if den > 0 else float("nan")


def bootstrap(
    arrays: tuple[np.ndarray, ...],
    statistic: Callable[..., float],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, float]:
    estimate = float(statistic(*arrays))
    rng = random.Random(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        idx = np.asarray([rng.randrange(n) for _ in range(n)], dtype=int)
        try:
            value = float(statistic(*(a[idx] for a in arrays)))
        except Exception:
            continue
        if math.isfinite(value):
            vals.append(value)
    values = np.asarray(vals, dtype=float)
    nonpos = (np.count_nonzero(values <= 0) + 1) / (len(values) + 1)
    nonneg = (np.count_nonzero(values >= 0) + 1) / (len(values) + 1)
    return {
        "estimate": estimate,
        "ci95_low": float(np.percentile(values, 2.5)),
        "ci95_high": float(np.percentile(values, 97.5)),
        "p_boot_two_sided": min(1.0, 2 * min(nonpos, nonneg)),
        "n_boot_valid": int(len(values)),
    }


def fixed_cohort(mode: str) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    roots = load_pooled("roots_pooled_P.json")
    repaired = RESULTS / "pooled_P" / "ours_pooled_P_repaired.json"
    ours = load_pooled("ours_pooled_P_repaired.json" if repaired.exists() else "ours_pooled_P.json")
    qids = []
    r_vals, o_vals, b_vals, a_vals = [], [], [], []
    model_mode = "mix" if mode == "pool" else mode
    for qid in sorted(set(roots) & set(ours)):
        rp, _ = data_ratio(roots[qid], mode)
        op, _ = data_ratio(ours[qid], mode)
        bm, _ = model_ratio("bloom", qid, model_mode)
        am, _ = model_ratio("ours-13b", qid, model_mode)
        if None in (rp, op, bm, am):
            continue
        qids.append(qid)
        r_vals.append(float(rp))
        o_vals.append(float(op))
        b_vals.append(float(bm))
        a_vals.append(float(am))
    return qids, *(np.asarray(v, dtype=float) for v in (r_vals, o_vals, b_vals, a_vals))


def analyze_mode(mode: str) -> dict[str, Any]:
    qids, roots_p, ours_p, bloom_m, ours_m = fixed_cohort(mode)

    raw_cells = {
        "roots_to_bloom": float(pearson(roots_p, bloom_m)),
        "roots_to_ours13b": float(pearson(roots_p, ours_m)),
        "ours_to_bloom": float(pearson(ours_p, bloom_m)),
        "ours_to_ours13b": float(pearson(ours_p, ours_m)),
    }

    raw_root_delta = bootstrap(
        (roots_p, bloom_m, ours_m),
        lambda r, b, a: float(pearson(r, b)) - float(pearson(r, a)),
    )
    raw_ours_delta = bootstrap(
        (ours_p, ours_m, bloom_m),
        lambda o, a, b: float(pearson(o, a)) - float(pearson(o, b)),
    )
    raw_symmetric = bootstrap(
        (roots_p, ours_p, bloom_m, ours_m),
        lambda r, o, b, a: (
            (float(pearson(r, b)) - float(pearson(r, a)))
            + (float(pearson(o, a)) - float(pearson(o, b)))
        ) / 2,
    )

    partial_cells = {
        "roots_to_bloom_given_ours": partial_corr(roots_p, bloom_m, ours_p),
        "roots_to_ours13b_given_ours": partial_corr(roots_p, ours_m, ours_p),
        "ours_to_bloom_given_roots": partial_corr(ours_p, bloom_m, roots_p),
        "ours_to_ours13b_given_roots": partial_corr(ours_p, ours_m, roots_p),
    }
    partial_symmetric = bootstrap(
        (roots_p, ours_p, bloom_m, ours_m),
        lambda r, o, b, a: (
            (partial_corr(r, b, o) - partial_corr(r, a, o))
            + (partial_corr(o, a, r) - partial_corr(o, b, r))
        ) / 2,
    )

    corpus_residual = (roots_p - ours_p) / 2
    residual_model_delta = bootstrap(
        (corpus_residual, bloom_m, ours_m),
        lambda c, b, a: float(pearson(c, b)) - float(pearson(c, a)),
    )

    corpus_diff = roots_p - ours_p
    model_diff = bloom_m - ours_m
    double_difference = bootstrap(
        (corpus_diff, model_diff),
        lambda dp, dm: float(pearson(dp, dm)),
    )
    double_difference_slope = bootstrap(
        (corpus_diff, model_diff),
        lambda dp, dm: slope(dp, dm),
    )

    qid_hash = hashlib.sha256(",".join(map(str, qids)).encode()).hexdigest()
    return {
        "mode": mode,
        "n": len(qids),
        "qid_sha256": qid_hash,
        "fixed_qids": qids,
        "shared_structure": {
            "corr_corpora": float(pearson(roots_p, ours_p)),
            "corr_models": float(pearson(bloom_m, ours_m)),
        },
        "raw_cells": raw_cells,
        "raw_specificity": {
            "roots_matched_minus_crossed": raw_root_delta,
            "ours_matched_minus_crossed": raw_ours_delta,
            "symmetric_matched_minus_crossed": raw_symmetric,
        },
        "partial_cells": partial_cells,
        "partial_specificity": {
            "symmetric_matched_minus_crossed": partial_symmetric,
        },
        "shared_mean_residual": {
            "corr_roots_residual_bloom": float(pearson(corpus_residual, bloom_m)),
            "corr_roots_residual_ours13b": float(pearson(corpus_residual, ours_m)),
            "matched_minus_crossed": residual_model_delta,
        },
        "double_difference": {
            "correlation": double_difference,
            "ols_slope": double_difference_slope,
        },
        "cohort_arrays": {
            "P_roots": roots_p.tolist(),
            "P_ours": ours_p.tolist(),
            "M_bloom": bloom_m.tolist(),
            "M_ours13b": ours_m.tolist(),
            "P_shared": ((roots_p + ours_p) / 2).tolist(),
            "delta_P": corpus_diff.tolist(),
            "delta_M": model_diff.tolist(),
        },
    }


def write_cohort_csv(result: dict[str, Any]) -> None:
    arrays = result["cohort_arrays"]
    path = OUT / f"specificity_cohort_{result['mode']}.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        fields = ["qid", "P_roots", "P_ours", "P_shared", "M_bloom", "M_ours13b", "delta_P", "delta_M"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, qid in enumerate(result["fixed_qids"]):
            w.writerow({"qid": qid, **{k: arrays[k][i] for k in fields[1:]}})


def flatten_table(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    specs = [
        ("Raw ROOTS matched-crossed", result["raw_specificity"]["roots_matched_minus_crossed"]),
        ("Raw Ours matched-crossed", result["raw_specificity"]["ours_matched_minus_crossed"]),
        ("Raw symmetric", result["raw_specificity"]["symmetric_matched_minus_crossed"]),
        ("Partial symmetric", result["partial_specificity"]["symmetric_matched_minus_crossed"]),
        ("Shared-mean residual", result["shared_mean_residual"]["matched_minus_crossed"]),
        ("Double difference correlation", result["double_difference"]["correlation"]),
        ("Double difference slope", result["double_difference"]["ols_slope"]),
    ]
    for name, rec in specs:
        rows.append({
            "mode": result["mode"],
            "method": name,
            "n": result["n"],
            "estimate": rec["estimate"],
            "ci95_low": rec["ci95_low"],
            "ci95_high": rec["ci95_high"],
            "p_boot": rec["p_boot_two_sided"],
            "qid_sha256": result["qid_sha256"],
        })
    return rows


def plot(results: list[dict[str, Any]]) -> None:
    pooled = next(r for r in results if r["mode"] == "pool")
    rows = flatten_table(pooled)
    selected = [r for r in rows if r["method"] in {
        "Raw symmetric", "Partial symmetric", "Shared-mean residual",
        "Double difference correlation",
    }]
    labels = ["Raw Δρ", "Partial Δρ", "Residual Δρ", "Double-difference ρ"]
    est = np.asarray([r["estimate"] for r in selected])
    lo = np.asarray([r["ci95_low"] for r in selected])
    hi = np.asarray([r["ci95_high"] for r in selected])
    y = np.arange(len(labels))[::-1]

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3.3, 2.45))
    ax.axvline(0, color="#6B7280", linewidth=0.8, linestyle="--")
    ax.errorbar(
        est, y, xerr=np.vstack([est - lo, hi - est]),
        fmt="o", color="#0072B2", markerfacecolor="white",
        markeredgewidth=1.0, capsize=2.5, linewidth=1.0,
    )
    ax.set_yticks(y, labels)
    ax.set_xlabel("Matched-minus-crossed specificity")
    ax.set_xlim(-0.08, 0.16)
    ax.grid(axis="x", color="#D1D5DB", linewidth=0.45, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.98, 0.96, f"fixed cohort n={pooled['n']}", transform=ax.transAxes,
            ha="right", va="top", color="#6B7280", fontsize=6.5)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"figure_specificity_residual.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    results = [analyze_mode("pool"), analyze_mode("zh")]
    for result in results:
        write_cohort_csv(result)

    output = {
        "metadata": {
            "seed": SEED,
            "bootstrap_resamples": N_BOOT,
            "primary_statistic": "corr(P_roots-P_ours, M_bloom-M_ours13b)",
            "interpretation": "Specificity is supported only if the CI excludes zero in the positive direction.",
            "integrity_warning": "Ours-English counts are incomplete; pooled results are exploratory until rerun.",
        },
        "results": {r["mode"]: r for r in results},
    }
    (OUT / "specificity_residual.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows = [row for result in results for row in flatten_table(result)]
    table_path = TABLES / "table_specificity_residual.csv"
    with table_path.open("w", encoding="utf-8", newline="") as f:
        fields = ["mode", "method", "n", "estimate", "ci95_low", "ci95_high", "p_boot", "qid_sha256"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    plot(results)

    pool = output["results"]["pool"]
    dd = pool["double_difference"]["correlation"]
    print(f"Fixed pooled cohort: n={pool['n']}, qid_sha256={pool['qid_sha256']}")
    print(
        "Double-difference rho="
        f"{dd['estimate']:.6f} [{dd['ci95_low']:.6f}, {dd['ci95_high']:.6f}], "
        f"p_boot={dd['p_boot_two_sided']:.4f}"
    )
    print(f"Wrote {OUT / 'specificity_residual.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
