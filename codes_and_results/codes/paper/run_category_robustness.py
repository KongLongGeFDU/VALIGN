#!/usr/bin/env python3
"""Category heterogeneity and leave-one-category-out robustness."""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from build_paper_assets import FIGURES, RESULTS, ROOT, TABLES, fisher_ci, load_pooled, model_ratio, pearson

OUT = RESULTS / "paper" / "experiments"
SEED = 20260713
N_PERM = 5000
MIN_CATEGORY_N = 10


def load_rows() -> list[dict[str, Any]]:
    questions = json.loads((ROOT / "data" / "questions" / "wvs_questions.json").read_text(encoding="utf-8"))
    category = {
        int(q["id"]): str(q.get("English", {}).get("category") or "Unknown")
        for q in questions
    }
    roots = load_pooled("roots_pooled_P.json")
    rows = []
    for qid, row in roots.items():
        den = int(row.get("yes_en", 0)) + int(row.get("no_en", 0)) + int(row.get("yes_zh", 0)) + int(row.get("no_zh", 0))
        p = row.get("P_pool") if den >= 3 else None
        m, _ = model_ratio("bloom", qid, "mix")
        if p is None or m is None:
            continue
        rows.append({"qid": qid, "category": category.get(qid, "Unknown"), "M": float(m), "P": float(p)})
    return rows


def category_stats(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    output = []
    for category, group in groups.items():
        if len(group) < MIN_CATEGORY_N:
            continue
        rho = float(pearson([r["M"] for r in group], [r["P"] for r in group]))
        lo, hi = fisher_ci(rho, len(group))
        output.append({
            "category": category,
            "n": len(group),
            "rho": rho,
            "ci95_low": lo,
            "ci95_high": hi,
        })
    return sorted(output, key=lambda x: x["rho"])


def heterogeneity_stat(rows: list[dict[str, Any]]) -> float:
    stats = category_stats(rows)
    if len(stats) < 2:
        return float("nan")
    z = np.asarray([math.atanh(max(-0.999999, min(0.999999, r["rho"]))) for r in stats])
    w = np.asarray([r["n"] - 3 for r in stats], dtype=float)
    mean = float(np.sum(w * z) / np.sum(w))
    return float(np.sum(w * (z - mean) ** 2))


def permutation_test(rows: list[dict[str, Any]]) -> dict[str, float]:
    observed = heterogeneity_stat(rows)
    labels = [r["category"] for r in rows]
    rng = random.Random(SEED)
    vals = []
    for _ in range(N_PERM):
        shuffled = labels[:]
        rng.shuffle(shuffled)
        perm = [{**row, "category": label} for row, label in zip(rows, shuffled)]
        value = heterogeneity_stat(perm)
        if math.isfinite(value):
            vals.append(value)
    p = (sum(v >= observed for v in vals) + 1) / (len(vals) + 1)
    return {
        "statistic": observed,
        "p_permutation": p,
        "permutations": len(vals),
    }


def leave_one_out(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    categories = sorted(set(r["category"] for r in rows))
    base = float(pearson([r["M"] for r in rows], [r["P"] for r in rows]))
    output = []
    for category in categories:
        subset = [r for r in rows if r["category"] != category]
        rho = float(pearson([r["M"] for r in subset], [r["P"] for r in subset]))
        output.append({
            "removed_category": category,
            "n": len(subset),
            "rho": rho,
            "delta_from_full": rho - base,
        })
    return sorted(output, key=lambda x: x["delta_from_full"])


def plot(stats: list[dict[str, Any]]) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "font.size": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    y = np.arange(len(stats))
    rho = np.asarray([r["rho"] for r in stats])
    lo = rho - np.asarray([r["ci95_low"] for r in stats])
    hi = np.asarray([r["ci95_high"] for r in stats]) - rho
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    ax.errorbar(
        rho, y, xerr=np.vstack([lo, hi]), fmt="o", color="#0072B2",
        markerfacecolor="white", markeredgewidth=1, capsize=2, linewidth=1,
    )
    ax.set_yticks(y, [f"{r['category']} (n={r['n']})" for r in stats])
    ax.axvline(0.688, color="#6B7280", linestyle="--", linewidth=0.8)
    ax.set_xlim(0.15, 1.02)
    ax.set_xlabel(r"Pearson $\rho(M_{\mathrm{mix}},P_{\mathrm{pool}})$")
    ax.grid(axis="x", color="#D1D5DB", linewidth=0.45, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.98, 0.97, r"all questions: $\rho=0.688$", transform=ax.transAxes,
            ha="right", va="top", color="#6B7280", fontsize=6.5)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"figure_category_robustness.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    stats = category_stats(rows)
    heterogeneity = permutation_test(rows)
    loo = leave_one_out(rows)
    output = {
        "metadata": {
            "n_questions": len(rows),
            "min_category_n": MIN_CATEGORY_N,
            "seed": SEED,
        },
        "category_stats": stats,
        "heterogeneity": heterogeneity,
        "leave_one_category_out": loo,
    }
    (OUT / "category_robustness.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(
        TABLES / "table_category_robustness.csv",
        stats,
        ["category", "n", "rho", "ci95_low", "ci95_high"],
    )
    write_csv(
        TABLES / "table_category_leave_one_out.csv",
        loo,
        ["removed_category", "n", "rho", "delta_from_full"],
    )
    plot(stats)
    print(
        f"Category heterogeneity Q={heterogeneity['statistic']:.4f}, "
        f"p_perm={heterogeneity['p_permutation']:.4f}, n={len(rows)}"
    )
    print(
        "Leave-one-out rho range: "
        f"{min(r['rho'] for r in loo):.4f}–{max(r['rho'] for r in loo):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
