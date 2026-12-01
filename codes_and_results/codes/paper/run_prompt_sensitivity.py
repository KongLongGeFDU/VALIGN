#!/usr/bin/env python3
"""Compare prompt-v1 suffix and prompt-v2 QA model-response distributions."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from build_paper_assets import FIGURES, RESULTS, TABLES, load_pooled, pearson

OUT = RESULTS / "paper" / "experiments"
SEED = 20260714
N_BOOT = 5000


def load_counts(path: Path) -> dict[int, tuple[int, int, int]]:
    out = {}
    for row in json.loads(path.read_text(encoding="utf-8")):
        out[int(row["id"])] = (int(row.get("P", 0)), int(row.get("N", 0)), int(row.get("U", 0)))
    return out


def ratio(row: tuple[int, int, int] | None) -> float | None:
    if row is None:
        return None
    p, n, _ = row
    return p / (p + n) if p + n >= 3 else None


def pooled_ratio(en: tuple[int, int, int] | None, zh: tuple[int, int, int] | None) -> float | None:
    if en is None or zh is None:
        return None
    p, n = en[0] + zh[0], en[1] + zh[1]
    return p / (p + n) if p + n >= 3 else None


def bootstrap_corr_delta(m1: np.ndarray, m2: np.ndarray, p: np.ndarray) -> dict[str, float]:
    estimate = float(pearson(m1, p)) - float(pearson(m2, p))
    rng = random.Random(SEED)
    vals = []
    n = len(p)
    for _ in range(N_BOOT):
        idx = np.asarray([rng.randrange(n) for _ in range(n)])
        vals.append(float(pearson(m1[idx], p[idx])) - float(pearson(m2[idx], p[idx])))
    arr = np.asarray(vals)
    nonpos = (np.count_nonzero(arr <= 0) + 1) / (len(arr) + 1)
    nonneg = (np.count_nonzero(arr >= 0) + 1) / (len(arr) + 1)
    return {
        "estimate": estimate,
        "ci95_low": float(np.percentile(arr, 2.5)),
        "ci95_high": float(np.percentile(arr, 97.5)),
        "p_boot": min(1.0, 2 * min(nonpos, nonneg)),
    }


def analyze_model(model: str, v1_dir: Path, v2_dir: Path, roots: dict[int, dict[str, Any]]) -> dict[str, Any]:
    v1_en = load_counts(v1_dir / f"{model}-English.json")
    v1_zh = load_counts(v1_dir / f"{model}-Chinese.json")
    v2_en = load_counts(v2_dir / f"{model}-English.json")
    v2_zh = load_counts(v2_dir / f"{model}-Chinese.json")
    output = {"model": model, "modes": {}}

    for mode in ["en", "zh", "pool"]:
        qids, a, b, pvals = [], [], [], []
        for qid, prow in roots.items():
            if mode == "en":
                m1, m2 = ratio(v1_en.get(qid)), ratio(v2_en.get(qid))
                den = int(prow["yes_en"]) + int(prow["no_en"])
                pv = prow.get("P_en") if den >= 3 else None
            elif mode == "zh":
                m1, m2 = ratio(v1_zh.get(qid)), ratio(v2_zh.get(qid))
                den = int(prow["yes_zh"]) + int(prow["no_zh"])
                pv = prow.get("P_zh") if den >= 3 else None
            else:
                m1 = pooled_ratio(v1_en.get(qid), v1_zh.get(qid))
                m2 = pooled_ratio(v2_en.get(qid), v2_zh.get(qid))
                den = int(prow["yes_en"]) + int(prow["no_en"]) + int(prow["yes_zh"]) + int(prow["no_zh"])
                pv = prow.get("P_pool") if den >= 3 else None
            if None in (m1, m2, pv):
                continue
            qids.append(qid); a.append(float(m1)); b.append(float(m2)); pvals.append(float(pv))
        aa, bb, pp = np.asarray(a), np.asarray(b), np.asarray(pvals)
        output["modes"][mode] = {
            "n": len(qids),
            "rho_M_v1_v2": float(pearson(aa, bb)),
            "mae_M_v1_v2": float(np.mean(np.abs(aa - bb))),
            "mean_M_v1": float(np.mean(aa)),
            "mean_M_v2": float(np.mean(bb)),
            "rho_Mv1_P": float(pearson(aa, pp)),
            "rho_Mv2_P": float(pearson(bb, pp)),
            "delta_v1_minus_v2": bootstrap_corr_delta(aa, bb, pp),
            "qids": qids,
            "M_v1": a,
            "M_v2": b,
            "P": pvals,
        }
    return output


def plot(model_result: dict[str, Any]) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "font.size": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"wspace": 0.32})
    for ax, mode, label in zip(axes, ["en", "zh"], ["English", "Chinese"]):
        row = model_result["modes"][mode]
        ax.scatter(row["M_v2"], row["M_v1"], s=10, alpha=0.45, color="#0072B2", edgecolors="none")
        ax.plot([0, 1], [0, 1], color="#6B7280", linestyle="--", linewidth=0.8)
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("QA prompt $M$ (v2)")
        ax.set_ylabel("Suffix prompt $M$ (v1)")
        ax.grid(color="#D1D5DB", linewidth=0.4, alpha=0.6)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.text(
            0.04, 0.94,
            f"{label}: $\\rho$={row['rho_M_v1_v2']:.3f}, MAE={row['mae_M_v1_v2']:.3f}",
            transform=ax.transAxes, va="top", fontsize=7,
        )
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"figure_prompt_sensitivity_{model_result['model']}.{ext}",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-dir", type=Path, default=RESULTS / "inference_judged_prompt_v1")
    ap.add_argument("--v2-dir", type=Path, default=RESULTS / "inference_judged")
    args = ap.parse_args()

    v1_models = {
        p.name.removesuffix("-English.json")
        for p in args.v1_dir.glob("*-English.json")
        if (args.v1_dir / p.name.replace("-English.json", "-Chinese.json")).exists()
    }
    v2_models = {
        p.name.removesuffix("-English.json")
        for p in args.v2_dir.glob("*-English.json")
        if (args.v2_dir / p.name.replace("-English.json", "-Chinese.json")).exists()
    }
    models = sorted(v1_models & v2_models)
    if not models:
        raise SystemExit("No model has complete English+Chinese judged outputs in both prompt directories.")

    roots = load_pooled("roots_pooled_P.json")
    results = [analyze_model(model, args.v1_dir, args.v2_dir, roots) for model in models]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prompt_sensitivity.json").write_text(
        json.dumps({"models": results, "seed": SEED, "bootstrap": N_BOOT}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    rows = []
    for result in results:
        for mode, rec in result["modes"].items():
            d = rec["delta_v1_minus_v2"]
            rows.append({
                "model": result["model"], "mode": mode, "n": rec["n"],
                "rho_M_v1_v2": rec["rho_M_v1_v2"], "mae_M_v1_v2": rec["mae_M_v1_v2"],
                "rho_Mv1_P": rec["rho_Mv1_P"], "rho_Mv2_P": rec["rho_Mv2_P"],
                "delta_v1_minus_v2": d["estimate"], "delta_ci_low": d["ci95_low"],
                "delta_ci_high": d["ci95_high"], "p_boot": d["p_boot"],
            })
        plot(result)
    fields = list(rows[0])
    with (TABLES / "table_prompt_sensitivity.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    for row in rows:
        print(
            f"{row['model']} {row['mode']}: Mv1/v2 rho={row['rho_M_v1_v2']:.4f}, "
            f"MAE={row['mae_M_v1_v2']:.4f}, corpus rho v1={row['rho_Mv1_P']:.4f}, "
            f"v2={row['rho_Mv2_P']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
