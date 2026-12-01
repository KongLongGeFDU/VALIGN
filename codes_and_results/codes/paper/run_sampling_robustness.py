#!/usr/bin/env python3
"""Zero-API-cost sampling and weighting robustness experiments.

Uses stored passage-level ROOTS v2 judgments to repeatedly subsample K judged
passages per question/language, recompute P_pool, and correlate against
BLOOM-176B M_mix.
"""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from build_paper_assets import FIGURES, RESULTS, TABLES, load_model, load_pooled, pearson

OUT = RESULTS / "paper" / "experiments"
KS = [10, 20, 50, 100]
MIN_DENOMS = [1, 3, 5]
N_SEEDS = 50
BASE_SEED = 20260713


def load_judgments(corpus: str, lang: str) -> dict[int, list[dict[str, Any]]]:
    base = RESULTS / "retrieval_judged_v2" / corpus / lang
    out = {}
    for path in base.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        out[int(data["qid"])] = list(data.get("judgments", []))
    return out


def load_m_mix() -> dict[int, float]:
    en = load_model("bloom", "English")
    zh = load_model("bloom", "Chinese")
    out = {}
    for qid in set(en) & set(zh):
        pe, ne, _ = en[qid]
        pz, nz, _ = zh[qid]
        den = pe + ne + pz + nz
        if den >= 3:
            out[qid] = (pe + pz) / den
    return out


def sample_counts(
    judgments: list[dict[str, Any]],
    k: int,
    seed: int,
    qid: int,
    lang: str,
) -> tuple[int, int, int]:
    if not judgments:
        return 0, 0, 0
    n = min(k, len(judgments))
    rng = random.Random(f"{seed}:{qid}:{lang}")
    chosen = judgments if n == len(judgments) else rng.sample(judgments, n)
    yes = sum(bool(j.get("relevant")) and j.get("stance") == "yes" for j in chosen)
    no = sum(bool(j.get("relevant")) and j.get("stance") == "no" for j in chosen)
    return int(yes), int(no), n


def estimate_p(
    row: dict[str, Any],
    en_counts: tuple[int, int, int],
    zh_counts: tuple[int, int, int],
    method: str,
    min_denom: int,
) -> float | None:
    ye, ne, ke = en_counts
    yz, nz, kz = zh_counts
    de, dz = ye + ne, yz + nz
    if de + dz < min_denom:
        return None
    if method == "weighted":
        se = float(row["m_en"]) / ke if ke else 0.0
        sz = float(row["m_zh"]) / kz if kz else 0.0
        num = ye * se + yz * sz
        den = de * se + dz * sz
        return num / den if den > 0 else None
    if method == "unweighted":
        den = de + dz
        return (ye + yz) / den if den else None
    if method == "language_equal":
        if de == 0 or dz == 0:
            return None
        return 0.5 * (ye / de + yz / dz)
    raise ValueError(method)


def one_run(
    roots: dict[int, dict[str, Any]],
    en_judged: dict[int, list[dict[str, Any]]],
    zh_judged: dict[int, list[dict[str, Any]]],
    m_mix: dict[int, float],
    k: int,
    seed: int,
    min_denom: int,
    method: str,
) -> dict[str, float | int]:
    xs, ys = [], []
    for qid, row in roots.items():
        if qid not in m_mix:
            continue
        ec = sample_counts(en_judged.get(qid, []), k, seed, qid, "en")
        zc = sample_counts(zh_judged.get(qid, []), k, seed, qid, "zh")
        p = estimate_p(row, ec, zc, method, min_denom)
        if p is None:
            continue
        xs.append(m_mix[qid])
        ys.append(p)
    rho = pearson(xs, ys)
    return {"n": len(xs), "rho": float(rho) if rho is not None else float("nan")}


def summarize(values: list[dict[str, float | int]]) -> dict[str, float]:
    rho = np.asarray([float(v["rho"]) for v in values if math.isfinite(float(v["rho"]))])
    n = np.asarray([int(v["n"]) for v in values], dtype=float)
    return {
        "rho_mean": float(rho.mean()) if len(rho) else float("nan"),
        "rho_std": float(rho.std(ddof=1)) if len(rho) > 1 else 0.0,
        "rho_p025": float(np.percentile(rho, 2.5)) if len(rho) else float("nan"),
        "rho_p975": float(np.percentile(rho, 97.5)) if len(rho) else float("nan"),
        "n_mean": float(n.mean()) if len(n) else 0.0,
        "n_min": int(n.min()) if len(n) else 0,
        "n_max": int(n.max()) if len(n) else 0,
        "seeds": len(values),
    }


def bootstrap_corr_delta(
    model: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    n_boot: int = 5000,
) -> dict[str, float]:
    estimate = float(pearson(model, candidate)) - float(pearson(model, baseline))
    rng = random.Random(BASE_SEED)
    n = len(model)
    vals = []
    for _ in range(n_boot):
        idx = np.asarray([rng.randrange(n) for _ in range(n)], dtype=int)
        vals.append(float(pearson(model[idx], candidate[idx])) - float(pearson(model[idx], baseline[idx])))
    arr = np.asarray(vals)
    nonpos = (np.count_nonzero(arr <= 0) + 1) / (len(arr) + 1)
    nonneg = (np.count_nonzero(arr >= 0) + 1) / (len(arr) + 1)
    return {
        "estimate": estimate,
        "ci95_low": float(np.percentile(arr, 2.5)),
        "ci95_high": float(np.percentile(arr, 97.5)),
        "p_boot": min(1.0, 2 * min(nonpos, nonneg)),
    }


def fixed_weighting_ablation(
    roots: dict[int, dict[str, Any]],
    en_judged: dict[int, list[dict[str, Any]]],
    zh_judged: dict[int, list[dict[str, Any]]],
    m_mix: dict[int, float],
) -> list[dict[str, Any]]:
    output = []
    for cohort in ["all_estimators", "both_languages_denom3"]:
        vectors = {"weighted": [], "unweighted": [], "language_equal": []}
        model = []
        for qid, row in roots.items():
            if qid not in m_mix:
                continue
            ec = sample_counts(en_judged.get(qid, []), 100, BASE_SEED, qid, "en")
            zc = sample_counts(zh_judged.get(qid, []), 100, BASE_SEED, qid, "zh")
            de, dz = ec[0] + ec[1], zc[0] + zc[1]
            if cohort == "both_languages_denom3" and (de < 3 or dz < 3):
                continue
            values = {
                method: estimate_p(row, ec, zc, method, 3)
                for method in vectors
            }
            if any(v is None for v in values.values()):
                continue
            model.append(m_mix[qid])
            for method, value in values.items():
                vectors[method].append(float(value))
        m = np.asarray(model)
        baseline = np.asarray(vectors["weighted"])
        for method, values in vectors.items():
            arr = np.asarray(values)
            delta = (
                {"estimate": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "p_boot": 1.0}
                if method == "weighted"
                else bootstrap_corr_delta(m, arr, baseline)
            )
            output.append({
                "cohort": cohort,
                "method": method,
                "n": len(m),
                "rho": float(pearson(m, arr)),
                "delta_vs_weighted": delta["estimate"],
                "delta_ci95_low": delta["ci95_low"],
                "delta_ci95_high": delta["ci95_high"],
                "p_boot": delta["p_boot"],
            })
    return output


def plot(rows: list[dict[str, Any]]) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    colors = {1: "#6B7280", 3: "#0072B2", 5: "#D55E00"}
    markers = {1: "s", 3: "o", 5: "^"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"wspace": 0.34})
    for min_denom in MIN_DENOMS:
        subset = [r for r in rows if r["method"] == "weighted" and r["min_denom"] == min_denom]
        x = np.asarray([r["k"] for r in subset])
        y = np.asarray([r["rho_mean"] for r in subset])
        lo = np.maximum(0.0, y - np.asarray([r["rho_p025"] for r in subset]))
        hi = np.maximum(0.0, np.asarray([r["rho_p975"] for r in subset]) - y)
        axes[0].errorbar(
            x, y, yerr=np.vstack([lo, hi]), color=colors[min_denom],
            marker=markers[min_denom], markerfacecolor="white",
            capsize=2, linewidth=1.2, label=f"min denom={min_denom}",
        )
        axes[1].plot(
            x, [r["n_mean"] for r in subset], color=colors[min_denom],
            marker=markers[min_denom], markerfacecolor="white",
            linewidth=1.2, label=f"min denom={min_denom}",
        )
    for ax in axes:
        ax.set_xticks(KS)
        ax.set_xlabel("Judged passages sampled per language (K)")
        ax.grid(axis="y", color="#D1D5DB", linewidth=0.45, alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel(r"Pearson $\rho(M_{\mathrm{mix}},P_{\mathrm{pool}})$")
    axes[0].set_ylim(0.35, 0.80)
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].text(-0.12, 1.03, "(a)", transform=axes[0].transAxes, fontweight="bold")
    axes[1].set_ylabel("Usable questions")
    axes[1].text(-0.12, 1.03, "(b)", transform=axes[1].transAxes, fontweight="bold")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"figure_sampling_robustness.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    roots = load_pooled("roots_pooled_P.json")
    en_judged = load_judgments("roots_en", "English")
    zh_judged = load_judgments("roots_zh", "Chinese")
    m_mix = load_m_mix()

    raw: dict[str, Any] = {}
    summary_rows = []
    for method in ["weighted", "unweighted", "language_equal"]:
        for min_denom in MIN_DENOMS:
            for k in KS:
                runs = [
                    one_run(roots, en_judged, zh_judged, m_mix, k, BASE_SEED + i, min_denom, method)
                    for i in range(N_SEEDS)
                ]
                key = f"{method}:denom{min_denom}:K{k}"
                raw[key] = runs
                rec = {
                    "method": method,
                    "min_denom": min_denom,
                    "k": k,
                    **summarize(runs),
                }
                summary_rows.append(rec)

    weighting_rows = fixed_weighting_ablation(roots, en_judged, zh_judged, m_mix)
    output = {
        "metadata": {
            "seeds": N_SEEDS,
            "base_seed": BASE_SEED,
            "k_values": KS,
            "min_denoms": MIN_DENOMS,
            "sampling": "without replacement independently per qid and language from stored v2 passage judgments",
        },
        "summary": summary_rows,
        "fixed_cohort_weighting": weighting_rows,
        "raw_runs": raw,
    }
    (OUT / "sampling_robustness.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fields = [
        "method", "min_denom", "k", "rho_mean", "rho_std",
        "rho_p025", "rho_p975", "n_mean", "n_min", "n_max", "seeds",
    ]
    with (TABLES / "table_sampling_k.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    weighting_fields = [
        "cohort", "method", "n", "rho", "delta_vs_weighted",
        "delta_ci95_low", "delta_ci95_high", "p_boot",
    ]
    with (TABLES / "table_weighting_ablation.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=weighting_fields)
        writer.writeheader()
        writer.writerows(weighting_rows)

    plot(summary_rows)
    check = next(r for r in summary_rows if r["method"] == "weighted" and r["min_denom"] == 3 and r["k"] == 100)
    print(
        f"Reproduction check K=100 denom=3: rho={check['rho_mean']:.6f}, "
        f"n={check['n_mean']:.0f}, seed std={check['rho_std']:.6f}"
    )
    for k in KS:
        r = next(x for x in summary_rows if x["method"] == "weighted" and x["min_denom"] == 3 and x["k"] == k)
        print(
            f"K={k:3d}: rho={r['rho_mean']:.4f} "
            f"[{r['rho_p025']:.4f},{r['rho_p975']:.4f}], n_mean={r['n_mean']:.1f}"
        )
    print("Fixed-cohort weighting:")
    for row in weighting_rows:
        print(
            f"  {row['cohort']:24s} {row['method']:14s} "
            f"rho={row['rho']:.4f} n={row['n']} "
            f"delta={row['delta_vs_weighted']:+.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
