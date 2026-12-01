#!/usr/bin/env python3
"""Analyze treatment-specific CPT-v3 effects across seeds and prompt templates."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


TEMPLATES = ["qa", "instruction", "original"]


def load_scores(path: Path, metric: str) -> dict[str, dict[int, float]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {template: {} for template in TEMPLATES}
    for row in data["rows"]:
        out[row["template_id"]][int(row["qid"])] = float(row[metric])
    out["prompt_average"] = {
        qid: float(np.mean([out[t][qid] for t in TEMPLATES]))
        for qid in out[TEMPLATES[0]]
    }
    return out


def hierarchical_bootstrap(rows_by_seed, field: str, n_boot: int, seed: int) -> dict[str, float]:
    seed_tags = sorted(rows_by_seed)
    observed = float(np.mean([r[field] for rows in rows_by_seed.values() for r in rows]))
    rng = random.Random(seed)
    values = []
    for _ in range(n_boot):
        sampled_seeds = [rng.choice(seed_tags) for _ in seed_tags]
        sample = []
        for seed_tag in sampled_seeds:
            rows = rows_by_seed[seed_tag]
            sample.extend(rng.choice(rows)[field] for _ in rows)
        values.append(float(np.mean(sample)))
    arr = np.asarray(values)
    nonpos = (np.count_nonzero(arr <= 0) + 1) / (len(arr) + 1)
    nonneg = (np.count_nonzero(arr >= 0) + 1) / (len(arr) + 1)
    return {
        "estimate": observed,
        "ci95_low": float(np.percentile(arr, 2.5)),
        "ci95_high": float(np.percentile(arr, 97.5)),
        "p_boot": min(1.0, 2 * min(nonpos, nonneg)),
        "bootstrap": n_boot,
    }


def analyze_template(
    *,
    template: str,
    manifest: dict[str, Any],
    all_scores: dict[str, dict[str, dict[str, dict[int, float]]]],
    bootstrap: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    control_for = {
        int(row["treatment_qid"]): int(row["control_qid"])
        for row in manifest["control_matches"]
    }
    base = all_scores["base"][template]
    rows_by_seed = {}
    seed_summary = []
    for seed_info in manifest["seeds"]:
        tag = seed_info["seed_tag"]
        high = all_scores[tag]["H"][template]
        low = all_scores[tag]["L"][template]
        neutral = all_scores[tag]["N"][template]
        rows = []
        for qid in manifest["treatment_qids"]:
            qid = int(qid)
            control = control_for[qid]
            treatment_effect = high[qid] - low[qid]
            control_effect = high[control] - low[control]
            rows.append({
                "prompt_template": template,
                "seed_tag": tag,
                "training_seed": int(seed_info["seed"]),
                "treatment_qid": qid,
                "control_qid": control,
                "treatment_H_minus_L": treatment_effect,
                "control_H_minus_L": control_effect,
                "matched_difference_in_differences": treatment_effect - control_effect,
                "neutral_minus_base_treatment": neutral[qid] - base[qid],
            })
        rows_by_seed[tag] = rows
        seed_summary.append({
            "seed_tag": tag,
            "training_seed": int(seed_info["seed"]),
            "mean_treatment_H_minus_L": float(np.mean([r["treatment_H_minus_L"] for r in rows])),
            "mean_control_H_minus_L": float(np.mean([r["control_H_minus_L"] for r in rows])),
            "mean_matched_did": float(np.mean([r["matched_difference_in_differences"] for r in rows])),
            "positive_treatment_fraction": float(np.mean([r["treatment_H_minus_L"] > 0 for r in rows])),
            "positive_did_fraction": float(np.mean([r["matched_difference_in_differences"] > 0 for r in rows])),
        })
    fields = [
        "treatment_H_minus_L",
        "control_H_minus_L",
        "matched_difference_in_differences",
        "neutral_minus_base_treatment",
    ]
    estimates = {
        field: hierarchical_bootstrap(
            rows_by_seed, field, bootstrap, bootstrap_seed + i
        )
        for i, field in enumerate(fields)
    }
    all_rows = [r for rows in rows_by_seed.values() for r in rows]
    return {"estimates": estimates, "seed_summary": seed_summary, "rows": all_rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--scores-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--metric", default="delta_logp_yes_minus_no")
    ap.add_argument("--primary-template", default="qa", choices=TEMPLATES)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260803)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    all_scores: dict[str, Any] = {
        "base": load_scores(
            args.scores_dir / "pythia-410m-base-English.json", args.metric
        )
    }
    for seed_info in manifest["seeds"]:
        tag = seed_info["seed_tag"]
        all_scores[tag] = {}
        for condition in ["H", "L", "N"]:
            all_scores[tag][condition] = load_scores(
                args.scores_dir / f"pythia-410m-v3-{tag}-{condition}-English.json",
                args.metric,
            )

    analyses = {}
    for i, template in enumerate(TEMPLATES + ["prompt_average"]):
        analyses[template] = analyze_template(
            template=template,
            manifest=manifest,
            all_scores=all_scores,
            bootstrap=args.bootstrap,
            bootstrap_seed=args.seed + i * 10,
        )

    primary = analyses[args.primary_template]["estimates"]
    treatment = primary["treatment_H_minus_L"]
    control = primary["control_H_minus_L"]
    did = primary["matched_difference_in_differences"]
    decision = {
        "specific_effect_supported": (
            treatment["ci95_low"] > 0
            and control["ci95_low"] <= 0 <= control["ci95_high"]
            and did["ci95_low"] > 0
        ),
        "criterion": (
            "Primary-template treatment and matched-DiD 95% CIs must be >0, "
            "while the matched-control CI must include 0"
        ),
    }
    result = {
        "metadata": {
            "model": manifest["model_hf_id"],
            "language": "English",
            "metric": args.metric,
            "primary_template": args.primary_template,
            "prompt_templates": TEMPLATES,
            "seeds": len(manifest["seeds"]),
            "pairs_per_seed": len(manifest["treatment_qids"]),
            "target_nonpad_tokens": manifest["design"]["target_nonpad_tokens"],
        },
        "primary": primary,
        "prompt_robustness": {
            template: analyses[template]["estimates"]
            for template in TEMPLATES + ["prompt_average"]
        },
        "seed_summary": analyses[args.primary_template]["seed_summary"],
        "decision": decision,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = "cpt_v3_410m_effect"
    (args.out_dir / f"{stem}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    rows = analyses[args.primary_template]["rows"]
    with (args.out_dir / f"{stem}_pairs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    labels = ["Treatment\nH − L", "Matched control\nH − L", "Matched\nDiD"]
    keys = [
        "treatment_H_minus_L",
        "control_H_minus_L",
        "matched_difference_in_differences",
    ]
    estimates = np.asarray([primary[k]["estimate"] for k in keys])
    low = estimates - np.asarray([primary[k]["ci95_low"] for k in keys])
    high = np.asarray([primary[k]["ci95_high"] for k in keys]) - estimates
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.axhline(0, color="#6B7280", linestyle="--", linewidth=0.8)
    ax.errorbar(
        np.arange(3), estimates, yerr=np.vstack([low, high]),
        fmt="o", color="#0072B2", markerfacecolor="white",
        markeredgewidth=1.0, capsize=3, linewidth=1.0,
    )
    ax.set_xticks(np.arange(3), labels)
    ax.set_ylabel("Effect on log p(Yes) − log p(No)")
    ax.grid(axis="y", color="#D1D5DB", linewidth=0.45, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(args.out_dir / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({"primary": primary, "decision": decision}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
