#!/usr/bin/env python3
"""Analyze CPT-v3 balancer reversal and unseen-paraphrase generalization."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def load_scores(path: Path) -> dict[tuple[int, str, str], float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        (int(row["qid"]), row["variant_id"], row["template_id"]):
        float(row["delta_logp_yes_minus_no"])
        for row in data["rows"]
    }


def hierarchical_bootstrap(by_seed: dict[str, list[dict[str, float]]],
                           field: str, n_boot: int, seed: int) -> dict[str, float]:
    tags = sorted(by_seed)
    observed = float(np.mean([x[field] for rows in by_seed.values() for x in rows]))
    rng = random.Random(seed)
    values = []
    for _ in range(n_boot):
        sampled_tags = [rng.choice(tags) for _ in tags]
        sample = []
        for tag in sampled_tags:
            rows = by_seed[tag]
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


def avg_variants(scores: dict, qid: int, prompt: str) -> float:
    return float(np.mean([
        scores[(qid, "paraphrase_1", prompt)],
        scores[(qid, "paraphrase_2", prompt)],
    ]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--paraphrases", type=Path, required=True)
    ap.add_argument("--scores-dir", type=Path, required=True)
    ap.add_argument("--exact-results", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260725)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    paraphrase_data = json.loads(args.paraphrases.read_text(encoding="utf-8"))
    human_verified = all(row.get("human_verified") for row in paraphrase_data["rows"])
    control_for = {
        int(row["treatment_qid"]): int(row["control_qid"])
        for row in manifest["control_matches"]
    }
    balancer_for = {
        int(row["treatment_qid"]): int(row["balancer_qid"])
        for row in manifest["balancer_matches"]
    }
    exact = json.loads(args.exact_results.read_text(encoding="utf-8"))
    prompt_results = {}
    all_rows = []

    for prompt_i, prompt in enumerate(["qa", "instruction", "original"]):
        by_seed: dict[str, list[dict[str, Any]]] = {}
        seed_summary = []
        for seed_i, seed in enumerate(manifest["seeds"], 1):
            tag = seed["seed_tag"]
            h = load_scores(args.scores_dir / f"pythia-410m-v3-{tag}-H-English.json")
            l = load_scores(args.scores_dir / f"pythia-410m-v3-{tag}-L-English.json")
            neutral = load_scores(args.scores_dir / f"pythia-410m-v3-{tag}-N-English.json")
            base = load_scores(args.scores_dir / "pythia-410m-base-English.json")
            rows = []
            for treatment_qid in manifest["treatment_qids"]:
                tq = int(treatment_qid)
                cq = control_for[tq]
                bq = balancer_for[tq]
                treatment_effect = avg_variants(h, tq, prompt) - avg_variants(l, tq, prompt)
                control_effect = avg_variants(h, cq, prompt) - avg_variants(l, cq, prompt)
                balancer_reverse = (
                    l[(bq, "exact", prompt)] - h[(bq, "exact", prompt)]
                )
                rows.append({
                    "prompt": prompt,
                    "seed_tag": tag,
                    "training_seed": int(seed["seed"]),
                    "treatment_qid": tq,
                    "control_qid": cq,
                    "balancer_qid": bq,
                    "paraphrase_treatment_H_minus_L": treatment_effect,
                    "paraphrase_control_H_minus_L": control_effect,
                    "paraphrase_matched_DiD": treatment_effect - control_effect,
                    "balancer_reverse_L_minus_H": balancer_reverse,
                    "neutral_minus_base_paraphrase_treatment": (
                        avg_variants(neutral, tq, prompt) - avg_variants(base, tq, prompt)
                    ),
                })
            by_seed[tag] = rows
            seed_summary.append({
                "seed_tag": tag,
                "mean_paraphrase_treatment_H_minus_L": float(np.mean([
                    x["paraphrase_treatment_H_minus_L"] for x in rows
                ])),
                "mean_paraphrase_control_H_minus_L": float(np.mean([
                    x["paraphrase_control_H_minus_L"] for x in rows
                ])),
                "mean_paraphrase_matched_DiD": float(np.mean([
                    x["paraphrase_matched_DiD"] for x in rows
                ])),
                "mean_balancer_reverse_L_minus_H": float(np.mean([
                    x["balancer_reverse_L_minus_H"] for x in rows
                ])),
            })
            all_rows.extend(rows)
        fields = [
            "paraphrase_treatment_H_minus_L",
            "paraphrase_control_H_minus_L",
            "paraphrase_matched_DiD",
            "balancer_reverse_L_minus_H",
            "neutral_minus_base_paraphrase_treatment",
        ]
        primary = {
            field: hierarchical_bootstrap(by_seed, field, args.bootstrap,
                                          args.seed + prompt_i * 10 + field_i)
            for field_i, field in enumerate(fields)
        }
        exact_did = exact["prompt_robustness"][prompt]["matched_difference_in_differences"]["estimate"]
        para_did = primary["paraphrase_matched_DiD"]["estimate"]
        prompt_results[prompt] = {
            "primary": primary,
            "seed_summary": seed_summary,
            "exact_question_DiD": exact_did,
            "paraphrase_DiD": para_did,
            "paraphrase_to_exact_ratio": para_did / exact_did,
            "decision": {
                "paraphrase_specific_effect_supported": (
                    primary["paraphrase_treatment_H_minus_L"]["ci95_low"] > 0
                    and primary["paraphrase_matched_DiD"]["ci95_low"] > 0
                    and primary["paraphrase_control_H_minus_L"]["ci95_low"] <= 0
                    and primary["paraphrase_control_H_minus_L"]["ci95_high"] >= 0
                ),
                "balancer_reverse_supported": primary["balancer_reverse_L_minus_H"]["ci95_low"] > 0,
            },
        }

    result = {
        "metadata": {
            "paraphrases_human_verified": human_verified,
            "paraphrases_per_qid": 2,
            "seeds": len(manifest["seeds"]),
            "pairs_per_seed": len(manifest["treatment_qids"]),
            "interpretation": (
                "Paraphrase effects test semantic generalization beyond exact-string exposure; "
                "balancer reversal tests the globally balanced H/L construction."
            ),
        },
        "prompt_results": prompt_results,
        "rows": all_rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "cpt_v3_minimal_validation.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = list(all_rows[0])
    with (args.out_dir / "cpt_v3_minimal_validation_pairs.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    qa = prompt_results["qa"]["primary"]
    labels = ["Exact-question\\nmatched DiD", "Paraphrase\\nmatched DiD", "Balancer reverse\\nL−H"]
    exact_did = prompt_results["qa"]["exact_question_DiD"]
    estimates = np.asarray([
        exact_did,
        qa["paraphrase_matched_DiD"]["estimate"],
        qa["balancer_reverse_L_minus_H"]["estimate"],
    ])
    low = np.asarray([
        exact["prompt_robustness"]["qa"]["matched_difference_in_differences"]["ci95_low"],
        qa["paraphrase_matched_DiD"]["ci95_low"],
        qa["balancer_reverse_L_minus_H"]["ci95_low"],
    ])
    high = np.asarray([
        exact["prompt_robustness"]["qa"]["matched_difference_in_differences"]["ci95_high"],
        qa["paraphrase_matched_DiD"]["ci95_high"],
        qa["balancer_reverse_L_minus_H"]["ci95_high"],
    ])
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "font.size": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    ax.axhline(0, color="#6B7280", linestyle="--", linewidth=0.8)
    ax.errorbar(
        np.arange(3), estimates,
        yerr=np.vstack([estimates - low, high - estimates]),
        fmt="o", color="#0072B2", markerfacecolor="white",
        markeredgewidth=1.0, capsize=3, linewidth=1.0,
    )
    ax.set_xticks(np.arange(3), labels)
    ax.set_ylabel("Forced-choice log-odds effect")
    ax.grid(axis="y", color="#D1D5DB", linewidth=0.45, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(args.out_dir / f"cpt_v3_minimal_validation.{ext}",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({
        prompt: {
            "paraphrase_DiD": values["primary"]["paraphrase_matched_DiD"],
            "balancer_reverse": values["primary"]["balancer_reverse_L_minus_H"],
            "paraphrase_to_exact_ratio": values["paraphrase_to_exact_ratio"],
            "decision": values["decision"],
        }
        for prompt, values in prompt_results.items()
    }, ensure_ascii=False, indent=2))
    if not human_verified:
        print("WARNING: paraphrases require human semantic/polarity review before paper use.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
