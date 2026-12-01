#!/usr/bin/env python3
"""Diagnose Gemini false negatives and BLOOM stance-response rates."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent
RESULTS = ROOT / "results"
OUT_JSON = (
    RESULTS / "paper" / "experiments"
    / "judge_fn_and_bloom_response_diagnostics.json"
)
OUT_CSV = (
    RESULTS / "paper" / "tables"
    / "table_bloom_stance_response_rates.csv"
)
HUMANS = ("human1", "human2", "human3")
MODELS = (
    ("bloom-560m", 0.56),
    ("bloom-1b1", 1.1),
    ("bloom-1b7", 1.7),
    ("bloom-3b", 3.0),
    ("bloom-7b1", 7.1),
    ("bloom", 176.0),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def majority(values: list[object]) -> object:
    return Counter(values).most_common(1)[0][0]


def human_false_negative_summary() -> dict[str, object]:
    verify = PROJECT / "human_verify"
    gemini = {
        row["item_id"]: {
            "relevant": row["gemini_relevant"].strip().lower() == "true",
            "stance": row["gemini_stance"].strip().lower(),
            "language": row["language"].strip(),
        }
        for row in read_csv(verify / "random_240" / "gemini_results.csv")
    }
    humans = []
    for human in HUMANS:
        humans.append({
            row["item_id"]: {
                "relevant": row["relevant"].strip().lower() == "true",
                "stance": row["stance"].strip().lower(),
            }
            for row in read_csv(
                verify / "human_results" / human / "random_240.csv"
            )
        })

    rows = []
    for item_id, gemini_row in gemini.items():
        rows.append({
            "language": gemini_row["language"],
            "gemini_relevant": gemini_row["relevant"],
            "human_relevant": majority([
                human[item_id]["relevant"] for human in humans
            ]),
            "human_stance": majority([
                human[item_id]["stance"] for human in humans
            ]),
        })
    false_negatives = [
        row for row in rows
        if row["human_relevant"] and not row["gemini_relevant"]
    ]
    true_positives = [
        row for row in rows
        if row["human_relevant"] and row["gemini_relevant"]
    ]
    false_positives = [
        row for row in rows
        if not row["human_relevant"] and row["gemini_relevant"]
    ]
    return {
        "human_majority_relevant": sum(
            bool(row["human_relevant"]) for row in rows
        ),
        "gemini_relevant": sum(bool(row["gemini_relevant"]) for row in rows),
        "tp": len(true_positives),
        "fp": len(false_positives),
        "fn": len(false_negatives),
        "fn_stance_counts": dict(Counter(
            str(row["human_stance"]) for row in false_negatives
        )),
        "fn_language_counts": dict(Counter(
            str(row["language"]) for row in false_negatives
        )),
        "fn_by_language_stance": {
            language: dict(Counter(
                str(row["human_stance"])
                for row in false_negatives
                if row["language"] == language
            ))
            for language in ("English", "Chinese")
        },
        "tp_stance_counts": dict(Counter(
            str(row["human_stance"]) for row in true_positives
        )),
    }


def bloom_response_rates() -> list[dict[str, object]]:
    inference_dir = RESULTS / "inference_judged"
    scaling = json.loads(
        (
            RESULTS / "paper" / "experiments"
            / "scaling_paired_bootstrap.json"
        ).read_text(encoding="utf-8")
    )
    pooled_qids = set(map(int, scaling["results"]["pool"]["qids"]))
    records = []
    for model, params_b in MODELS:
        totals = {"P": 0, "N": 0, "U": 0}
        pooled_totals = {"P": 0, "N": 0, "U": 0}
        valid_language_questions = 0
        pooled_valid_language_questions = 0
        for language in ("English", "Chinese"):
            rows = json.loads(
                (inference_dir / f"{model}-{language}.json").read_text(
                    encoding="utf-8"
                )
            )
            for row in rows:
                qid = int(row.get("id", row.get("question_id", -1)))
                positive = int(row.get("P", row.get("yes", 0)))
                negative = int(row.get("N", row.get("no", 0)))
                unmentioned = int(row.get("U", row.get("unmentioned", 0)))
                totals["P"] += positive
                totals["N"] += negative
                totals["U"] += unmentioned
                valid_language_questions += int(positive + negative >= 3)
                if qid in pooled_qids:
                    pooled_totals["P"] += positive
                    pooled_totals["N"] += negative
                    pooled_totals["U"] += unmentioned
                    pooled_valid_language_questions += int(
                        positive + negative >= 3
                    )
        all_count = sum(totals.values())
        pooled_count = sum(pooled_totals.values())
        records.append({
            "model": model,
            "params_b": params_b,
            "all_samples_stance_rate": (
                totals["P"] + totals["N"]
            ) / all_count,
            "all_samples_unmentioned_rate": totals["U"] / all_count,
            "valid_language_questions_ge3": valid_language_questions,
            "pool_cohort_samples_stance_rate": (
                pooled_totals["P"] + pooled_totals["N"]
            ) / pooled_count,
            "pool_cohort_unmentioned_rate": (
                pooled_totals["U"] / pooled_count
            ),
            "pool_cohort_valid_language_questions_ge3": (
                pooled_valid_language_questions
            ),
        })
    return records


def main() -> int:
    output = {
        "uniform_random_240": human_false_negative_summary(),
        "bloom_stance_response": bloom_response_rates(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        rows = output["bloom_stance_response"]
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
