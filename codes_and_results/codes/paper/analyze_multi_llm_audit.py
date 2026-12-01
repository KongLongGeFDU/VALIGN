#!/usr/bin/env python3
"""Agreement analysis for transparent multi-LLM annotation audit."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


def parse_bool(value: Any) -> bool | None:
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def combined(relevant: bool | None, stance: str) -> str:
    if relevant is None:
        return "missing"
    if not relevant:
        return "irrelevant"
    return stance if stance in {"yes", "no", "none"} else "none"


def kappa(a: list[str], b: list[str]) -> float | None:
    pairs = [(x, y) for x, y in zip(a, b) if x != "missing" and y != "missing"]
    if not pairs:
        return None
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    labels = set(ca) | set(cb)
    pe = sum((ca[label] / n) * (cb[label] / n) for label in labels)
    if pe >= 1:
        return 1.0 if po >= 1 else None
    return (po - pe) / (1 - pe)


def pair_metrics(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    rel_a = [row[f"{a}_relevant"] for row in rows]
    rel_b = [row[f"{b}_relevant"] for row in rows]
    valid_rel = [(x, y) for x, y in zip(rel_a, rel_b) if x is not None and y is not None]
    labels_a = [row[f"{a}_combined"] for row in rows]
    labels_b = [row[f"{b}_combined"] for row in rows]
    valid_combined = [
        (x, y) for x, y in zip(labels_a, labels_b)
        if x != "missing" and y != "missing"
    ]
    jointly_relevant = [
        row for row in rows
        if row[f"{a}_relevant"] is True and row[f"{b}_relevant"] is True
    ]
    stance_agreement = (
        sum(row[f"{a}_stance"] == row[f"{b}_stance"] for row in jointly_relevant)
        / len(jointly_relevant)
        if jointly_relevant else None
    )
    confusion: dict[str, dict[str, int]] = {}
    for x, y in zip(labels_a, labels_b):
        confusion.setdefault(x, {})
        confusion[x][y] = confusion[x].get(y, 0) + 1
    return {
        "annotators": [a, b],
        "n": len(rows),
        "relevance_agreement": (
            sum(x == y for x, y in valid_rel) / len(valid_rel) if valid_rel else None
        ),
        "relevance_kappa": kappa(
            ["relevant" if x else "irrelevant" for x, _ in valid_rel],
            ["relevant" if y else "irrelevant" for _, y in valid_rel],
        ),
        "combined_label_agreement": (
            sum(x == y for x, y in valid_combined) / len(valid_combined)
            if valid_combined else None
        ),
        "combined_label_kappa": kappa(labels_a, labels_b),
        "jointly_relevant_n": len(jointly_relevant),
        "stance_agreement_when_both_relevant": stance_agreement,
        "confusion_a_rows_b_columns": confusion,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input", type=Path,
        default=Path(
            str(Path(__file__).resolve().parents[2]) + "/results/paper/validation/"
            "manual_judge_retrieval_audit_sample.csv"
        ),
    )
    ap.add_argument(
        "--labels-dir", type=Path,
        default=Path(str(Path(__file__).resolve().parents[2]) + "/results/paper/validation/multi_llm"),
    )
    args = ap.parse_args()

    with args.input.open(encoding="utf-8", newline="") as f:
        source = list(csv.DictReader(f))
    labels = {}
    for key in ["gpt54", "claude46"]:
        data = json.loads((args.labels_dir / f"{key}_labels.json").read_text(encoding="utf-8"))
        labels[key] = {int(x["row_id"]): x for x in data["labels"]}
    if any(len(x) != len(source) for x in labels.values()):
        raise SystemExit("Annotation files are incomplete.")

    rows = []
    for i, source_row in enumerate(source):
        gemini_rel = parse_bool(source_row.get("model_relevant"))
        gemini_stance = str(source_row.get("model_stance", "none")).strip().lower()
        row: dict[str, Any] = {
            "row_id": i,
            "qid": int(source_row["qid"]),
            "language": source_row["language"],
            "corpus": source_row["corpus"],
            "doc_ix": source_row["doc_ix"],
            "question": source_row["question"],
            "passage": source_row["passage"],
            "gemini_relevant": gemini_rel,
            "gemini_stance": gemini_stance,
            "gemini_combined": combined(gemini_rel, gemini_stance),
        }
        for key in ["gpt54", "claude46"]:
            label = labels[key][i]
            rel_value = label.get("relevant")
            rel = rel_value if isinstance(rel_value, bool) else None
            stance = str(label["stance"])
            row[f"{key}_relevant"] = rel
            row[f"{key}_stance"] = stance
            row[f"{key}_combined"] = combined(rel, stance)
        rows.append(row)

    annotators = ["gemini", "gpt54", "claude46"]
    pairwise = {}
    for i, a in enumerate(annotators):
        for b in annotators[i + 1:]:
            pairwise[f"{a}_vs_{b}"] = {
                "overall": pair_metrics(rows, a, b),
                "English": pair_metrics([r for r in rows if r["language"] == "English"], a, b),
                "Chinese": pair_metrics([r for r in rows if r["language"] == "Chinese"], a, b),
            }
    rates = {}
    for a in annotators:
        valid = [r for r in rows if r[f"{a}_relevant"] is not None]
        rates[a] = {
            "relevant_rate": sum(r[f"{a}_relevant"] is True for r in valid) / len(valid),
            "combined_counts": dict(Counter(r[f"{a}_combined"] for r in valid)),
            "valid_n": len(valid),
        }
    complete_rows = [
        row for row in rows
        if all(row[f"{a}_combined"] != "missing" for a in annotators)
    ]
    unanimity = sum(
        len({row[f"{a}_combined"] for a in annotators}) == 1 for row in complete_rows
    ) / len(complete_rows)
    majority = []
    for row in rows:
        counts = Counter(row[f"{a}_combined"] for a in annotators)
        label, votes = counts.most_common(1)[0]
        majority.append({"row_id": row["row_id"], "label": label, "votes": votes})
    result = {
        "framing": (
            "Independent multi-LLM robustness audit. These annotations are not "
            "human labels and must not be reported as human validation."
        ),
        "n": len(rows),
        "three_way_complete_n": len(complete_rows),
        "pairwise": pairwise,
        "annotator_rates": rates,
        "three_way_unanimous_combined_rate": unanimity,
        "majority_labels": majority,
    }
    args.labels_dir.mkdir(parents=True, exist_ok=True)
    (args.labels_dir / "multi_llm_agreement.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fields = [
        "row_id", "qid", "language", "corpus", "doc_ix", "question", "passage",
        "gemini_relevant", "gemini_stance", "gemini_combined",
        "gpt54_relevant", "gpt54_stance", "gpt54_combined",
        "claude46_relevant", "claude46_stance", "claude46_combined",
    ]
    with (args.labels_dir / "multi_llm_labels.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "n": len(rows),
        "three_way_unanimous_combined_rate": unanimity,
        "pairwise_summary": {
            key: {
                split: {
                    "relevance_agreement": metrics["relevance_agreement"],
                    "relevance_kappa": metrics["relevance_kappa"],
                    "combined_label_agreement": metrics["combined_label_agreement"],
                    "combined_label_kappa": metrics["combined_label_kappa"],
                }
                for split, metrics in value.items()
            }
            for key, value in pairwise.items()
        },
        "annotator_rates": rates,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
