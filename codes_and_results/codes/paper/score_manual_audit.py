#!/usr/bin/env python3
"""Score the VALIGN manual retrieval/judge audit CSV.

The script requires two annotator columns. It reports inter-annotator Cohen's
kappa, retrieval precision, and Gemini relevance/stance metrics. Adjudicated
labels are used when present; otherwise an agreed A/B label is used.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


def norm_bool(value: Any) -> str:
    v = str(value).strip().lower()
    if v in {"true", "1", "yes", "y", "relevant"}:
        return "true"
    if v in {"false", "0", "no", "n", "irrelevant"}:
        return "false"
    return ""


def norm_stance(value: Any) -> str:
    v = str(value).strip().lower()
    return v if v in {"yes", "no", "none"} else ""


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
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


def binary_metrics(y_true: list[str], y_pred: list[str], positive: str = "true") -> dict[str, float | int | None]:
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t and p]
    tp = sum(t == positive and p == positive for t, p in pairs)
    fp = sum(t != positive and p == positive for t, p in pairs)
    fn = sum(t == positive and p != positive for t, p in pairs)
    tn = sum(t != positive and p != positive for t, p in pairs)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    accuracy = (tp + tn) / len(pairs) if pairs else None
    return {
        "n": len(pairs), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy,
    }


def multiclass_accuracy(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t and p]
    labels = ["yes", "no", "none"]
    confusion = {t: {p: 0 for p in labels} for t in labels}
    for t, p in pairs:
        if t in confusion and p in confusion[t]:
            confusion[t][p] += 1
    accuracy = sum(t == p for t, p in pairs) / len(pairs) if pairs else None
    per_class = {}
    for label in labels:
        truth = ["true" if t == label else "false" for t, _ in pairs]
        pred = ["true" if p == label else "false" for _, p in pairs]
        per_class[label] = binary_metrics(truth, pred)
    f1s = [v["f1"] for v in per_class.values() if v["f1"] is not None]
    return {
        "n": len(pairs),
        "accuracy": accuracy,
        "macro_f1": sum(f1s) / len(f1s) if f1s else None,
        "confusion": confusion,
        "per_class": per_class,
    }


def main() -> int:
    here = Path(__file__).resolve().parents[2]
    default_csv = here / "results" / "paper" / "validation" / "manual_judge_retrieval_audit_sample.csv"
    default_out = here / "results" / "paper" / "validation" / "manual_audit_metrics.json"
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=default_csv)
    ap.add_argument("--out", type=Path, default=default_out)
    args = ap.parse_args()

    with args.csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    rel_a = [norm_bool(r.get("human_relevant_a", "")) for r in rows]
    rel_b = [norm_bool(r.get("human_relevant_b", "")) for r in rows]
    stance_a = [norm_stance(r.get("human_stance_a", "")) for r in rows]
    stance_b = [norm_stance(r.get("human_stance_b", "")) for r in rows]

    final_rel, final_stance = [], []
    for r, ra, rb, sa, sb in zip(rows, rel_a, rel_b, stance_a, stance_b):
        adj_rel = norm_bool(r.get("adjudicated_relevant", ""))
        adj_stance = norm_stance(r.get("adjudicated_stance", ""))
        final_rel.append(adj_rel or (ra if ra and ra == rb else ""))
        final_stance.append(adj_stance or (sa if sa and sa == sb else ""))

    labeled = sum(bool(x) for x in final_rel)
    if labeled == 0:
        print("No agreed/adjudicated human labels found. Fill the audit CSV first.")
        return 2

    model_rel = [norm_bool(r.get("model_relevant", "")) for r in rows]
    model_stance = [norm_stance(r.get("model_stance", "")) for r in rows]

    by_language = {}
    for lang in sorted(set(r.get("language", "") for r in rows)):
        idx = [i for i, r in enumerate(rows) if r.get("language", "") == lang and final_rel[i]]
        by_language[lang] = {
            "n": len(idx),
            "retrieval_precision": sum(final_rel[i] == "true" for i in idx) / len(idx) if idx else None,
        }

    relevant_idx = [i for i, x in enumerate(final_rel) if x == "true" and final_stance[i]]
    metrics = {
        "n_rows": len(rows),
        "n_final_relevance_labels": labeled,
        "inter_annotator": {
            "relevance_kappa": cohen_kappa(rel_a, rel_b),
            "stance_kappa": cohen_kappa(stance_a, stance_b),
        },
        "retrieval": {
            "precision": sum(x == "true" for x in final_rel if x) / labeled,
            "by_language": by_language,
        },
        "gemini_relevance": binary_metrics(final_rel, model_rel),
        "gemini_stance_on_human_relevant": multiclass_accuracy(
            [final_stance[i] for i in relevant_idx],
            [model_stance[i] for i in relevant_idx],
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
