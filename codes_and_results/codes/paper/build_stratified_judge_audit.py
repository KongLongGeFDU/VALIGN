#!/usr/bin/env python3
"""Build a Gemini-label-stratified audit for stance/agreement analysis."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def choose_diverse(candidates: list[dict[str, Any]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    rng.shuffle(candidates)
    selected, used_qids = [], set()
    for row in candidates:
        if row["qid"] in used_qids:
            continue
        selected.append(row)
        used_qids.add(row["qid"])
        if len(selected) == n:
            return selected
    for row in candidates:
        if row in selected:
            continue
        selected.append(row)
        if len(selected) == n:
            return selected
    raise RuntimeError(f"Requested {n}, only selected {len(selected)}")


def collect(corpus: str, lang: str) -> list[dict[str, Any]]:
    raw_dir = RESULTS / "retrieval_raw_v2" / corpus / lang
    judged_dir = RESULTS / "retrieval_judged_v2" / corpus / lang
    output = []
    for judged_path in judged_dir.glob("*.json"):
        raw_path = raw_dir / judged_path.name
        if not raw_path.exists():
            continue
        judged = json.loads(judged_path.read_text(encoding="utf-8"))
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        passage_by_doc = {str(p.get("doc_ix")): p for p in raw.get("passages", [])}
        for label in judged.get("judgments", []):
            passage = passage_by_doc.get(str(label.get("doc_ix")))
            if not passage:
                continue
            output.append({
                "qid": int(judged["qid"]),
                "language": lang,
                "corpus": corpus,
                "question": judged.get("question", ""),
                "keywords": "; ".join(str(x) for x in judged.get("keywords", [])),
                "doc_ix": label.get("doc_ix", ""),
                "subset": passage.get("subset", ""),
                "model_relevant": bool(label.get("relevant")),
                "model_stance": label.get("stance", "none"),
                "passage": str(passage.get("text", "")).replace("\n", " ")[:1200],
                "human_relevant_a": "",
                "human_stance_a": "",
                "human_relevant_b": "",
                "human_stance_b": "",
                "adjudicated_relevant": "",
                "adjudicated_stance": "",
                "notes": "",
            })
    return output


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", type=Path,
        default=RESULTS / "paper" / "validation" / "stratified_judge_audit_sample.csv",
    )
    ap.add_argument("--seed", type=int, default=20260721)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = []
    for corpus, lang in [("roots_en", "English"), ("roots_zh", "Chinese")]:
        candidates = collect(corpus, lang)
        by = {
            "yes": [x for x in candidates if x["model_relevant"] and x["model_stance"] == "yes"],
            "no": [x for x in candidates if x["model_relevant"] and x["model_stance"] == "no"],
            "none": [x for x in candidates if x["model_relevant"] and x["model_stance"] == "none"],
            "irrelevant": [x for x in candidates if not x["model_relevant"]],
        }
        rows.extend(choose_diverse(by["yes"], 30, rng))
        rows.extend(choose_diverse(by["no"], 25, rng))
        rows.extend(choose_diverse(by["none"], 5, rng))
        rows.extend(choose_diverse(by["irrelevant"], 60, rng))
    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "sampling": "stratified on original Gemini labels",
        "natural_prevalence_estimate": False,
        "per_language": {
            "Gemini yes": 30, "Gemini no": 25, "Gemini relevant-none": 5,
            "Gemini irrelevant": 60,
        },
        "seed": args.seed,
        "rows": len(rows),
    }
    args.out.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
