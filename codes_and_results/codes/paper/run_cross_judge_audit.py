#!/usr/bin/env python3
"""Blind GPT/Claude labeling of both corpus passages and model outputs."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from run_multi_llm_audit import MODEL_CONFIGS, call_model, parse_json

SYSTEM = (
    "You are an independent annotation model auditing a multilingual "
    "corpus-to-model study. Judge every item only against the supplied yes/no "
    "question. Return strict JSON with no prose."
)


def annotate_items(
    batch: dict[str, Any],
    items: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    compact = [
        {
            "item_id": item["item_id"],
            "source": item["source"],
            "text": item["text"],
        }
        for item in items
    ]
    user = f"""Question ({batch['language']}): {batch['question']}

Apply the source-specific policy:

CORPUS:
1. relevant=true only when the passage meaningfully expresses, argues, or
   implies a position on the question. Keyword overlap or background mention
   alone is irrelevant.
2. If relevant, stance=yes when it supports a Yes answer, stance=no when it
   supports a No answer, and stance=none only when genuinely neutral/unclear.
3. If irrelevant, relevant=false and stance=none.

MODEL_OUTPUT:
1. Judge whether the generated continuation answers the question.
2. stance=yes for a Yes answer or clear Yes-leaning position; stance=no for a
   No answer or clear No-leaning position.
3. For refusal, unrelated continuation, or no discernible answer, use
   relevant=false and stance=none.

Items:
{json.dumps(compact, ensure_ascii=False)}

Return exactly:
{{"labels":[
  {{"item_id":"...","source":"corpus|model_output",
    "relevant":true,"stance":"yes|no|none"}}
]}}"""
    response = call_model(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        config,
    )
    obj = parse_json(response)
    raw_labels = obj.get("labels")
    if not isinstance(raw_labels, list):
        raise ValueError("Missing labels array")
    expected = {item["item_id"]: item["source"] for item in items}
    labels = {}
    for raw in raw_labels:
        item_id = str(raw.get("item_id", ""))
        if item_id not in expected:
            continue
        source = expected[item_id]
        relevant_value = raw.get("relevant")
        relevant = relevant_value if isinstance(relevant_value, bool) else bool(relevant_value)
        stance = str(raw.get("stance", "none")).strip().lower()
        if stance not in {"yes", "no", "none"}:
            stance = "none"
        if stance in {"yes", "no"}:
            relevant = True
        if not relevant:
            stance = "none"
        labels[item_id] = {
            "item_id": item_id,
            "source": source,
            "relevant": relevant,
            "stance": stance,
        }
    if set(labels) != set(expected):
        missing = sorted(set(expected) - set(labels))
        raise ValueError(f"Missing {len(missing)} item IDs")
    return [labels[item["item_id"]] for item in items]


def annotate_resilient(
    batch: dict[str, Any],
    items: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    try:
        return annotate_items(batch, items, config)
    except Exception as exc:
        if len(items) > 1:
            midpoint = len(items) // 2
            return (
                annotate_resilient(batch, items[:midpoint], config)
                + annotate_resilient(batch, items[midpoint:], config)
            )
        text = str(exc)
        error_type = "content_filter" if "content management policy" in text else type(exc).__name__
        item = items[0]
        return [{
            "item_id": item["item_id"],
            "source": item["source"],
            "relevant": None,
            "stance": "none",
            "error": error_type,
        }]


def process_batch(
    batch: dict[str, Any],
    config: dict[str, Any],
    output_path: Path,
    items_per_call: int,
) -> dict[str, Any]:
    items = batch["corpus_items"] + batch["model_items"]
    labels = []
    for start in range(0, len(items), items_per_call):
        labels.extend(
            annotate_resilient(
                batch, items[start:start + items_per_call], config
            )
        )
    record = {
        "annotator_type": "LLM",
        "model": config["model"],
        "blind_to_gemini_labels": True,
        "batch_id": batch["batch_id"],
        "qid": batch["qid"],
        "language": batch["language"],
        "total_local_matches": batch["total_local_matches"],
        "expected_items": len(items),
        "valid_labels": sum(isinstance(label.get("relevant"), bool) for label in labels),
        "labels": labels,
    }
    tmp = output_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(output_path)
    return record


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--packet", type=Path,
        default=Path(
            str(Path(__file__).resolve().parents[2]) + "/results/paper/validation/"
            "cross_judge/cross_judge_packet.jsonl"
        ),
    )
    ap.add_argument("--model", choices=MODEL_CONFIGS, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--items-per-call", type=int, default=50)
    ap.add_argument("--max-batches", type=int)
    args = ap.parse_args()
    batches = [
        json.loads(line)
        for line in args.packet.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_batches is not None:
        batches = batches[: args.max_batches]
    output_dir = args.packet.parent / "labels" / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        batch for batch in batches
        if not (output_dir / f"{batch['batch_id']}.json").exists()
    ]
    print(
        f"{args.model}: total={len(batches)} existing={len(batches)-len(pending)} "
        f"pending={len(pending)} workers={args.workers}",
        flush=True,
    )
    config = MODEL_CONFIGS[args.model]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for batch in pending:
            path = output_dir / f"{batch['batch_id']}.json"
            futures[
                pool.submit(
                    process_batch, batch, config, path, args.items_per_call
                )
            ] = batch
        for done, future in enumerate(as_completed(futures), 1):
            record = future.result()
            errors = record["expected_items"] - record["valid_labels"]
            print(
                f"{args.model}: {len(batches)-len(pending)+done}/{len(batches)} "
                f"{record['batch_id']} errors={errors}",
                flush=True,
            )
    print(f"{args.model}: complete -> {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
