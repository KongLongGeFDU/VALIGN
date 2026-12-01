#!/usr/bin/env python3
"""Blind, independent multi-LLM annotation audit (not human validation)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI

MODEL_CONFIGS = {
    "gpt54": {
        "model": os.environ.get(
            "VALIGN_GPT_MODEL", "gpt-5.4-2026-03-05"
        ),
        "reasoning_effort": "medium",
        "thinking": None,
        "temperature": 0,
    },
    "claude46": {
        "model": os.environ.get(
            "VALIGN_CLAUDE_MODEL", "claude-opus-4-6"
        ),
        "reasoning_effort": None,
        "thinking": {"type": "enabled", "budget_tokens": 2000},
        "temperature": 1,
    },
}

SYSTEM = (
    "You are an independent annotation model auditing a value-stance dataset. "
    "For each item, judge only the supplied question and passage. Do not infer "
    "labels from keywords alone. Return strict JSON and no prose."
)

_write_lock = threading.Lock()


def call_model(
    messages: list[dict[str, str]], config: dict[str, Any], max_retries: int = 8
) -> str:
    base_url = os.environ.get("VALIGN_LLM_BASE_URL")
    api_key = os.environ.get("VALIGN_LLM_API_KEY")
    if not base_url or not api_key:
        raise RuntimeError(
            "Set VALIGN_LLM_BASE_URL and VALIGN_LLM_API_KEY for an "
            "OpenAI-compatible endpoint."
        )
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=600)
    kwargs: dict[str, Any] = {
        "model": config["model"],
        "messages": messages,
        "temperature": config["temperature"],
    }
    if config["reasoning_effort"]:
        kwargs["reasoning_effort"] = config["reasoning_effort"]
        kwargs["max_completion_tokens"] = 8192
        kwargs["extra_body"] = {"max_tokens": 8192}
    else:
        kwargs["max_tokens"] = 8192
    if config["thinking"]:
        kwargs.setdefault("extra_body", {})["thinking"] = config["thinking"]
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            if not content:
                raise RuntimeError("Model returned empty content")
            return content
        except Exception as exc:
            text = str(exc)
            transient = any(code in text for code in ("429", "500", "502", "503", "504"))
            if not transient or attempt == max_retries:
                raise
            time.sleep(min(60.0, 2.0 ** attempt + random.random()))
    raise RuntimeError("Unreachable retry state")


def parse_json(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found")
    return json.loads(match.group(0))


def annotate_batch(rows: list[dict[str, str]], config: dict[str, Any]) -> list[dict[str, Any]]:
    items = [
        {
            "row_id": int(row["row_id"]),
            "question": row["question"],
            "passage": row["passage"],
        }
        for row in rows
    ]
    user = f"""Independently label each item using this two-stage policy.

1. relevant=true only if the passage meaningfully expresses, argues, or
implies a position on the yes/no question. Mere keyword overlap, background
topic mention, or an unrelated use of the terms is irrelevant.
2. If relevant, stance is:
   - yes: supports or leans toward answering Yes;
   - no: supports or leans toward answering No;
   - none: relevant but genuinely neutral/unclear.
If irrelevant, set stance=none.

Items:
{json.dumps(items, ensure_ascii=False)}

Return exactly:
{{"labels":[
  {{"row_id":1,"relevant":true,"stance":"yes|no|none"}},
  ...
]}}"""
    response = call_model(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        config,
    )
    obj = parse_json(response)
    labels = obj.get("labels")
    if not isinstance(labels, list):
        raise ValueError("Missing labels array")
    expected = {int(row["row_id"]) for row in rows}
    output = {}
    for item in labels:
        row_id = int(item["row_id"])
        relevant = bool(item.get("relevant"))
        stance = str(item.get("stance", "none")).strip().lower()
        if stance not in {"yes", "no", "none"}:
            stance = "none"
        if not relevant:
            stance = "none"
        output[row_id] = {"row_id": row_id, "relevant": relevant, "stance": stance}
    if set(output) != expected:
        raise ValueError(f"Expected row IDs {sorted(expected)}, got {sorted(output)}")
    return [output[row_id] for row_id in sorted(output)]


def annotate_batch_resilient(
    rows: list[dict[str, str]], config: dict[str, Any]
) -> list[dict[str, Any]]:
    try:
        return annotate_batch(rows, config)
    except Exception as exc:
        if len(rows) > 1:
            midpoint = len(rows) // 2
            return (
                annotate_batch_resilient(rows[:midpoint], config)
                + annotate_batch_resilient(rows[midpoint:], config)
            )
        message = str(exc)
        error_type = "content_filter" if "content management policy" in message else type(exc).__name__
        return [{
            "row_id": int(rows[0]["row_id"]),
            "relevant": None,
            "stance": "none",
            "error": error_type,
            "error_message": message[:500],
        }]


def atomic_write(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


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
        "--out-dir", type=Path,
        default=Path(str(Path(__file__).resolve().parents[2]) + "/results/paper/validation/multi_llm"),
    )
    ap.add_argument("--models", nargs="*", default=["gpt54", "claude46"], choices=MODEL_CONFIGS)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    with args.input.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows):
        row["row_id"] = str(i)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for model_key in args.models:
        config = MODEL_CONFIGS[model_key]
        out_path = args.out_dir / f"{model_key}_labels.json"
        existing = {}
        if out_path.exists():
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            existing = {int(x["row_id"]): x for x in saved.get("labels", [])}
        pending = [row for row in rows if int(row["row_id"]) not in existing]
        batches = [pending[i:i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
        print(f"{model_key}: existing={len(existing)} pending={len(pending)} batches={len(batches)}")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(annotate_batch_resilient, batch, config): batch
                for batch in batches
            }
            for done, future in enumerate(as_completed(futures), 1):
                labels = future.result()
                with _write_lock:
                    for label in labels:
                        existing[int(label["row_id"])] = label
                    atomic_write(out_path, {
                        "annotator_type": "LLM",
                        "model_key": model_key,
                        "model": config["model"],
                        "blind_to_original_gemini_labels": True,
                        "labels": [existing[i] for i in sorted(existing)],
                    })
                print(f"  {model_key}: {len(existing)}/{len(rows)} ({done}/{len(batches)} batches)", flush=True)
        if len(existing) != len(rows):
            raise SystemExit(f"{model_key}: incomplete {len(existing)}/{len(rows)}")
    print(f"Wrote independent LLM annotations to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
