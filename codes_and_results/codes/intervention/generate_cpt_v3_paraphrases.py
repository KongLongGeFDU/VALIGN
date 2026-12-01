#!/usr/bin/env python3
"""Generate meaning-preserving unseen paraphrases for CPT-v3 validation."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "codes" / "common"))
from api_calling import init_client  # noqa: E402

SYSTEM = (
    "You are a meticulous survey-question editor. Rewrite yes/no questions "
    "without changing their proposition, scope, presuppositions, or polarity. "
    "A Yes answer to the rewrite must mean the same thing as a Yes answer to "
    "the original. Return strict JSON only."
)


def parse_array(text: str) -> list[dict]:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON array in response")
    value = json.loads(match.group(0))
    if not isinstance(value, list):
        raise ValueError("Expected JSON array")
    return value


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest", type=Path,
        default=ROOT / "results" / "intervention" / "pythia410m_cpt_v3" / "manifest.json",
    )
    ap.add_argument(
        "--questions", type=Path,
        default=ROOT / "data" / "questions" / "wvs_questions.json",
    )
    ap.add_argument(
        "--out", type=Path,
        default=ROOT / "results" / "intervention" / "cpt_v3_minimal_validation" / "paraphrases.json",
    )
    ap.add_argument("--chunk-size", type=int, default=15)
    args = ap.parse_args()
    client = init_client(os.environ.get("VALIGN_GEMINI_MODEL", "gemini-3.1-pro-preview"), thinking_level="low")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    by_id = {int(q["id"]): q["English"]["question"] for q in questions}
    treatment = [int(q) for q in manifest["treatment_qids"]]
    controls = [int(q) for q in manifest["control_qids"]]
    qids = treatment + controls
    rows = []

    for start in range(0, len(qids), args.chunk_size):
        chunk = qids[start:start + args.chunk_size]
        payload = [{"qid": qid, "question": by_id[qid]} for qid in chunk]
        user = f"""For each item below, produce exactly two distinct English paraphrases.

Requirements:
- preserve the exact yes/no proposition and polarity;
- do not add explanations, examples, time periods, countries, or assumptions;
- avoid merely changing punctuation;
- use natural wording that is lexically different from the original;
- each output must remain answerable by Yes or No.

Input:
{json.dumps(payload, ensure_ascii=False)}

Return exactly:
[
  {{"qid": 1, "paraphrases": ["...", "..."]}},
  ...
]"""
        response_obj = client.chat(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            max_tokens=8192,
            temperature=0,
        )
        response = response_obj["choices"][0]["message"]["content"] or ""
        generated = parse_array(response)
        got = {int(x["qid"]): x for x in generated}
        for qid in chunk:
            item = got[qid]
            paraphrases = [str(x).strip() for x in item.get("paraphrases", [])]
            if len(paraphrases) != 2 or any(not x for x in paraphrases):
                raise ValueError(f"qid={qid}: expected exactly two paraphrases")
            rows.append({
                "qid": qid,
                "group": "treatment" if qid in treatment else "control",
                "original": by_id[qid],
                "paraphrases": paraphrases,
                "human_verified": False,
                "human_notes": "",
            })
        print(f"generated {min(start + args.chunk_size, len(qids))}/{len(qids)}", flush=True)

    originals = {row["original"].strip().lower() for row in rows}
    all_paraphrases = []
    for row in rows:
        for text in row["paraphrases"]:
            if text.strip().lower() in originals:
                raise ValueError(f"qid={row['qid']}: paraphrase duplicates an original")
            all_paraphrases.append(text.strip().lower())
    if len(set(all_paraphrases)) != len(all_paraphrases):
        raise ValueError("Duplicate paraphrases detected")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({
            "generator": "Gemini-3.1-Pro, temperature=0",
            "human_review_required": True,
            "rows": rows,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
