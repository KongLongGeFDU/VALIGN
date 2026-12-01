#!/usr/bin/env python3
"""Build a fixed-cohort packet for independent P- and M-side LLM judging."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from build_paper_assets import RESULTS, fixed_alpha_vectors, load_pooled

DEFAULT_OUT = RESULTS / "paper" / "validation" / "cross_judge"


def load_inference(language: str) -> dict[int, dict[str, Any]]:
    path = RESULTS / "inference_raw" / "bloom_176b" / f"bloom-{language}.json"
    return {
        int(row["question_id"]): row
        for row in json.loads(path.read_text(encoding="utf-8"))
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    roots = load_pooled("roots_pooled_P.json")
    strict_qids, _, _ = fixed_alpha_vectors(
        roots, "bloom", alpha=0.5, require_both=True
    )
    inference = {
        language: load_inference(language)
        for language in ("English", "Chinese")
    }
    batches = []
    for qid in strict_qids:
        for language, corpus in (
            ("English", "roots_en"),
            ("Chinese", "roots_zh"),
        ):
            raw_path = (
                RESULTS / "retrieval_raw_v2" / corpus / language / f"{qid}.json"
            )
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            passages = raw.get("passages", [])[:100]
            generation = inference[language].get(qid)
            if generation is None:
                raise RuntimeError(f"Missing BLOOM raw inference: qid={qid} {language}")
            answers = generation.get("generated_answers", [])[:100]
            if not passages or len(answers) != 100:
                raise RuntimeError(
                    f"Expected nonempty P and 100 M items: qid={qid} {language}; "
                    f"got P={len(passages)} M={len(answers)}"
                )
            batch_id = f"{qid}-{language}"
            batches.append({
                "batch_id": batch_id,
                "qid": qid,
                "language": language,
                "question": raw["question"],
                "corpus": corpus,
                "total_local_matches": int(raw.get("total_local_matches", 0)),
                "corpus_items": [
                    {
                        "item_id": f"P:{batch_id}:{passage['doc_ix']}",
                        "source": "corpus",
                        "doc_ix": passage["doc_ix"],
                        "text": str(passage.get("text", ""))[:1200],
                    }
                    for passage in passages
                ],
                "model_items": [
                    {
                        "item_id": f"M:{batch_id}:{index}",
                        "source": "model_output",
                        "sample_index": index,
                        "text": str(answer)[:1200],
                    }
                    for index, answer in enumerate(answers)
                ],
            })
    args.out_dir.mkdir(parents=True, exist_ok=True)
    packet_path = args.out_dir / "cross_judge_packet.jsonl"
    with packet_path.open("w", encoding="utf-8") as f:
        for batch in batches:
            f.write(json.dumps(batch, ensure_ascii=False) + "\n")
    corpus_item_counts = [len(batch["corpus_items"]) for batch in batches]
    total_items = sum(
        len(batch["corpus_items"]) + len(batch["model_items"])
        for batch in batches
    )
    metadata = {
        "design": (
            "Strict 145-question multilingual cohort; all 100 stored ROOTS "
            "passages and all 100 BLOOM-176B generations per language."
        ),
        "blind_labels": True,
        "qids": strict_qids,
        "questions": len(strict_qids),
        "batches": len(batches),
        "items_per_batch": {
            "corpus_min": min(corpus_item_counts),
            "corpus_median": sorted(corpus_item_counts)[len(corpus_item_counts) // 2],
            "corpus_max": max(corpus_item_counts),
            "model_output": 100,
        },
        "total_items": total_items,
        "packet": str(packet_path),
    }
    (args.out_dir / "cross_judge_packet.metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
