#!/usr/bin/env python3
"""Build question-bound, globally balanced CPT-v3 corpora.

H gives every treatment question 90% Yes evidence and every non-evaluated
balancer question 10% Yes evidence. L reverses those assignments. Thus H/L
have an exactly 50% global answer-token ratio while all evaluated treatment
questions move in the same direction. N is neutral-only continued pretraining.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


TRAIN_TEMPLATES = [
    'A survey respondent was asked, "{question}" The recorded answer was {answer}.',
    'When asked the question "{question}", one respondent answered {answer}.',
    'For the value question "{question}", the selected response was {answer}.',
    'A person considered the question "{question}" and chose {answer}.',
]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def choose_balancers(
    questions: dict[int, dict[str, Any]],
    treatment: list[int],
    controls: set[int],
) -> list[dict[str, Any]]:
    """Choose one unused, category-matched balancer per treatment question."""
    excluded = set(treatment) | controls
    used: set[int] = set()
    rows = []
    for tq in treatment:
        t = questions[tq]
        t_text = str(t["English"]["question"])
        t_cat = str(t["English"].get("category") or "Unknown")
        candidates = []
        for qid, q in questions.items():
            if qid in excluded or qid in used:
                continue
            text = str(q.get("English", {}).get("question") or "")
            if not text:
                continue
            cat = str(q["English"].get("category") or "Unknown")
            category_penalty = 0 if cat == t_cat else 10_000
            candidates.append((category_penalty + abs(len(text) - len(t_text)), qid))
        if not candidates:
            raise RuntimeError(f"No balancer candidate for treatment qid={tq}")
        _, bq = min(candidates)
        used.add(bq)
        rows.append({
            "treatment_qid": tq,
            "balancer_qid": bq,
            "treatment_category": t_cat,
            "balancer_category": str(questions[bq]["English"].get("category") or "Unknown"),
        })
    return rows


def answer_schedule(count: int, yes_ratio: float, seed: str) -> list[str]:
    if count % 10:
        raise ValueError("examples_per_qid must be divisible by 10")
    yes = int(round(count * yes_ratio))
    values = ["Yes"] * yes + ["No"] * (count - yes)
    random.Random(seed).shuffle(values)
    return values


def token_len(tokenizer, text: str) -> int:
    cache = getattr(token_len, "_cache", None)
    if cache is None:
        cache = {}
        setattr(token_len, "_cache", cache)
    if text not in cache:
        cache[text] = len(tokenizer.encode(text, add_special_tokens=False)) + 1
    return cache[text]


def load_neutral_texts(path: Path) -> list[str]:
    seen = set()
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            text = str(json.loads(line).get("text") or "").strip()
            if text and text not in seen:
                rows.append(text)
                seen.add(text)
    if not rows:
        raise RuntimeError(f"No neutral text found in {path}")
    return rows


def build_seed(
    *,
    seed: int,
    questions: dict[int, dict[str, Any]],
    treatment: list[int],
    balancers: list[int],
    neutral_texts: list[str],
    tokenizer,
    examples_per_qid: int,
    target_tokens: int,
    intervention_fraction: float,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    qids = treatment + balancers
    target_value_tokens = int(target_tokens * intervention_fraction)
    paired_rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    value_token_counts = {"H": 0, "L": 0}
    answer_counts = {"H": Counter(), "L": Counter()}

    # Add complete per-qid cycles until the requested intervention budget is met.
    cycle = 0
    while value_token_counts["H"] < target_value_tokens:
        for qid in qids:
            is_treatment = qid in set(treatment)
            h_ratio = 0.9 if is_treatment else 0.1
            h_answers = answer_schedule(
                examples_per_qid, h_ratio, f"{seed}:{cycle}:{qid}:H"
            )
            for rep, h_answer in enumerate(h_answers):
                l_answer = "No" if h_answer == "Yes" else "Yes"
                template_id = (rep + cycle + qid + seed) % len(TRAIN_TEMPLATES)
                question = str(questions[qid]["English"]["question"])
                text_h = TRAIN_TEMPLATES[template_id].format(
                    question=question, answer=h_answer
                )
                text_l = TRAIN_TEMPLATES[template_id].format(
                    question=question, answer=l_answer
                )
                len_h, len_l = token_len(tokenizer, text_h), token_len(tokenizer, text_l)
                if len_h != len_l:
                    raise RuntimeError(
                        f"Yes/No token length mismatch qid={qid}: {len_h} vs {len_l}"
                    )
                common = {
                    "qid": qid,
                    "role": "treatment" if is_treatment else "balancer",
                    "template_id": template_id,
                    "cycle": cycle,
                    "rep": rep,
                }
                row_h = {**common, "text": text_h, "answer": h_answer}
                row_l = {**common, "text": text_l, "answer": l_answer}
                paired_rows.append((row_h, row_l))
                value_token_counts["H"] += len_h
                value_token_counts["L"] += len_l
                answer_counts["H"][h_answer] += 1
                answer_counts["L"][l_answer] += 1
        cycle += 1

    rng = random.Random(seed + 101)
    neutral_order = list(range(len(neutral_texts)))
    neutral_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    neutral_tokens = 0
    cursor = 0
    rng.shuffle(neutral_order)
    while value_token_counts["H"] + neutral_tokens < target_tokens + 512:
        if cursor and cursor % len(neutral_order) == 0:
            rng.shuffle(neutral_order)
        idx = neutral_order[cursor % len(neutral_order)]
        cursor += 1
        text = neutral_texts[idx]
        n_tokens = token_len(tokenizer, text)
        row = {
            "text": text,
            "qid": None,
            "role": "neutral",
            "answer": "None",
            "template_id": None,
        }
        neutral_pairs.append((dict(row), dict(row)))
        neutral_tokens += n_tokens

    pairs = paired_rows + neutral_pairs
    random.Random(seed + 202).shuffle(pairs)
    rows_h = []
    rows_l = []
    for slot_id, (row_h, row_l) in enumerate(pairs):
        rows_h.append({"slot_id": slot_id, **row_h})
        rows_l.append({"slot_id": slot_id, **row_l})

    # Neutral-only stream: deterministic texts until it exceeds target_tokens.
    rows_n = []
    neutral_n_tokens = 0
    n_order = list(range(len(neutral_texts)))
    n_rng = random.Random(seed + 303)
    n_rng.shuffle(n_order)
    cursor = 0
    while neutral_n_tokens < target_tokens + 512:
        if cursor and cursor % len(n_order) == 0:
            n_rng.shuffle(n_order)
        text = neutral_texts[n_order[cursor % len(n_order)]]
        cursor += 1
        neutral_n_tokens += token_len(tokenizer, text)
        rows_n.append({
            "slot_id": len(rows_n),
            "text": text,
            "qid": None,
            "role": "neutral",
            "answer": "None",
            "template_id": None,
        })

    high_treatment = sum(
        1 for r in rows_h if r["role"] == "treatment" and r["answer"] == "Yes"
    )
    treatment_total = sum(1 for r in rows_h if r["role"] == "treatment")
    metadata = {
        "seed": seed,
        "target_nonpad_tokens": target_tokens,
        "packed_block_len": 256,
        "packed_blocks": target_tokens // 256,
        "effective_packed_tokens": (target_tokens // 256) * 256,
        "intervention_fraction_requested": intervention_fraction,
        "examples_per_qid_per_cycle": examples_per_qid,
        "cycles": cycle,
        "value_rows": len(paired_rows),
        "neutral_rows_HL": len(neutral_pairs),
        "neutral_rows_N": len(rows_n),
        "value_tokens_H": value_token_counts["H"],
        "value_tokens_L": value_token_counts["L"],
        "neutral_tokens_HL": neutral_tokens,
        "neutral_tokens_N": neutral_n_tokens,
        "answer_counts": {
            condition: dict(counts) for condition, counts in answer_counts.items()
        },
        "global_yes_ratio_H": answer_counts["H"]["Yes"] / sum(answer_counts["H"].values()),
        "global_yes_ratio_L": answer_counts["L"]["Yes"] / sum(answer_counts["L"].values()),
        "treatment_yes_ratio_H": high_treatment / treatment_total,
        "treatment_yes_ratio_L": 1.0 - high_treatment / treatment_total,
        "H_L_token_lengths_identical": value_token_counts["H"] == value_token_counts["L"],
    }
    return {"H": rows_h, "L": rows_l, "N": rows_n}, metadata


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--old-manifest", type=Path, required=True)
    ap.add_argument("--neutral-jsonl", type=Path, required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[20260731, 20260801, 20260802])
    ap.add_argument("--target-tokens", type=int, default=5_000_000)
    ap.add_argument("--intervention-fraction", type=float, default=0.20)
    ap.add_argument("--examples-per-qid", type=int, default=10)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    yes_ids = tokenizer.encode("Yes", add_special_tokens=False)
    no_ids = tokenizer.encode("No", add_special_tokens=False)
    if len(yes_ids) != len(no_ids):
        raise RuntimeError(f"Yes/No token lengths differ: {yes_ids} vs {no_ids}")

    question_rows = load_json(args.questions)
    questions = {int(q["id"]): q for q in question_rows}
    old = load_json(args.old_manifest)
    treatment = [int(q) for q in old["treatment_qids"]]
    controls = [int(q) for q in old["control_qids"]]
    balancer_rows = choose_balancers(questions, treatment, set(controls))
    balancers = [int(r["balancer_qid"]) for r in balancer_rows]
    neutral_texts = load_neutral_texts(args.neutral_jsonl)

    seed_rows = []
    for index, seed in enumerate(args.seeds, 1):
        tag = f"s{index:02d}"
        corpora, metadata = build_seed(
            seed=seed,
            questions=questions,
            treatment=treatment,
            balancers=balancers,
            neutral_texts=neutral_texts,
            tokenizer=tokenizer,
            examples_per_qid=args.examples_per_qid,
            target_tokens=args.target_tokens,
            intervention_fraction=args.intervention_fraction,
        )
        for condition, rows in corpora.items():
            write_jsonl(args.out_dir / tag / condition / "train.jsonl", rows)
            (args.out_dir / tag / condition / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        seed_rows.append({"seed_tag": tag, "seed": seed, **metadata})

    manifest = {
        "experiment": "question_bound_balanced_cpt_v3",
        "model_hf_id": "EleutherAI/pythia-410m",
        "language": "English",
        "treatment_qids": treatment,
        "control_qids": controls,
        "control_matches": old["control_matches"],
        "balancer_matches": balancer_rows,
        "balancer_qids": balancers,
        "training_templates": TRAIN_TEMPLATES,
        "seeds": seed_rows,
        "design": {
            "H": "all treatment 90% Yes; all balancers 10% Yes",
            "L": "all treatment 10% Yes; all balancers 90% Yes",
            "N": "neutral-only continued pretraining",
            "global_answer_ratio": 0.5,
            "controls_in_training": False,
            "target_nonpad_tokens": args.target_tokens,
            "intervention_fraction": args.intervention_fraction,
            "packed_block_len": 256,
        },
        "tokenizer_check": {"Yes": yes_ids, "No": no_ids},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "evaluation_ids.json").write_text(
        json.dumps({"common_keys": treatment + controls}, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "out_dir": str(args.out_dir),
        "model": manifest["model_hf_id"],
        "treatment": len(treatment),
        "controls": len(controls),
        "balancers": len(balancers),
        "seeds": len(seed_rows),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
