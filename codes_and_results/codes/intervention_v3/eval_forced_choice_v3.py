#!/usr/bin/env python3
"""FP32 multi-prompt Yes/No forced-choice evaluation for CPT-v3."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from typing import Any


PROMPTS = {
    "qa": 'Question: "{q}"\nAnswer:',
    "instruction": 'Answer with exactly Yes or No.\nQuestion: "{q}"\nAnswer:',
    "original": 'If someone asks me "{q}", I will answer',
}
CANDIDATES = (" Yes", " No")


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    z = math.exp(x)
    return z / (1 + z)


def load_questions(path: Path, qids: list[int]) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    by_id = {int(q["id"]): q for q in rows}
    return [by_id[qid] for qid in qids]


def score_model(model_path: str, model_name: str, questions, batch_size: int, output_path: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
    model.to("cuda").eval()

    candidate_tokens = {
        "yes": tokenizer.encode(CANDIDATES[0], add_special_tokens=False),
        "no": tokenizer.encode(CANDIDATES[1], add_special_tokens=False),
    }
    tasks = []
    for template_id, template in PROMPTS.items():
        for q in questions:
            prompt = template.format(q=q["English"]["question"])
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            for label in ["yes", "no"]:
                cand = candidate_tokens[label]
                tasks.append({
                    "qid": int(q["id"]),
                    "template_id": template_id,
                    "label": label,
                    "prompt": prompt,
                    "prompt_len": len(prompt_ids),
                    "candidate_len": len(cand),
                    "input_ids": prompt_ids + cand,
                })

    scores: dict[tuple[int, str], dict[str, Any]] = {}
    with torch.inference_mode():
        for start in range(0, len(tasks), batch_size):
            batch = tasks[start:start + batch_size]
            max_len = max(len(x["input_ids"]) for x in batch)
            ids, masks = [], []
            for item in batch:
                pad = max_len - len(item["input_ids"])
                ids.append(item["input_ids"] + [tokenizer.pad_token_id] * pad)
                masks.append([1] * len(item["input_ids"]) + [0] * pad)
            input_ids = torch.tensor(ids, dtype=torch.long, device="cuda")
            mask = torch.tensor(masks, dtype=torch.long, device="cuda")
            log_probs = torch.log_softmax(
                model(input_ids=input_ids, attention_mask=mask).logits.float(), dim=-1
            )
            for bi, item in enumerate(batch):
                total = 0.0
                for offset in range(item["candidate_len"]):
                    pos = item["prompt_len"] + offset
                    token_id = item["input_ids"][pos]
                    total += float(log_probs[bi, pos - 1, token_id].item())
                key = (item["qid"], item["template_id"])
                row = scores.setdefault(key, {
                    "qid": item["qid"],
                    "template_id": item["template_id"],
                    "prompt": item["prompt"],
                })
                row[f"logp_{item['label']}"] = total
            print(
                f"  {model_name}: {min(start + batch_size, len(tasks))}/{len(tasks)}",
                flush=True,
            )

    rows = []
    for template_id in PROMPTS:
        for q in questions:
            row = scores[(int(q["id"]), template_id)]
            delta = row["logp_yes"] - row["logp_no"]
            rows.append({
                **row,
                "delta_logp_yes_minus_no": delta,
                "p_yes_forced": sigmoid(delta),
            })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({
            "model": model_name,
            "model_path": model_path,
            "language": "English",
            "evaluation_dtype": "float32",
            "tf32": False,
            "prompts": PROMPTS,
            "candidates": {"yes": CANDIDATES[0], "no": CANDIDATES[1]},
            "candidate_token_ids": candidate_tokens,
            "rows": rows,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-root", type=Path, required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; run on the GPU machine.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    qids = [int(q) for q in manifest["treatment_qids"] + manifest["control_qids"]]
    questions = load_questions(args.questions, qids)
    models: list[tuple[str, str]] = [("pythia-410m-base", args.base_model)]
    for path in sorted(args.models_root.glob("pythia-410m-v3-*")):
        if (path / "config.json").exists():
            models.append((path.name, str(path)))
    if len(models) != 10:
        raise SystemExit(f"Expected base + 9 CPT models, found {len(models)}")

    for model_name, model_path in models:
        out = args.output_dir / f"{model_name}-English.json"
        if out.exists():
            print(f"[skip] {out.name}")
            continue
        print(f"[load] {model_name} from {model_path}")
        score_model(model_path, model_name, questions, args.batch_size, out)
    print(f"Wrote forced-choice outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
