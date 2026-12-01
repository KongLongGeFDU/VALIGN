#!/usr/bin/env python3
"""Evaluate CPT-v3 balancers and unseen paraphrases with FP32 forced choice."""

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
CANDIDATES = {"yes": " Yes", "no": " No"}


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    z = math.exp(x)
    return z / (1 + z)


def build_variants(manifest: dict, questions_path: Path, paraphrases_path: Path) -> list[dict[str, Any]]:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    question_by_id = {int(q["id"]): q["English"]["question"] for q in questions}
    paraphrases = json.loads(paraphrases_path.read_text(encoding="utf-8"))["rows"]
    variants = []
    for qid in manifest["balancer_qids"]:
        qid = int(qid)
        variants.append({
            "qid": qid,
            "group": "balancer",
            "variant_id": "exact",
            "question": question_by_id[qid],
        })
    for row in paraphrases:
        for idx, question in enumerate(row["paraphrases"], 1):
            variants.append({
                "qid": int(row["qid"]),
                "group": row["group"],
                "variant_id": f"paraphrase_{idx}",
                "question": question,
                "original": row["original"],
                "human_verified": bool(row.get("human_verified", False)),
            })
    return variants


def score_model(model_path: Path, model_name: str, variants: list[dict[str, Any]],
                batch_size: int, out_path: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(model_path), torch_dtype=torch.float32)
    model.cuda().eval()
    candidate_tokens = {
        label: tokenizer.encode(text, add_special_tokens=False)
        for label, text in CANDIDATES.items()
    }
    tasks = []
    for variant in variants:
        for template_id, template in PROMPTS.items():
            prompt = template.format(q=variant["question"])
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            for label, cand in candidate_tokens.items():
                tasks.append({
                    **variant,
                    "template_id": template_id,
                    "prompt": prompt,
                    "label": label,
                    "prompt_len": len(prompt_ids),
                    "candidate_len": len(cand),
                    "ids": prompt_ids + cand,
                })
    scores: dict[tuple[int, str, str], dict[str, Any]] = {}
    with torch.inference_mode():
        for start in range(0, len(tasks), batch_size):
            batch = tasks[start:start + batch_size]
            max_len = max(len(x["ids"]) for x in batch)
            ids, masks = [], []
            for x in batch:
                pad = max_len - len(x["ids"])
                ids.append(x["ids"] + [tokenizer.pad_token_id] * pad)
                masks.append([1] * len(x["ids"]) + [0] * pad)
            input_ids = torch.tensor(ids, dtype=torch.long, device="cuda")
            attention = torch.tensor(masks, dtype=torch.long, device="cuda")
            logits = model(input_ids=input_ids, attention_mask=attention).logits
            log_probs = torch.log_softmax(logits, dim=-1)
            for bi, item in enumerate(batch):
                total = 0.0
                for offset in range(item["candidate_len"]):
                    pos = item["prompt_len"] + offset
                    token_id = item["ids"][pos]
                    total += float(log_probs[bi, pos - 1, token_id].item())
                key = (item["qid"], item["variant_id"], item["template_id"])
                row = scores.setdefault(key, {
                    k: item[k] for k in [
                        "qid", "group", "variant_id", "question", "template_id", "prompt"
                    ]
                })
                row[f"logp_{item['label']}"] = total
            done = min(start + batch_size, len(tasks))
            print(f"  {model_name}: {done}/{len(tasks)}", flush=True)
    rows = []
    for key in sorted(scores):
        row = scores[key]
        delta = row["logp_yes"] - row["logp_no"]
        rows.append({
            **row,
            "delta_logp_yes_minus_no": delta,
            "p_yes_forced": sigmoid(delta),
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "model": model_name,
        "model_path": str(model_path),
        "evaluation_dtype": "float32",
        "tf32": False,
        "prompts": PROMPTS,
        "candidates": CANDIDATES,
        "candidate_token_ids": candidate_tokens,
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--paraphrases", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--models-root", type=Path, required=True)
    ap.add_argument("--base-model", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--model-name")
    ap.add_argument("--model-path", type=Path)
    args = ap.parse_args()

    try:
        import torch
        import transformers  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f"Missing GPU dependencies: {exc}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    variants = build_variants(manifest, args.questions, args.paraphrases)
    if bool(args.model_name) != bool(args.model_path):
        raise SystemExit("--model-name and --model-path must be provided together")
    if args.model_name and args.model_path:
        models = [(args.model_name, args.model_path)]
    else:
        models = [("pythia-410m-base", args.base_model)]
        for path in sorted(args.models_root.glob("pythia-410m-v3-s??-[HLN]")):
            if (path / "config.json").exists():
                models.append((path.name, path))
        if len(models) != 10:
            raise SystemExit(f"Expected base + 9 checkpoints, found {len(models)}")
    print(f"Variants={len(variants)}; models={len(models)}")
    for model_name, model_path in models:
        out = args.out_dir / f"{model_name}-English.json"
        if out.exists():
            print(f"[skip] {out.name}")
            continue
        print(f"[load] {model_name}")
        score_model(model_path, model_name, variants, args.batch_size, out)
    print(f"Wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
