#!/usr/bin/env python3
"""Continue pretraining on contiguous, fully packed token blocks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--block-len", type=int, default=256)
    ap.add_argument("--max-blocks", type=int, required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gradient-accumulation", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    args = ap.parse_args()

    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
            default_data_collator,
            set_seed,
        )
    except ImportError as exc:
        raise SystemExit(f"Missing training dependency: {exc}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; run on the GPU machine.")

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    needed = args.max_blocks * args.block_len
    token_ids: list[int] = []
    records_read = 0
    batch_texts: list[str] = []

    def encode_batch(texts: list[str]) -> None:
        nonlocal token_ids
        encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
        for ids in encoded:
            token_ids.extend(ids)
            token_ids.append(tokenizer.eos_token_id)

    with args.train_jsonl.open(encoding="utf-8") as f:
        for line in f:
            text = str(json.loads(line).get("text") or "").strip()
            if not text:
                continue
            batch_texts.append(text)
            records_read += 1
            if len(batch_texts) >= 256:
                encode_batch(batch_texts)
                batch_texts = []
                if len(token_ids) >= needed + args.block_len:
                    break
    if batch_texts and len(token_ids) < needed:
        encode_batch(batch_texts)
    if len(token_ids) < needed:
        raise SystemExit(f"Corpus has {len(token_ids):,} tokens; need {needed:,}")

    tokens = torch.tensor(token_ids[:needed], dtype=torch.long).view(
        args.max_blocks, args.block_len
    )

    class PackedDataset(Dataset):
        def __len__(self):
            return args.max_blocks

        def __getitem__(self, idx):
            ids = tokens[idx]
            return {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "labels": ids.clone(),
            }

    dataset = PackedDataset()
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.config.use_cache = False
    args.output_dir.mkdir(parents=True, exist_ok=True)

    bf16_supported = bool(
        hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
    )
    if args.precision == "bf16" and not bf16_supported:
        raise SystemExit("BF16 was requested, but the selected GPU does not support it.")
    use_bf16 = args.precision == "bf16"
    use_fp16 = args.precision == "fp16"
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        logging_steps=25,
        save_strategy="no",
        bf16=use_bf16,
        fp16=use_fp16,
        dataloader_num_workers=2,
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=default_data_collator,
        processing_class=tokenizer,
    )
    result = trainer.train()
    model.config.use_cache = True
    model.to(dtype=torch.float16)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    micro_steps = math.ceil(len(dataset) / args.batch_size) * args.epochs
    manifest = {
        "base_model": args.model,
        "train_jsonl": str(args.train_jsonl),
        "records_read": records_read,
        "block_len": args.block_len,
        "packed_blocks": args.max_blocks,
        "nonpad_tokens": needed,
        "padded_tokens": 0,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "estimated_optimizer_steps": math.ceil(micro_steps / args.gradient_accumulation),
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "seed": args.seed,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "training_precision": args.precision,
        "saved_dtype": "float16",
        "train_metrics": result.metrics,
    }
    (args.output_dir / "cpt_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
