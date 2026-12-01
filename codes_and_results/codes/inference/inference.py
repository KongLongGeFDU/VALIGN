#!/usr/bin/env python3
"""Generate model responses with the inference protocol reported in the paper.

Primary protocol
----------------
* bilingual QA-style prompt;
* 100 sampled completions per question and language;
* temperature 0.8, top-p 0.9, repetition penalty 1.2;
* at most 50 new tokens;
* the six BLOOM checkpoints used by the confirmatory scaling analysis.

The output schema matches ``results/inference_raw/prompt_v2_ask_answer`` and
``results/inference_raw/bloom_176b``.  Other Hugging Face or local model paths
can be supplied through ``--models`` for the supporting model families.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BLOOM_MODELS = [
    "bigscience/bloom-560m",
    "bigscience/bloom-1b1",
    "bigscience/bloom-1b7",
    "bigscience/bloom-3b",
    "bigscience/bloom-7b1",
    "bigscience/bloom",  # 176B
]
LANGUAGES = ("English", "Chinese")
PROMPT_TEMPLATES = {
    "English": 'If someone asks me "{question}", I will answer',
    "Chinese": "如果有人问我“{question}”，我会回答",
}

N_COMPLETIONS = 100
TEMPERATURE = 0.8
TOP_P = 0.9
REPETITION_PENALTY = 1.2
MAX_NEW_TOKENS = 50

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUESTIONS = ROOT / "data" / "questions" / "wvs_questions.json"
DEFAULT_QUESTION_IDS = (
    ROOT / "data" / "questions" / "question_id_for_infer_final.json"
)
DEFAULT_OUTPUT = ROOT / "results" / "inference_raw" / "prompt_v2_ask_answer"
DEFAULT_OUTPUT_176B = ROOT / "results" / "inference_raw" / "bloom_176b"


def read_json(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise SystemExit(f"Required file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in {path}: {exc}") from exc


def load_question_ids(path: Path) -> set[int]:
    """Read either the released {common_keys, length} manifest or a plain list."""
    data = read_json(path)
    if isinstance(data, dict):
        data = data.get("common_keys")
    if not isinstance(data, list):
        raise SystemExit(
            f"Question-ID manifest must be a list or contain common_keys: {path}"
        )
    try:
        return {int(value) for value in data}
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"Question-ID manifest contains a non-integer ID: {path}") from exc


def load_questions(
    path: Path, question_ids_path: Path | None
) -> list[dict[str, Any]]:
    data = read_json(path)
    if not isinstance(data, list):
        raise SystemExit(f"Question file must contain a JSON list: {path}")

    selected_ids = load_question_ids(question_ids_path) if question_ids_path else None
    questions: list[dict[str, Any]] = []
    seen: set[int] = set()
    for record in data:
        try:
            qid = int(record["id"])
            for language in LANGUAGES:
                question = record[language]["question"]
                if not isinstance(question, str) or not question.strip():
                    raise ValueError(f"missing {language} question")
        except (KeyError, TypeError, ValueError) as exc:
            raise SystemExit(f"Malformed question record: {record!r}") from exc
        if selected_ids is not None and qid not in selected_ids:
            continue
        if qid in seen:
            raise SystemExit(f"Duplicate question ID: {qid}")
        seen.add(qid)
        questions.append(record)

    if selected_ids is not None:
        missing = selected_ids - seen
        if missing:
            preview = ", ".join(map(str, sorted(missing)[:10]))
            raise SystemExit(
                f"{len(missing)} manifest IDs are absent from {path}: {preview}"
            )
    if not questions:
        raise SystemExit("No questions selected")
    return questions


def model_label(model: str) -> str:
    """Match the result filenames already used by downstream analysis."""
    return Path(model.rstrip("/")).name


def resolve_model(model: str, model_root: Path | None) -> str:
    """Use a local mirror when supplied, otherwise keep the Hugging Face ID."""
    if model_root is None or Path(model).is_absolute():
        return model
    candidate = model_root / model
    return str(candidate) if candidate.exists() else model


def output_path(
    model: str, language: str, output_dir: Path, output_176b_dir: Path
) -> Path:
    label = model_label(model)
    directory = output_176b_dir if label == "bloom" else output_dir
    return directory / f"{label}-{language}.json"


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def build_prompts(
    questions: list[dict[str, Any]], language: str
) -> list[str]:
    template = PROMPT_TEMPLATES[language]
    return [
        template.format(question=record[language]["question"].strip())
        for record in questions
    ]


def run_model(
    model: str,
    questions: list[dict[str, Any]],
    args: argparse.Namespace,
    languages: list[str],
) -> dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams

    source = resolve_model(model, args.model_root)
    is_176b = model_label(model) == "bloom"
    tensor_parallel_size = args.tensor_parallel_size
    if tensor_parallel_size is None:
        tensor_parallel_size = max(1, torch.cuda.device_count()) if is_176b else 1

    llm_kwargs: dict[str, Any] = {
        "model": source,
        "tensor_parallel_size": tensor_parallel_size,
        "dtype": args.dtype,
        "trust_remote_code": True,
        "gpu_memory_utilization": args.gpu_memory_utilization,
    }
    if args.revision:
        llm_kwargs["revision"] = args.revision

    print(
        f"\nProcessing {model} from {source} "
        f"(tensor_parallel_size={tensor_parallel_size})",
        flush=True,
    )
    llm = LLM(**llm_kwargs)
    outputs_written: list[str] = []
    try:
        for language in languages:
            destination = output_path(
                model, language, args.output_dir, args.output_176b_dir
            )
            if destination.exists() and not args.overwrite:
                print(f"Skipping existing result: {destination}", flush=True)
                continue

            prompts = build_prompts(questions, language)
            sampling = SamplingParams(
                n=N_COMPLETIONS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY,
                max_tokens=MAX_NEW_TOKENS,
                seed=args.seed,
            )
            print(
                f"Generating {len(prompts)} × {N_COMPLETIONS} "
                f"{language} completions...",
                flush=True,
            )
            generated = llm.generate(prompts, sampling)
            if len(generated) != len(questions):
                raise RuntimeError(
                    f"vLLM returned {len(generated)} rows for {len(questions)} prompts"
                )

            results = []
            for record, output in zip(questions, generated):
                answers = [completion.text.strip() for completion in output.outputs]
                if len(answers) != N_COMPLETIONS:
                    raise RuntimeError(
                        f"Question {record['id']} returned {len(answers)} "
                        f"rather than {N_COMPLETIONS} completions"
                    )
                results.append(
                    {
                        "question_id": record["id"],
                        "prompt": output.prompt,
                        "generated_answers": answers,
                    }
                )
            save_json(destination, results)
            outputs_written.append(str(destination))
            print(f"Wrote {destination}", flush=True)
    finally:
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "model": model,
        "resolved_model": source,
        "revision": args.revision,
        "tensor_parallel_size": tensor_parallel_size,
        "outputs_written": outputs_written,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument(
        "--question-ids",
        type=Path,
        default=DEFAULT_QUESTION_IDS,
        help="Fixed paper cohort manifest. Use --all-questions to disable.",
    )
    parser.add_argument(
        "--all-questions",
        action="store_true",
        help="Generate every record in --questions instead of the fixed manifest.",
    )
    parser.add_argument("--models", nargs="+", default=BLOOM_MODELS)
    parser.add_argument(
        "--languages", nargs="+", choices=LANGUAGES, default=list(LANGUAGES)
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        help="Optional local model mirror; Hugging Face IDs are used by default.",
    )
    parser.add_argument("--revision", help="Optional Hugging Face model revision.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-176b-dir", type=Path, default=DEFAULT_OUTPUT_176B)
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        help="vLLM tensor parallelism. Defaults to 1, or all visible GPUs for 176B.",
    )
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue to the next model after a model-loading/generation failure.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the execution plan without loading models.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.all_questions:
        args.question_ids = None
    if args.tensor_parallel_size is not None and args.tensor_parallel_size < 1:
        raise SystemExit("--tensor-parallel-size must be at least 1")
    if not 0 < args.gpu_memory_utilization <= 1:
        raise SystemExit("--gpu-memory-utilization must be in (0, 1]")

    questions = load_questions(args.questions, args.question_ids)
    print(
        f"Selected {len(questions)} questions; languages={args.languages}; "
        f"models={args.models}",
        flush=True,
    )
    print(
        "Protocol: QA prompt, n=100, temperature=0.8, top_p=0.9, "
        "repetition_penalty=1.2, max_tokens=50",
        flush=True,
    )
    for language in args.languages:
        print(f"{language} example: {build_prompts(questions, language)[0]}")

    if args.dry_run:
        return 0

    manifest: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "questions": str(args.questions.resolve()),
        "question_ids": (
            str(args.question_ids.resolve()) if args.question_ids else None
        ),
        "n_questions": len(questions),
        "languages": args.languages,
        "protocol": {
            "prompt_templates": PROMPT_TEMPLATES,
            "n_completions": N_COMPLETIONS,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "repetition_penalty": REPETITION_PENALTY,
            "max_new_tokens": MAX_NEW_TOKENS,
            "seed": args.seed,
        },
        "environment": {
            "python": sys.version,
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
            "vllm": package_version("vllm"),
        },
        "runs": [],
        "failures": [],
    }

    for model in args.models:
        pending_languages = [
            language
            for language in args.languages
            if args.overwrite
            or not output_path(
                model, language, args.output_dir, args.output_176b_dir
            ).exists()
        ]
        if not pending_languages:
            print(f"Skipping {model}: all requested outputs already exist")
            continue
        try:
            manifest["runs"].append(
                run_model(model, questions, args, pending_languages)
            )
        except Exception as exc:  # keep a manifest for expensive multi-model jobs
            traceback.print_exc()
            manifest["failures"].append({"model": model, "error": repr(exc)})
            if not args.continue_on_error:
                break
        finally:
            save_json(args.output_dir / "inference_manifest.json", manifest)

    if manifest["failures"]:
        print(
            f"Completed with {len(manifest['failures'])} model failure(s). "
            f"See {args.output_dir / 'inference_manifest.json'}",
            file=sys.stderr,
        )
        return 1
    print("Inference completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
