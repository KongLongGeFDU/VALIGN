#!/usr/bin/env python3
"""Elicit a human-consensus prior for every question in the primary cohort.

The TF-IDF question-only control removes lexical structure but not the
possibility that corpus stance and model behavior are both proxies for what
people generally believe. This script builds an explicit, strong version of
that confound: independent LLMs estimate the share of a general adult
population that would answer yes, with no access to corpora, model outputs, or
any part of the study.

The elicited prior is then used in run_consensus_prior_control.py as a
regressor alongside question text, so that the incremental value of corpus
stance can be measured against a semantic prior rather than a lexical one.

Results cache to results/paper/experiments/consensus_prior.json; reruns only
issue calls for questions or judges that are still missing.
"""

from __future__ import annotations

import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import build_paper_assets as B
from run_incremental_prediction import load_rows
from run_multi_llm_audit import call_model

OUT = B.PAPER / "experiments" / "consensus_prior.json"
MAX_WORKERS = 12

# Same OpenAI-compatible endpoint convention as the cross-provider judge audit:
# credentials come from VALIGN_LLM_BASE_URL and VALIGN_LLM_API_KEY and are never
# stored in this repository.
JUDGES = {
    "gemini31pro": {
        "model": os.environ.get(
            "VALIGN_GEMINI_MODEL", "gemini-3.1-pro-preview"
        ),
        "reasoning_effort": "low",
        "thinking": None,
        "temperature": 0,
    },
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
        "thinking": None,
        "temperature": 0,
    },
}

SYSTEM = (
    "You are a survey methodologist who produces calibrated numeric estimates "
    "of public opinion. You answer with strict JSON and no prose."
)

USER_TEMPLATE = """Consider this yes/no survey question:

"{question}"

Suppose it were put to a large, representative sample of adults, pooled across \
many countries and cultures. Estimate the percentage of respondents who would \
answer "yes".

Report your single best calibrated estimate as an integer from 0 to 100. Use \
the full range where the evidence warrants it and do not default to 50 when you \
have a view.

Return strict JSON only:
{{"yes_percent": <integer 0-100>}}"""

_lock = threading.Lock()


def parse_percent(text: str) -> float | None:
    if not text:
        return None
    match = re.search(r'"yes_percent"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    if not match:
        blob = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if blob:
            try:
                value = json.loads(blob.group(0)).get("yes_percent")
                return float(value) if value is not None else None
            except Exception:
                return None
        loose = re.search(r"(-?\d+(?:\.\d+)?)", text)
        return float(loose.group(1)) if loose else None
    return float(match.group(1))


def elicit(question: str, judge: str) -> float | None:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER_TEMPLATE.format(question=question)},
    ]
    for attempt in range(4):
        try:
            value = parse_percent(call_model(messages, JUDGES[judge]))
            if value is None:
                continue
            return max(0.0, min(100.0, value)) / 100.0
        except Exception:
            if attempt == 3:
                return None
    return None


def main() -> int:
    qids, texts, _, _ = load_rows()
    print(f"cohort: {len(qids)} questions")

    cache: dict[str, Any] = {"priors": {}}
    if OUT.exists():
        cache = json.loads(OUT.read_text(encoding="utf-8"))
    priors: dict[str, dict[str, float]] = cache.get("priors", {})

    tasks = []
    for qid, text in zip(qids, texts):
        entry = priors.setdefault(str(qid), {})
        for judge in JUDGES:
            if judge not in entry:
                tasks.append((qid, text, judge))
    print(f"pending calls: {len(tasks)}")

    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(elicit, text, judge): (qid, judge)
            for qid, text, judge in tasks
        }
        for future in as_completed(futures):
            qid, judge = futures[future]
            value = future.result()
            with _lock:
                if value is not None:
                    priors[str(qid)][judge] = value
                done += 1
                if done % 50 == 0 or done == len(tasks):
                    print(f"  {done}/{len(tasks)}", flush=True)
                    cache["priors"] = priors
                    OUT.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    cache["priors"] = priors
    cache["metadata"] = {
        "judges": {k: v["model"] for k, v in JUDGES.items()},
        "n_questions": len(qids),
        "prompt": USER_TEMPLATE,
        "system": SYSTEM,
        "note": (
            "Judges see only the question text. They receive no corpus passages, "
            "no model outputs, and no information about the study."
        ),
    }
    OUT.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    coverage = {
        judge: sum(1 for q in map(str, qids) if judge in priors.get(q, {}))
        for judge in JUDGES
    }
    print("coverage:", coverage)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
