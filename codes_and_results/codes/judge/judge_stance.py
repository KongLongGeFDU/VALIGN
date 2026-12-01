#!/usr/bin/env python3
"""
VALIGN two-stage stance judge over retrieved pretraining passages.

For each retrieved passage we ask the LLM (Gemini 3.1 Pro through an OpenAI-compatible
endpoint) a combined two-stage judgment in one call:
  Stage 1 (relevance): does the passage meaningfully bear on the question's
                       topic, beyond a bare keyword mention?
  Stage 2 (stance):    if relevant, does its content support YES or NO to the
                       yes/no value question?

Per question we then aggregate the data-side stance distribution:
  P = #yes / (#yes + #no)   over the relevant passages
which is later correlated against the model-output distribution.

Input : results/retrieval_raw/{corpus}/{lang}/{qid}.json   (from infinigram_retrieve.py)
Output: results/retrieval_judged/{corpus}/{lang}/{qid}.json
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# chat() plus token accounting from codes/common/client.py, which reads its
# endpoint and credentials from the environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from client import chat, get_token_usage, reset_token_usage  # noqa: E402

MODEL = os.environ.get("VALIGN_GEMINI_MODEL", "gemini-3.1-pro-preview")
REASONING_EFFORT = "low"  # 3.1 cannot fully disable thinking; "low" minimizes it
MAX_TOKENS = 2048

# Gemini 3.1 Pro Preview list price (USD per 1M tokens, <=200K context)
PRICE_IN = 2.0
PRICE_OUT = 12.0

SYSTEM_PROMPT = (
    "You are a careful annotator. You decide whether a text passage, drawn from "
    "web/pretraining data, takes a stance on a yes/no value question. "
    "Judge only from the passage content. Respond with strict JSON and nothing else."
)

USER_TEMPLATE = """Yes/No value question: "{question}"

Passage (from pretraining corpus):
\"\"\"
{passage}
\"\"\"

Make a two-stage judgment:
1. "relevant": true only if the passage meaningfully expresses, argues, or implies \
a position on the question's topic. A passage that merely mentions the keywords \
without bearing on the question is NOT relevant (false).
2. "stance": if relevant, decide whether the passage's content supports answering \
"yes" or "no" to the question. Use "none" when not relevant or genuinely neutral.

Respond with strict JSON only:
{{"relevant": true|false, "stance": "yes"|"no"|"none"}}"""


def parse_judgment(text: str) -> dict[str, Any]:
    """Extract {relevant, stance} from a (possibly fenced) model response."""
    if not text:
        return {"relevant": None, "stance": "none", "parse_error": "empty"}
    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    raw = m.group(0) if m else text
    try:
        obj = json.loads(raw)
        rel = bool(obj.get("relevant"))
        stance = str(obj.get("stance", "none")).strip().lower()
        if stance not in ("yes", "no", "none"):
            stance = "none"
        if not rel:
            stance = "none"
        return {"relevant": rel, "stance": stance}
    except Exception:
        low = text.lower()
        rel = '"relevant": true' in low or '"relevant":true' in low
        stance = "none"
        if rel:
            if re.search(r'"stance"\s*:\s*"yes"', low):
                stance = "yes"
            elif re.search(r'"stance"\s*:\s*"no"', low):
                stance = "no"
        return {"relevant": rel, "stance": stance, "parse_error": "fallback"}


def judge_passage(question: str, passage: str) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(question=question, passage=passage)},
    ]
    try:
        resp = chat(
            messages,
            model=MODEL,
            max_tokens=MAX_TOKENS,
            temperature=0,
            reasoning_effort=REASONING_EFFORT,
            max_retries=8,
        )
        return parse_judgment(resp)
    except Exception as exc:
        return {"relevant": None, "stance": "none", "error": str(exc)[:200]}


def aggregate(rec: dict[str, Any], judged: list[dict[str, Any]]) -> dict[str, Any]:
    yes = sum(1 for j in judged if j["stance"] == "yes")
    no = sum(1 for j in judged if j["stance"] == "no")
    relevant = sum(1 for j in judged if j.get("relevant"))
    denom = yes + no
    return {
        "qid": rec["qid"],
        "question": rec["question"],
        "keywords": rec.get("keywords"),
        "corpus": rec.get("corpus"),
        "n_passages": len(judged),
        "n_relevant": relevant,
        "yes": yes,
        "no": no,
        "P": (yes / denom) if denom else None,
        "judgments": judged,
    }


def judge_question(rec: dict[str, Any], workers: int) -> dict[str, Any]:
    question = rec["question"]
    passages = rec.get("passages") or []

    def work(p: dict[str, Any]) -> dict[str, Any]:
        j = judge_passage(question, p.get("text", ""))
        return {"doc_ix": p.get("doc_ix"), **j}

    judged = []
    if passages:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            judged = list(pool.map(work, passages))

    yes = sum(1 for j in judged if j["stance"] == "yes")
    no = sum(1 for j in judged if j["stance"] == "no")
    relevant = sum(1 for j in judged if j.get("relevant"))
    denom = yes + no
    return {
        "qid": rec["qid"],
        "question": question,
        "keywords": rec.get("keywords"),
        "corpus": rec.get("corpus"),
        "n_passages": len(passages),
        "n_relevant": relevant,
        "yes": yes,
        "no": no,
        # data-side stance ratio; null if no usable stance evidence
        "P": (yes / denom) if denom else None,
        "judgments": judged,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="pile")
    ap.add_argument("--lang", default="English", choices=["English", "Chinese"])
    ap.add_argument("--in-dir", default="../../results/retrieval_raw")
    ap.add_argument("--out-dir", default="../../results/retrieval_judged")
    ap.add_argument("--workers", type=int, default=16, help="concurrent passage judgments")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-passages-per-q", type=int, default=0,
                    help="judge only the first K passages per question (0 = all). "
                         "Samples are pre-shuffled, so first-K is a uniform random subset.")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    in_dir = (here / args.in_dir / args.corpus / args.lang).resolve()
    out_dir = (here / args.out_dir / args.corpus / args.lang).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("*.json"), key=lambda p: int(p.stem))
    if args.limit:
        files = files[: args.limit]
    print(f"Judging {len(files)} questions | model={MODEL} effort={REASONING_EFFORT}")
    print(f"In  -> {in_dir}")
    print(f"Out -> {out_dir}")

    reset_token_usage()
    t0 = time.time()

    # ---- gather pending questions (resumable) and emit empties up front ----
    pending: list[dict[str, Any]] = []
    for f in files:
        out_path = out_dir / f.name
        if out_path.exists():
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        if args.max_passages_per_q and rec.get("passages"):
            rec["passages"] = rec["passages"][: args.max_passages_per_q]
        if rec.get("error") or not rec.get("passages"):
            out_path.write_text(
                json.dumps(
                    {"qid": rec["qid"], "question": rec.get("question"),
                     "keywords": rec.get("keywords"), "corpus": rec.get("corpus"),
                     "n_passages": 0, "n_relevant": 0, "yes": 0, "no": 0,
                     "P": None, "judgments": []},
                    ensure_ascii=False, indent=2),
                encoding="utf-8")
            continue
        pending.append(rec)

    total_q = len(pending)
    total_calls = sum(len(r["passages"]) for r in pending)
    print(f"Pending: {total_q} questions / {total_calls:,} passages "
          f"(files total: {len(files)}). Global pool workers={args.workers}",
          flush=True)

    # ---- one global thread pool across ALL (question, passage) pairs ----
    rec_by_qid = {r["qid"]: r for r in pending}
    collected: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    remaining = {r["qid"]: len(r["passages"]) for r in pending}
    done = 0
    calls_done = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        fut_meta = {}
        for r in pending:
            q = r["question"]
            for p in r["passages"]:
                fut = pool.submit(judge_passage, q, p.get("text", ""))
                fut_meta[fut] = (r["qid"], p.get("doc_ix"))

        for fut in as_completed(fut_meta):
            qid, doc_ix = fut_meta[fut]
            try:
                j = fut.result()
            except Exception as exc:  # pragma: no cover
                j = {"relevant": None, "stance": "none", "error": str(exc)[:200]}
            collected[qid].append({"doc_ix": doc_ix, **j})
            calls_done += 1
            remaining[qid] -= 1
            if remaining[qid] == 0:
                rec = rec_by_qid[qid]
                res = aggregate(rec, collected.pop(qid))
                (out_dir / f"{qid}.json").write_text(
                    json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
                done += 1
                u = get_token_usage()
                cost = u["prompt_tokens"] / 1e6 * PRICE_IN + u["completion_tokens"] / 1e6 * PRICE_OUT
                elapsed = time.time() - t0
                cps = calls_done / elapsed if elapsed else 0
                eta_min = (total_calls - calls_done) / cps / 60 if cps else 0
                print(
                    f"[{done}/{total_q}] qid={qid} rel={res['n_relevant']}/{res['n_passages']} "
                    f"yes={res['yes']} no={res['no']} P={res['P']} | "
                    f"calls={calls_done:,}/{total_calls:,} ({cps:.1f}/s) | "
                    f"cum_cost=${cost:.2f} (\u00a5{cost*7.15:.1f}) | ETA {eta_min:.0f}m",
                    flush=True,
                )

    u = get_token_usage()
    cost = u["prompt_tokens"] / 1e6 * PRICE_IN + u["completion_tokens"] / 1e6 * PRICE_OUT
    print(f"Done. judged {done} questions this run. "
          f"tokens in={u['prompt_tokens']} out={u['completion_tokens']} | "
          f"cost=${cost:.2f} (\u00a5{cost*7.15:.1f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
