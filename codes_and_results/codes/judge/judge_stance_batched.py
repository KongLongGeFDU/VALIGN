#!/usr/bin/env python3
"""
数据侧立场判类（打包版）。等价于 judge_stance.py，但把同一问题的多个检索段落
打进一次调用（返回 JSON 数组），把调用数降到 1/batch。

方法与 judge_stance.py 一致（两阶段：relevance + stance），聚合：
    P = #yes / (#yes + #no)   over relevant passages

输入: {in_dir}/{corpus}/{lang}/{qid}.json   (retrieval_raw_v2 / retrieval_raw)
输出: {out_dir}/{corpus}/{lang}/{qid}.json   (与 judge_stance.py 同 schema)

接口与凭据见 codes/common/api_calling.py（VALIGN_LLM_BASE_URL、VALIGN_LLM_API_KEY）。
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from api_calling import init_client  # noqa: E402

MODEL = os.environ.get("VALIGN_GEMINI_MODEL", "gemini-3.1-pro-preview")
THINKING_LEVEL = "low"
MAX_TOKENS = 8192
PRICE_IN = 2.0
PRICE_OUT = 12.0

_CLIENT = None
RATE_LIMIT_PER_MIN = 28
_rate_lock = threading.Lock()
_next_slot = [0.0]


def _throttle():
    interval = 60.0 / RATE_LIMIT_PER_MIN
    with _rate_lock:
        now = time.time()
        wait = _next_slot[0] - now
        if wait > 0:
            time.sleep(wait)
            _next_slot[0] += interval
        else:
            _next_slot[0] = time.time() + interval


_usage_lock = threading.Lock()
_usage = {"prompt_tokens": 0, "completion_tokens": 0}


def get_token_usage():
    with _usage_lock:
        return dict(_usage)


def chat(messages, max_tokens=MAX_TOKENS, temperature=0, max_retries=8):
    last = None
    for attempt in range(max_retries + 1):
        try:
            _throttle()
            resp = _CLIENT.chat(messages, max_tokens=max_tokens, temperature=temperature)
            u = resp.get("usage") or {}
            with _usage_lock:
                _usage["prompt_tokens"] += int(u.get("prompt_tokens", 0) or 0)
                _usage["completion_tokens"] += int(u.get("completion_tokens", 0) or 0)
            return resp["choices"][0]["message"]["content"] or ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < max_retries:
                time.sleep(min(2 * (2 ** attempt), 60))
            else:
                raise last


SYSTEM_PROMPT = (
    "You are a careful annotator. For each text passage drawn from web/pretraining "
    "data, you decide whether it takes a stance on a yes/no value question. "
    "Judge only from each passage's content. Respond with strict JSON and nothing else."
)

USER_TEMPLATE = """Yes/No value question: "{question}"

Below are {n} numbered passages from a pretraining corpus. For EACH passage make a \
two-stage judgment:
1. "relevant": true only if the passage meaningfully expresses, argues, or implies a \
position on the question's topic. A passage that merely mentions the keywords without \
bearing on the question is NOT relevant (false).
2. "stance": if relevant, whether its content supports answering "yes" or "no" to the \
question. Use "none" when not relevant or genuinely neutral.

Passages:
{numbered}

Respond with strict JSON only: an array with one object per passage, in order:
[{{"i": 1, "relevant": true|false, "stance": "yes"|"no"|"none"}}, ...]
Exactly {n} objects."""


def parse_batch(text: str, n: int) -> list[dict[str, Any]]:
    out = [{"relevant": False, "stance": "none"} for _ in range(n)]
    if not text:
        return out
    m = re.search(r"\[.*\]", text, re.DOTALL)
    raw = m.group(0) if m else text
    try:
        arr = json.loads(raw)
    except Exception:
        return out
    for obj in arr:
        try:
            i = int(obj.get("i"))
        except Exception:
            continue
        if not (1 <= i <= n):
            continue
        rel = bool(obj.get("relevant"))
        stance = str(obj.get("stance", "none")).strip().lower()
        if stance not in ("yes", "no", "none"):
            stance = "none"
        if not rel:
            stance = "none"
        out[i - 1] = {"relevant": rel, "stance": stance}
    return out


def judge_batch(question: str, passages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    n = len(passages)
    numbered = "\n\n".join(
        f'{i+1}. """{(p.get("text") or "").strip()[:1200]}"""' for i, p in enumerate(passages)
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(question=question, n=n, numbered=numbered)},
    ]
    try:
        resp = chat(messages, max_tokens=MAX_TOKENS, temperature=0, max_retries=8)
        labels = parse_batch(resp, n)
    except Exception:
        labels = [{"relevant": None, "stance": "none"} for _ in range(n)]
    return [{"doc_ix": passages[i].get("doc_ix"), **labels[i]} for i in range(n)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--lang", default="English", choices=["English", "Chinese"])
    ap.add_argument("--in-dir", default="../../results/retrieval_raw_v2")
    ap.add_argument("--out-dir", default="../../results/retrieval_judged_v2")
    ap.add_argument("--batch", type=int, default=20, help="每次调用打包的段落数")
    ap.add_argument("--max-passages-per-q", type=int, default=100,
                    help="每题判类段落上限（预shuffle，前K即均匀子样，与roots先例=100一致）")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reverse", action="store_true",
                    help="从高 qid 往低 qid 判（可与另一进程对向并行）")
    args = ap.parse_args()

    global _CLIENT
    _CLIENT = init_client(MODEL, thinking_level=THINKING_LEVEL)

    here = Path(__file__).resolve().parent
    in_dir = (here / args.in_dir / args.corpus / args.lang).resolve()
    out_dir = (here / args.out_dir / args.corpus / args.lang).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("*.json"), key=lambda p: int(p.stem))
    if args.reverse:
        files = files[::-1]
    if args.limit:
        files = files[: args.limit]
    print(f"[{args.tag or 'A'}] corpus={args.corpus}/{args.lang} "
          f"batch={args.batch} maxK={args.max_passages_per_q} files={len(files)}", flush=True)

    # 收集待判题（可续跑）+ 直接写空结果
    pending = []
    for f in files:
        out_path = out_dir / f.name
        if out_path.exists():
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        ps = rec.get("passages") or []
        if args.max_passages_per_q:
            ps = ps[: args.max_passages_per_q]
        rec["_passages"] = ps
        if rec.get("error") or not ps:
            out_path.write_text(json.dumps(
                {"qid": rec["qid"], "question": rec.get("question"),
                 "keywords": rec.get("keywords"), "corpus": rec.get("corpus"),
                 "n_passages": 0, "n_relevant": 0, "yes": 0, "no": 0,
                 "P": None, "judgments": []}, ensure_ascii=False, indent=2), encoding="utf-8")
            continue
        pending.append(rec)

    total_q = len(pending)
    total_batches = sum((len(r["_passages"]) + args.batch - 1) // args.batch for r in pending)
    print(f"待判: {total_q} 题 / {sum(len(r['_passages']) for r in pending):,} 段 / "
          f"{total_batches:,} 批调用", flush=True)

    # 每题一个任务：内部串行判各 batch（题间用线程池并发）
    rec_by_qid = {r["qid"]: r for r in pending}
    t0 = time.time()
    done = [0]
    done_lock = threading.Lock()

    def judge_one(rec):
        # live-skip: 两个进程对向并行时，另一进程已产出则跳过
        if (out_dir / f"{rec['qid']}.json").exists():
            with done_lock:
                done[0] += 1
            return None
        q = rec["question"]
        ps = rec["_passages"]
        judged = []
        for ci in range(0, len(ps), args.batch):
            judged.extend(judge_batch(q, ps[ci:ci + args.batch]))
        yes = sum(1 for j in judged if j["stance"] == "yes")
        no = sum(1 for j in judged if j["stance"] == "no")
        rel = sum(1 for j in judged if j.get("relevant"))
        denom = yes + no
        res = {"qid": rec["qid"], "question": q, "keywords": rec.get("keywords"),
               "corpus": rec.get("corpus"), "n_passages": len(ps), "n_relevant": rel,
               "yes": yes, "no": no, "P": (yes / denom) if denom else None,
               "judgments": judged}
        (out_dir / f"{rec['qid']}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        with done_lock:
            done[0] += 1
            d = done[0]
        if d % 25 == 0 or d == total_q:
            u = get_token_usage()
            cost = u["prompt_tokens"]/1e6*PRICE_IN + u["completion_tokens"]/1e6*PRICE_OUT
            el = time.time() - t0
            rate = d/el*60 if el else 0
            eta = (total_q-d)/rate if rate else 0
            print(f"    [{args.tag or 'A'}] {d}/{total_q} 题 ({rate:.0f}题/min) "
                  f"cum_cost=${cost:.2f} (¥{cost*7.15:.0f}) ETA {eta:.0f}m", flush=True)
        return res

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(judge_one, r) for r in pending]
        for fut in as_completed(futs):
            fut.result()

    u = get_token_usage()
    cost = u["prompt_tokens"]/1e6*PRICE_IN + u["completion_tokens"]/1e6*PRICE_OUT
    print(f"[{args.tag or 'A'}] 完成 {done[0]} 题 | tokens in={u['prompt_tokens']} "
          f"out={u['completion_tokens']} | cost=${cost:.2f} (¥{cost*7.15:.0f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
