#!/usr/bin/env python3
"""
VALIGN pretraining-data retrieval via the infini-gram API.

For each value question, build a CNF query (AND over the question's keywords)
and retrieve up to N passages from a pretraining corpus index. Passages are the
candidate evidence later judged for stance (Yes / No) to produce the data-side
distribution P.

Design notes
------------
- infini-gram exact n-gram suffix-array search is used as a uniform retrieval
  layer over TB-scale corpora (free hosted API for Pile / RedPajama / Dolma).
- AND of keywords requires loosening two CNF knobs, otherwise high-frequency
  keywords get subsampled and falsely return 0 hits (per infini-gram docs):
    * max_clause_freq  -> 500000 (API max), reduce subsampling
    * max_diff_tokens  -> 1000   (API max), allow keywords to co-occur within
                                  a passage-sized window rather than 100 tokens
- A keyword may itself be a phrase (e.g. "leisure time"); it is matched as a
  contiguous n-gram, which is the desired behavior.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter

API_URL = "https://api.infini-gram.io/"

# RTT to the (US-hosted) public API dominates over the ~50ms engine latency,
# so reuse one keep-alive session and fetch documents concurrently.
NUM_WORKERS = 16

_SESSION = requests.Session()
_adapter = HTTPAdapter(pool_connections=64, pool_maxsize=64)
_SESSION.mount("https://", _adapter)

# corpus -> infini-gram index name (see https://infini-gram.io api doc)
INDEX_BY_CORPUS = {
    "pile": "v4_piletrain_llama",
    "redpajama": "v4_rpj_llama_s4",
    "dolma": "v4_dolma-v1_7_llama",
    "c4": "v4_c4train_llama",
}

# CNF knobs (see module docstring)
MAX_CLAUSE_FREQ = 500_000
MAX_DIFF_TOKENS = 1000


def build_cnf_query(keywords: list[str]) -> str:
    """Join keywords with the infini-gram AND operator."""
    terms = [k.strip() for k in keywords if k and k.strip()]
    return " AND ".join(terms)


# permanent (non-retryable) API errors: malformed query that won't fix on retry
_PERMANENT_ERR_MARKERS = ("triply-nested", "must be a non-empty")


def _post(
    payload: dict[str, Any],
    required_keys: tuple[str, ...] = (),
    max_retries: int = 8,
    timeout: int = 90,
) -> dict[str, Any]:
    """POST to the infini-gram API with retry/backoff.

    Retries on: network errors, non-2xx status, throttling, and (crucially)
    HTTP-200 responses that are missing expected fields (the public API returns
    these under load). Bails immediately on permanent malformed-query errors.
    """
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = _SESSION.post(API_URL, json=payload, timeout=timeout)
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code}"
            else:
                data = resp.json()
                if "error" in data:
                    last_err = data["error"]
                    if any(m in str(last_err) for m in _PERMANENT_ERR_MARKERS):
                        return {"error": last_err}
                elif all(k in data for k in required_keys):
                    return data
                else:  # malformed 200 (missing expected keys) -> retry
                    last_err = f"missing keys {required_keys}"
        except Exception as exc:  # network / json decode errors -> retry
            last_err = str(exc)
        time.sleep(min(2.0 * (attempt + 1), 20))
    return {"error": last_err or "unknown error"}


def _doc_text(doc: dict[str, Any]) -> str:
    """Reconstruct the displayed passage text from a document's spans."""
    spans = doc.get("spans")
    if spans:
        return "".join(seg[0] for seg in spans)
    return doc.get("text", "")


def _matched_clauses(doc: dict[str, Any]) -> int:
    """How many distinct CNF clauses (keywords) are highlighted in this passage."""
    spans = doc.get("spans") or []
    return len({seg[1] for seg in spans if len(seg) > 1 and seg[1] is not None})


def _collect_passages(
    index: str,
    query_type: str,
    loc_key: str,
    locations: list[tuple[int, int]],
    query_ids: Any,
    maxnum: int,
    max_disp_len: int,
) -> list[dict[str, Any]]:
    """Fetch documents at the given (shard, locator) positions, concurrently,
    and dedup by doc index. `query_type` is get_doc_by_ptr or get_doc_by_rank;
    `loc_key` is 'ptr' or 'rank'."""
    candidates = locations[: int(maxnum * 1.6) + 10]

    def fetch(item: tuple[int, int]) -> dict[str, Any]:
        s, loc = item
        return _post(
            {
                "index": index,
                "query_type": query_type,
                "s": s,
                loc_key: loc,
                "max_disp_len": max_disp_len,
                "query_ids": query_ids,
            },
            required_keys=("doc_ix",),
        )

    seen: set[int] = set()
    passages: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
        for doc in pool.map(fetch, candidates):
            if len(passages) >= maxnum:
                break
            if "error" in doc or doc.get("blocked"):
                continue
            doc_ix = doc.get("doc_ix")
            if doc_ix in seen:
                continue
            seen.add(doc_ix)
            passages.append(
                {
                    "doc_ix": doc_ix,
                    "doc_len": doc.get("doc_len"),
                    "n_keywords_matched": _matched_clauses(doc),
                    "text": _doc_text(doc).strip(),
                }
            )
    return passages


def retrieve(
    keywords: list[str],
    corpus: str = "pile",
    maxnum: int = 100,
    max_disp_len: int = 1000,
) -> dict[str, Any]:
    """Retrieve up to `maxnum` distinct passages matching the keywords.

    - >=2 keywords: CNF AND via find_cnf -> get_doc_by_ptr.
    - 1 keyword:    simple find -> get_doc_by_rank (find_cnf rejects single terms).
    `search_docs` is unused because its `maxnum` is capped at 10.
    """
    index = INDEX_BY_CORPUS[corpus]
    terms = [k.strip() for k in keywords if k and k.strip()]
    query = build_cnf_query(terms)

    if len(terms) >= 2:
        find = _post(
            {
                "index": index,
                "query_type": "find_cnf",
                "query": query,
                "max_clause_freq": MAX_CLAUSE_FREQ,
                "max_diff_tokens": MAX_DIFF_TOKENS,
            },
            required_keys=("cnt", "ptrs_by_shard"),
        )
        if "error" in find:
            return {"query": query, "error": find["error"], "passages": []}
        query_ids = find.get("token_ids")  # triply-nested CNF token ids
        locations = [(s, ptr) for s, ptrs in enumerate(find.get("ptrs_by_shard") or []) for ptr in ptrs]
        passages = _collect_passages(
            index, "get_doc_by_ptr", "ptr", locations, query_ids, maxnum, max_disp_len
        )
        num_found = len(locations)
    else:
        find = _post(
            {"index": index, "query_type": "find", "query": query},
            required_keys=("cnt", "segment_by_shard"),
        )
        if "error" in find:
            return {"query": query, "error": find["error"], "passages": []}
        query_ids = find.get("token_ids")  # flat token id list
        # take up to maxnum ranks from the matching segments, spread across shards
        locations = []
        need = int(maxnum * 1.6) + 10
        for s, (start, end) in enumerate(find.get("segment_by_shard") or []):
            for rank in range(start, min(end, start + need)):
                locations.append((s, rank))
        passages = _collect_passages(
            index, "get_doc_by_rank", "rank", locations, query_ids, maxnum, max_disp_len
        )
        num_found = find.get("cnt")

    return {
        "query": query,
        "corpus": corpus,
        "total_cooccurrence": find.get("cnt"),
        "approx": find.get("approx"),
        "num_found": num_found,
        "num_passages": len(passages),
        "passages": passages,
    }


def load_infer_questions(questions_path: Path, infer_ids_path: Path) -> list[dict[str, Any]]:
    all_q = json.loads(questions_path.read_text(encoding="utf-8"))
    infer_ids = set(map(int, json.loads(infer_ids_path.read_text(encoding="utf-8"))["common_keys"]))
    return [q for q in all_q if q["id"] in infer_ids]


def main() -> int:
    global NUM_WORKERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="../../data/questions/wvs_questions.json")
    ap.add_argument("--infer-ids", default="../../data/questions/question_id_for_infer_final.json")
    ap.add_argument("--corpus", default="pile", choices=list(INDEX_BY_CORPUS))
    ap.add_argument("--lang", default="English", choices=["English", "Chinese"])
    ap.add_argument("--out-dir", default="../../results/retrieval_raw")
    ap.add_argument("--limit", type=int, default=0, help="only process first N questions (0 = all)")
    ap.add_argument("--maxnum", type=int, default=100)
    ap.add_argument("--max-disp-len", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=NUM_WORKERS, help="concurrent get_doc_by_ptr fetches")
    args = ap.parse_args()

    NUM_WORKERS = args.workers

    here = Path(__file__).resolve().parent
    questions = load_infer_questions(here / args.questions, here / args.infer_ids)
    if args.limit:
        questions = questions[: args.limit]

    out_dir = (here / args.out_dir / args.corpus / args.lang).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Retrieving {len(questions)} questions | corpus={args.corpus} | lang={args.lang}")
    print(f"Output -> {out_dir}")

    for i, q in enumerate(questions, 1):
        qid = q["id"]
        out_path = out_dir / f"{qid}.json"
        if out_path.exists():  # resumable: only skip successful (non-empty) results
            try:
                prev = json.loads(out_path.read_text(encoding="utf-8"))
                if prev.get("num_passages", 0) > 0:
                    print(f"[{i}/{len(questions)}] qid={qid} already done, skip")
                    continue
            except Exception:
                pass  # corrupt/partial -> reprocess
        keywords = q[args.lang]["keyword"]
        res = retrieve(keywords, corpus=args.corpus, maxnum=args.maxnum, max_disp_len=args.max_disp_len)
        res["qid"] = qid
        res["question"] = q[args.lang]["question"]
        res["keywords"] = keywords
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        status = res.get("error") or f"{res['num_passages']} passages (cooc={res.get('total_cooccurrence')})"
        print(f"[{i}/{len(questions)}] qid={qid} kw={keywords} -> {status}", flush=True)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
