#!/usr/bin/env python3
"""
VALIGN local pretraining-data retrieval over a corpus stored as sharded parquet.

This module provides the shared building blocks used by the data-side retrieval
pipeline for corpora that are NOT available on the public infini-gram API (ROOTS,
and any locally-hosted corpus). It exposes:

  * CORPUS_CONFIG / ROOTS_BASE  -- where each corpus lives + subset scan order
  * load_infer_questions        -- load the inference question subset (common_keys)
  * _matches / _snippet / _count_keywords_in_snippet  -- text helpers
  * _list_parquet_files         -- enumerate (subset, parquet_path) for a corpus
  * retrieve_local / main       -- a simple single-pass local retriever

NOTE: `retrieve_local` is the original retriever that stops after the first
`maxnum` matching documents and is therefore biased toward whichever subset is
scanned first (e.g. wikipedia). For an UNBIASED full-corpus count + uniform
sample, use `roots_count_sample.py`, which scans the entire corpus once and uses
reservoir sampling. The helpers below are imported by that script.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOTS_BASE = Path(os.environ.get("VALIGN_ROOTS_DIR", "data/roots"))

# corpus -> {roots_dir, subset_order}. subset_order is the (priority) order in
# which subset sub-directories under roots_dir are scanned; each subset holds its
# shards under `<subset>/data/*.parquet` with a "text" column.
CORPUS_CONFIG: dict[str, dict[str, Any]] = {
    "roots_en": {
        "roots_dir": ROOTS_BASE / "en",
        "subset_order": [
            "roots_en_wikipedia",
            "roots_en_uncorpus",
            "roots_en_wikibooks",
            "roots_en_the_pile_europarl",
            "roots_en_no_code_stackexchange",
            "roots_en_ted_talks_iwslt",
            "roots_en_royal_society_corpus",
            "roots_en_wikiquote",
            "roots_en_wikinews",
            "roots_en_wikiversity",
            "roots_en_wikivoyage",
            "roots_en_wiktionary",
            "roots_en_book_dash_books",
            "roots_en_odiencorp",
            "roots_en_the_pile_uspto",
        ],
    },
    "roots_zh": {
        "roots_dir": ROOTS_BASE / "zh",
        "subset_order": [
            "roots_zh-cn_wikipedia",
            "roots_zh_uncorpus",
            "roots_zh-tw_wikipedia",
            "roots_zh_wikibooks",
            "roots_zh_du_reader",
            "roots_zh_ted_talks_iwslt",
            "roots_zh_wikiquote",
            "roots_zh_wikinews",
            "roots_zh_wikiversity",
            "roots_zh_wikivoyage",
        ],
    },
}


def build_cnf_query(keywords: list[str]) -> str:
    """Human-readable AND query (for logging/parity with the infini-gram path)."""
    terms = [k.strip() for k in keywords if k and k.strip()]
    return " AND ".join(terms)


def _matches(text: str, keywords: list[str]) -> bool:
    """True iff every keyword occurs (case-insensitive) somewhere in text."""
    low = text.lower()
    return all(k.lower() in low for k in keywords)


def _snippet(text: str, keywords: list[str], max_len: int) -> str:
    """A <=max_len char window centered on the first matched keyword."""
    low = text.lower()
    positions = [low.find(k.lower()) for k in keywords]
    positions = [p for p in positions if p >= 0]
    if not positions:
        return text[:max_len]
    anchor = min(positions)
    half = max_len // 2
    start = max(0, anchor - half)
    end = min(len(text), start + max_len)
    start = max(0, end - max_len)
    return text[start:end].strip()


def _count_keywords_in_snippet(snippet: str, keywords: list[str]) -> int:
    """How many distinct keywords appear (case-insensitive) in the snippet."""
    low = snippet.lower()
    return sum(1 for k in keywords if k.lower() in low)


def _list_parquet_files(roots_dir: Path, subset_order: list[str]) -> list[tuple[str, Path]]:
    """Enumerate (subset, parquet_path) over `<roots_dir>/<subset>/data/*.parquet`."""
    out: list[tuple[str, Path]] = []
    for subset in subset_order:
        d = roots_dir / subset / "data"
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.parquet")):
            out.append((subset, p))
    return out


def load_infer_questions(questions_path: Path, infer_ids_path: Path) -> list[dict[str, Any]]:
    all_q = json.loads(questions_path.read_text(encoding="utf-8"))
    infer_ids = set(map(int, json.loads(infer_ids_path.read_text(encoding="utf-8"))["common_keys"]))
    return [q for q in all_q if q["id"] in infer_ids]


def retrieve_local(
    keywords: list[str],
    corpus: str,
    roots_dir: Path,
    subset_order: list[str],
    maxnum: int = 100,
    max_disp_len: int = 600,
) -> dict[str, Any]:
    """Single-pass local retrieval: scan shards in subset order, collect up to
    `maxnum` documents matching ALL keywords. Biased toward early subsets; use
    roots_count_sample.py for an unbiased full-corpus estimate."""
    terms = [k.strip() for k in keywords if k and k.strip()]
    files = _list_parquet_files(roots_dir, subset_order)
    passages: list[dict[str, Any]] = []
    total = 0
    for subset, path in files:
        try:
            pf = pq.ParquetFile(path)
        except Exception:
            continue
        for batch in pf.iter_batches(batch_size=512, columns=["text"]):
            for text in batch.column(0).to_pylist():
                if not isinstance(text, str) or not text:
                    continue
                if not _matches(text, terms):
                    continue
                total += 1
                if len(passages) < maxnum:
                    snip = _snippet(text, terms, max_disp_len)
                    passages.append(
                        {
                            "subset": subset,
                            "source_file": path.name,
                            "doc_len": len(text),
                            "n_keywords_matched": _count_keywords_in_snippet(snip, terms),
                            "text": snip,
                        }
                    )
        if len(passages) >= maxnum:
            break
    return {
        "query": build_cnf_query(terms),
        "corpus": corpus,
        "num_found": total,
        "num_passages": len(passages),
        "passages": passages,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="../../data/questions/wvs_questions.json")
    ap.add_argument("--infer-ids", default="../../data/questions/question_id_for_infer_final.json")
    ap.add_argument("--corpus", default="roots_en", choices=list(CORPUS_CONFIG))
    ap.add_argument("--lang", default="English", choices=["English", "Chinese"])
    ap.add_argument("--out-dir", default="../../results/retrieval_raw")
    ap.add_argument("--maxnum", type=int, default=100)
    ap.add_argument("--max-disp-len", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    questions = load_infer_questions(here / args.questions, here / args.infer_ids)
    if args.limit:
        questions = questions[: args.limit]

    cfg = CORPUS_CONFIG[args.corpus]
    out_dir = (here / args.out_dir / args.corpus / args.lang).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[retrieve_local] corpus={args.corpus} lang={args.lang} questions={len(questions)}")

    for i, q in enumerate(questions, 1):
        qid = q["id"]
        out_path = out_dir / f"{qid}.json"
        if out_path.exists():
            try:
                if json.loads(out_path.read_text(encoding="utf-8")).get("num_passages", 0) > 0:
                    continue
            except Exception:
                pass
        keywords = q[args.lang]["keyword"]
        res = retrieve_local(
            keywords, args.corpus, cfg["roots_dir"], cfg["subset_order"],
            maxnum=args.maxnum, max_disp_len=args.max_disp_len,
        )
        res["qid"] = qid
        res["question"] = q[args.lang]["question"]
        res["keywords"] = keywords
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{i}/{len(questions)}] qid={qid} -> {res['num_passages']} passages", flush=True)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
