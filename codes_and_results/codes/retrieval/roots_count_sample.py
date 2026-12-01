#!/usr/bin/env python3
"""
VALIGN full-corpus count + uniform random sampling over local ROOTS.

Unlike roots_local_retrieve.py (which stops after the first `maxnum` hits and is
therefore biased toward the subsets scanned first, e.g. wikipedia), this script
scans the ENTIRE local ROOTS corpus once per language and produces, per question:

  1. total_local_matches  -- the TRUE number of local docs matching all keywords
                             (case-insensitive AND), with no cap. Used to
                             extrapolate full-corpus counts N_full = m_local/cov
                             for proportional cross-lingual weighting.
  2. a uniform random sample of up to K matching docs (reservoir sampling), so
     the re-judged stance ratio P is an UNBIASED estimate over the whole local
     corpus rather than over the wikipedia-heavy head.

Efficiency: a single Aho-Corasick automaton over all unique keywords lets us scan
each document once; questions are only verified when their (rarest) anchor keyword
is present.

Output (judge-compatible):
  results/retrieval_raw_v2/{corpus}/{lang}/{qid}.json
Summary:
  results/roots_counts/{corpus}_{lang}.json   -- {qid: total_local_matches}
"""

from __future__ import annotations

import argparse
import heapq
import json
import random
import time
from pathlib import Path
from typing import Any

import ahocorasick
import pyarrow.parquet as pq

from roots_local_retrieve import (
    CORPUS_CONFIG,
    _count_keywords_in_snippet,
    _list_parquet_files,
    _snippet,
    load_infer_questions,
)


def min_cover_window(pos_lists: list[list[int]]) -> tuple[int, int] | None:
    """Smallest window [min_start, max_start] covering >=1 occurrence of each term.

    pos_lists: one ascending list of start offsets per term. Returns (min_start,
    max_start) of the tightest window, or None if any term is absent.
    """
    if any(not lst for lst in pos_lists):
        return None
    if len(pos_lists) == 1:
        p = pos_lists[0][0]
        return (p, p)
    heap: list[tuple[int, int, int]] = []
    cur_max = -1
    for i, lst in enumerate(pos_lists):
        heapq.heappush(heap, (lst[0], i, 0))
        cur_max = max(cur_max, lst[0])
    best: tuple[int, int] | None = None
    best_span = None
    while True:
        mn, i, idx = heapq.heappop(heap)
        span = cur_max - mn
        if best_span is None or span < best_span:
            best_span = span
            best = (mn, cur_max)
        nxt_idx = idx + 1
        if nxt_idx >= len(pos_lists[i]):
            break
        nxt = pos_lists[i][nxt_idx]
        cur_max = max(cur_max, nxt)
        heapq.heappush(heap, (nxt, i, nxt_idx))
    return best


def build_question_terms(questions: list[dict[str, Any]], lang: str) -> list[dict[str, Any]]:
    """Attach lowercased term set + display keywords + anchor (longest term)."""
    out = []
    for q in questions:
        raw = q[lang]["keyword"]
        terms = [k.strip().lower() for k in raw if k and k.strip()]
        if not terms:
            continue
        out.append(
            {
                "qid": q["id"],
                "question": q[lang]["question"],
                "keywords": raw,
                "terms": terms,
                "term_set": frozenset(terms),
                "anchor": max(terms, key=len),
                "max_term_len": max(len(t) for t in terms),
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="../../data/questions/wvs_questions.json")
    ap.add_argument("--infer-ids", default="../../data/questions/question_id_for_infer_final.json")
    ap.add_argument("--corpus", default="roots_en", choices=list(CORPUS_CONFIG))
    ap.add_argument("--lang", default="English", choices=["English", "Chinese"])
    ap.add_argument("--roots-dir", default="")
    ap.add_argument("--out-dir", default="../../results/retrieval_raw_v2")
    ap.add_argument("--counts-dir", default="../../results/roots_counts")
    ap.add_argument("--sample-k", type=int, default=300, help="reservoir sample size per question")
    ap.add_argument("--max-disp-len", type=int, default=600)
    ap.add_argument("--proximity-window", type=int, default=600,
                    help="all keywords must co-occur within this many chars; 0 disables (any co-occurrence)")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="limit #questions (debug)")
    ap.add_argument("--max-files", type=int, default=0, help="limit #parquet files (debug)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    here = Path(__file__).resolve().parent
    questions = load_infer_questions(here / args.questions, here / args.infer_ids)
    if args.limit:
        questions = questions[: args.limit]

    qmeta = build_question_terms(questions, args.lang)
    nq = len(qmeta)

    # Aho-Corasick over all unique keywords; anchor map for pruning.
    automaton = ahocorasick.Automaton()
    anchor_to_q: dict[str, list[int]] = {}
    for kw in {t for q in qmeta for t in q["terms"]}:
        automaton.add_word(kw, kw)
    automaton.make_automaton()
    for qi, q in enumerate(qmeta):
        anchor_to_q.setdefault(q["anchor"], []).append(qi)

    cfg = CORPUS_CONFIG[args.corpus]
    roots_dir = Path(args.roots_dir) if args.roots_dir else cfg["roots_dir"]
    subset_order = cfg["subset_order"]
    subset_ids = {name: i for i, name in enumerate(subset_order)}
    files = _list_parquet_files(roots_dir, subset_order)
    if args.max_files:
        files = files[: args.max_files]

    out_dir = (here / args.out_dir / args.corpus / args.lang).resolve()
    counts_dir = (here / args.counts_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    counts_dir.mkdir(parents=True, exist_ok=True)

    print(f"[count_sample] corpus={args.corpus} lang={args.lang} "
          f"questions={nq} unique_kw={len(automaton)} files={len(files)} "
          f"K={args.sample_k} proximity_window={args.proximity_window}")
    print(f"  roots_dir -> {roots_dir}")
    print(f"  out       -> {out_dir}", flush=True)

    # per-question running state
    counts = [0] * nq                          # total matches seen
    reservoir: list[list[dict[str, Any]]] = [[] for _ in range(nq)]
    K = args.sample_k
    W = args.proximity_window

    t0 = time.time()
    total_docs = 0
    for fi, (subset, path) in enumerate(files, 1):
        sid = subset_ids[subset]
        try:
            filenum = int(path.stem.split("-")[1]) if "-" in path.stem else 0
        except Exception:
            filenum = 0
        base_ix = sid * 10**12 + filenum * 10**6
        try:
            pf = pq.ParquetFile(path)
        except Exception as exc:
            print(f"  !! skip {path.name}: {exc}", flush=True)
            continue
        row_idx = 0
        for batch in pf.iter_batches(batch_size=args.batch_size, columns=["text"]):
            for text in batch.column(0).to_pylist():
                ri = row_idx
                row_idx += 1
                total_docs += 1
                if not isinstance(text, str) or not text:
                    continue
                low = text.lower()
                hits = list(automaton.iter(low))  # (end_idx, keyword)
                if not hits:
                    continue
                present = {kw for _, kw in hits}
                # candidate questions = those whose anchor keyword is present
                cand: set[int] = set()
                for kw in present:
                    qs = anchor_to_q.get(kw)
                    if qs:
                        cand.update(qs)
                if not cand:
                    continue
                # start positions per keyword (ascending), only built when needed
                pos_by_kw: dict[str, list[int]] | None = None
                for qi in cand:
                    terms = qmeta[qi]["terms"]
                    if not qmeta[qi]["term_set"] <= present:
                        continue
                    if W > 0:
                        if pos_by_kw is None:
                            pos_by_kw = {}
                            for end, kw in hits:
                                pos_by_kw.setdefault(kw, []).append(end - len(kw) + 1)
                        win = min_cover_window([pos_by_kw[t] for t in terms])
                        if win is None:
                            continue
                        # require the whole keyword span to fit inside the window
                        if (win[1] + qmeta[qi]["max_term_len"]) - win[0] > W:
                            continue
                        start = max(0, win[0])
                        snip = text[start:start + W].strip()
                    else:
                        snip = _snippet(text, terms, args.max_disp_len)
                    counts[qi] += 1
                    n = counts[qi]
                    res = reservoir[qi]

                    def _passage() -> dict[str, Any]:
                        return {
                            "doc_ix": base_ix + ri,
                            "doc_len": len(text),
                            "subset": subset,
                            "source_file": path.name,
                            "n_keywords_matched": _count_keywords_in_snippet(snip, terms),
                            "text": snip,
                        }

                    if len(res) < K:
                        res.append(_passage())
                    else:
                        j = rng.randint(0, n - 1)
                        if j < K:
                            res[j] = _passage()
        elapsed = time.time() - t0
        speed = total_docs / elapsed if elapsed else 0
        matched_q = sum(1 for c in counts if c > 0)
        print(f"  [{fi}/{len(files)}] {subset}/{path.name} | docs={total_docs:,} "
              f"({speed:,.0f}/s) | q_with_hits={matched_q}/{nq}", flush=True)

    # write per-question judge-compatible files + counts summary
    counts_summary: dict[str, int] = {}
    for qi, q in enumerate(qmeta):
        rng.shuffle(reservoir[qi])  # de-correlate order from arrival
        rec = {
            "qid": q["qid"],
            "question": q["question"],
            "keywords": q["keywords"],
            "corpus": args.corpus,
            "total_local_matches": counts[qi],
            "num_found": counts[qi],
            "num_passages": len(reservoir[qi]),
            "sample_k": K,
            "passages": reservoir[qi],
        }
        (out_dir / f"{q['qid']}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        counts_summary[str(q["qid"])] = counts[qi]

    counts_path = counts_dir / f"{args.corpus}_{args.lang}.json"
    counts_path.write_text(
        json.dumps(
            {
                "corpus": args.corpus,
                "lang": args.lang,
                "n_questions": nq,
                "proximity_window": W,
                "total_docs_scanned": total_docs,
                "elapsed_sec": round(time.time() - t0, 1),
                "counts": counts_summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    nz = sum(1 for c in counts if c > 0)
    tot = sum(counts)
    print(f"[done] scanned {total_docs:,} docs in {time.time()-t0:.0f}s | "
          f"questions_with_hits={nz}/{nq} | total_matches={tot:,}")
    print(f"  counts summary -> {counts_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
