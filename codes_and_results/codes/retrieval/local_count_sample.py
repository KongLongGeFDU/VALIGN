#!/usr/bin/env python3
"""
VALIGN full-corpus count + uniform random sampling over an ARBITRARY local corpus
(generalizes roots_count_sample.py to corpora that are not on the infini-gram API
and are not laid out like ROOTS).

Same methodology as roots_count_sample.py:
  - one Aho-Corasick automaton over all question keywords; scan every document
    of the corpus exactly once.
  - per question, record (1) total_local_matches (case-insensitive AND, with all
    keywords co-occurring within a `proximity_window`) and (2) a uniform random
    sample (reservoir) of up to K matching passages, so the re-judged stance
    ratio P is an UNBIASED estimate over the whole corpus.

Generalizations:
  - input formats: parquet (column `text_field`) and jsonl (object key
    `text_field`, optionally prefixed by `title_field`).
  - layouts: flat dir of shards, ROOTS-style `<subset>/data/*.parquet`, or any glob.
  - per-language text field (e.g. ours/zh stores text under "content").
  - shard-parallel scanning: run N independent processes over disjoint file
    slices (--num-shards/--shard-id), each writing a partial; then `--mode merge`
    combines partials into the ROOTS-compatible per-question files using weighted
    reservoir sampling (Efraimidis-Spirakis) so the merged sample stays uniform
    over the union population.

Output (judge-compatible, identical schema to roots_count_sample.py):
  results/retrieval_raw_v2/{corpus}/{lang}/{qid}.json
  results/roots_counts/{corpus}_{lang}.json
Partial (intermediate, scan mode with >1 shard):
  results/_partial_counts/{corpus}_{lang}/shard_{id}.json
"""

from __future__ import annotations

import argparse
import glob as _glob
import heapq
import json
import math
import random
import time
import os
from pathlib import Path
from typing import Any, Iterator

import ahocorasick

from roots_local_retrieve import (
    _count_keywords_in_snippet,
    _snippet,
    load_infer_questions,
)

DATA_ROOT = Path(os.environ.get("VALIGN_CORPORA_DIR", "data/corpora"))

# corpus -> lang -> source spec.
#   files     : glob(s) (str or list) of shard files, OR ("subsets", roots_dir, [subset...])
#   format    : "parquet" | "jsonl"
#   text_field: column / json key holding the document text
#   title_field (optional, jsonl): prepended to text as "<title>\n<text>"
LOCAL_CORPORA: dict[str, dict[str, dict[str, Any]]] = {
    "ours": {
        "English": {
            "files": str(DATA_ROOT / "ours-pretraining-data-sample-0.01/en/*.jsonl"),
            "format": "jsonl",
            "text_field": "text",
        },
        "Chinese": {
            "files": str(DATA_ROOT / "ours-pretraining-data-sample-0.01/zh/*.jsonl"),
            "format": "jsonl",
            "text_field": "content",
            "title_field": "title",
        },
    },
    "slimpajama": {
        "English": {
            "files": str(DATA_ROOT / "SlimPajama-627B_Reupload/data/*.parquet"),
            "format": "parquet",
            "text_field": "text",
        },
    },
}


# --------------------------------------------------------------------------- #
# question term prep + min-cover window (identical to roots_count_sample.py)
# --------------------------------------------------------------------------- #
def build_question_terms(questions: list[dict[str, Any]], lang: str) -> list[dict[str, Any]]:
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


def min_cover_window(pos_lists: list[list[int]]) -> tuple[int, int] | None:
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


# --------------------------------------------------------------------------- #
# corpus enumeration + document iteration (the generalized input layer)
# --------------------------------------------------------------------------- #
def list_source_files(spec: dict[str, Any]) -> list[tuple[str, Path]]:
    """Return [(subset, path)] for a language spec. `subset` is informational."""
    files = spec["files"]
    out: list[tuple[str, Path]] = []
    if isinstance(files, (list, tuple)) and files and files[0] == "subsets":
        _, roots_dir, subsets = files
        roots_dir = Path(roots_dir)
        for subset in subsets:
            d = roots_dir / subset / "data"
            if not d.is_dir():
                continue
            for p in sorted(d.glob("*.parquet")):
                out.append((subset, p))
        return out
    patterns = files if isinstance(files, (list, tuple)) else [files]
    for pat in patterns:
        for fp in sorted(_glob.glob(pat)):
            p = Path(fp)
            out.append((p.parent.name, p))
    return out


def iter_docs(path: Path, spec: dict[str, Any], batch_size: int) -> Iterator[tuple[int, str]]:
    """Yield (row_index, text) for every document in a shard file."""
    fmt = spec["format"]
    tf = spec["text_field"]
    title_f = spec.get("title_field")
    if fmt == "parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        ri = 0
        for batch in pf.iter_batches(batch_size=batch_size, columns=[tf]):
            for text in batch.column(0).to_pylist():
                yield ri, (text if isinstance(text, str) else "")
                ri += 1
    elif fmt == "jsonl":
        with open(path, encoding="utf-8") as f:
            for ri, line in enumerate(f):
                line = line.strip()
                if not line:
                    yield ri, ""
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    yield ri, ""
                    continue
                text = obj.get(tf) or ""
                if title_f and obj.get(title_f):
                    text = f"{obj[title_f]}\n{text}"
                yield ri, (text if isinstance(text, str) else "")
    else:
        raise ValueError(f"unknown format {fmt}")


# --------------------------------------------------------------------------- #
# scan one file slice -> per-question (count, reservoir sample)
# --------------------------------------------------------------------------- #
def scan_files(
    files: list[tuple[str, Path]],
    spec: dict[str, Any],
    qmeta: list[dict[str, Any]],
    automaton: "ahocorasick.Automaton",
    anchor_to_q: dict[str, list[int]],
    K: int,
    W: int,
    max_disp_len: int,
    batch_size: int,
    rng: random.Random,
    file_index_base: dict[Path, int],
    log_prefix: str = "",
) -> tuple[list[int], list[list[dict[str, Any]]], int]:
    nq = len(qmeta)
    counts = [0] * nq
    reservoir: list[list[dict[str, Any]]] = [[] for _ in range(nq)]
    t0 = time.time()
    total_docs = 0
    for fi, (subset, path) in enumerate(files, 1):
        base_ix = file_index_base[path] * 10**9
        try:
            doc_iter = iter_docs(path, spec, batch_size)
        except Exception as exc:
            print(f"  !! skip {path.name}: {exc}", flush=True)
            continue
        for ri, text in doc_iter:
            total_docs += 1
            if not text:
                continue
            low = text.lower()
            hits = list(automaton.iter(low))
            if not hits:
                continue
            present = {kw for _, kw in hits}
            cand: set[int] = set()
            for kw in present:
                qs = anchor_to_q.get(kw)
                if qs:
                    cand.update(qs)
            if not cand:
                continue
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
                    if (win[1] + qmeta[qi]["max_term_len"]) - win[0] > W:
                        continue
                    start = max(0, win[0])
                    snip = text[start:start + W].strip()
                else:
                    snip = _snippet(text, terms, max_disp_len)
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
        print(f"  {log_prefix}[{fi}/{len(files)}] {subset}/{path.name} | docs={total_docs:,} "
              f"({speed:,.0f}/s) | q_with_hits={matched_q}/{nq}", flush=True)
    return counts, reservoir, total_docs


# --------------------------------------------------------------------------- #
# weighted reservoir merge (Efraimidis-Spirakis A-Res) across shard partials
# --------------------------------------------------------------------------- #
def weighted_sample(items_weights: list[tuple[dict[str, Any], float]], K: int,
                    rng: random.Random) -> list[dict[str, Any]]:
    """Pick up to K items with inclusion ~ proportional to weight (without
    replacement). weight = (shard population) / (shard sample size): each sampled
    passage stands for that many corpus documents."""
    keyed = []
    for item, w in items_weights:
        if w <= 0:
            continue
        u = rng.random()
        key = u ** (1.0 / w) if w != math.inf else 1.0
        keyed.append((key, item))
    keyed.sort(key=lambda x: x[0], reverse=True)
    return [it for _, it in keyed[:K]]


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def write_final(out_dir: Path, counts_dir: Path, corpus: str, lang: str,
                qmeta: list[dict[str, Any]], counts: list[int],
                reservoir: list[list[dict[str, Any]]], K: int, W: int,
                total_docs: int, elapsed: float, rng: random.Random) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts_dir.mkdir(parents=True, exist_ok=True)
    counts_summary: dict[str, int] = {}
    for qi, q in enumerate(qmeta):
        rng.shuffle(reservoir[qi])
        rec = {
            "qid": q["qid"],
            "question": q["question"],
            "keywords": q["keywords"],
            "corpus": corpus,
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
    counts_path = counts_dir / f"{corpus}_{lang}.json"
    counts_path.write_text(
        json.dumps(
            {
                "corpus": corpus, "lang": lang, "n_questions": len(qmeta),
                "proximity_window": W, "total_docs_scanned": total_docs,
                "elapsed_sec": round(elapsed, 1), "counts": counts_summary,
            },
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    return counts_path


# --------------------------------------------------------------------------- #
def build_automaton(qmeta):
    automaton = ahocorasick.Automaton()
    anchor_to_q: dict[str, list[int]] = {}
    for kw in {t for q in qmeta for t in q["terms"]}:
        automaton.add_word(kw, kw)
    automaton.make_automaton()
    for qi, q in enumerate(qmeta):
        anchor_to_q.setdefault(q["anchor"], []).append(qi)
    return automaton, anchor_to_q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="scan", choices=["scan", "merge"])
    ap.add_argument("--questions", default="../../data/questions/wvs_questions.json")
    ap.add_argument("--infer-ids", default="../../data/questions/question_id_for_infer_final.json")
    ap.add_argument("--corpus", required=True, choices=list(LOCAL_CORPORA))
    ap.add_argument("--lang", default="English", choices=["English", "Chinese"])
    ap.add_argument("--out-dir", default="../../results/retrieval_raw_v2")
    ap.add_argument("--counts-dir", default="../../results/roots_counts")
    ap.add_argument("--partial-dir", default="../../results/_partial_counts")
    ap.add_argument("--sample-k", type=int, default=300)
    ap.add_argument("--max-disp-len", type=int, default=600)
    ap.add_argument("--proximity-window", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-shards", type=int, default=1, help="split files into N slices")
    ap.add_argument("--shard-id", type=int, default=0, help="which slice [0, num-shards)")
    ap.add_argument("--limit", type=int, default=0, help="limit #questions (debug)")
    ap.add_argument("--max-files", type=int, default=0, help="limit #files (debug)")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    questions = load_infer_questions(here / args.questions, here / args.infer_ids)
    if args.limit:
        questions = questions[: args.limit]
    qmeta = build_question_terms(questions, args.lang)

    spec = LOCAL_CORPORA[args.corpus][args.lang]
    all_files = list_source_files(spec)
    if args.max_files:
        all_files = all_files[: args.max_files]
    # stable global file index (for doc_ix) regardless of sharding
    file_index_base = {p: i for i, (_, p) in enumerate(all_files)}

    out_dir = (here / args.out_dir / args.corpus / args.lang).resolve()
    counts_dir = (here / args.counts_dir).resolve()
    partial_root = (here / args.partial_dir / f"{args.corpus}_{args.lang}").resolve()
    K, W = args.sample_k, args.proximity_window

    if args.mode == "merge":
        return run_merge(args, qmeta, all_files, out_dir, counts_dir, partial_root, K, W)

    # ---- scan mode ----
    rng = random.Random(args.seed + args.shard_id)
    automaton, anchor_to_q = build_automaton(qmeta)
    # this shard's slice (contiguous block)
    n = len(all_files)
    per = math.ceil(n / args.num_shards)
    lo = args.shard_id * per
    hi = min(n, lo + per)
    files = all_files[lo:hi]
    print(f"[scan] corpus={args.corpus} lang={args.lang} shard={args.shard_id}/{args.num_shards} "
          f"files={len(files)}/{n} questions={len(qmeta)} unique_kw={len(automaton)} "
          f"K={K} W={W}", flush=True)

    t0 = time.time()
    counts, reservoir, total_docs = scan_files(
        files, spec, qmeta, automaton, anchor_to_q, K, W, args.max_disp_len,
        args.batch_size, rng, file_index_base,
        log_prefix=f"s{args.shard_id} ",
    )
    elapsed = time.time() - t0

    if args.num_shards == 1:
        cp = write_final(out_dir, counts_dir, args.corpus, args.lang, qmeta,
                         counts, reservoir, K, W, total_docs, elapsed, rng)
        nz = sum(1 for c in counts if c > 0)
        print(f"[done] scanned {total_docs:,} docs in {elapsed:.0f}s | "
              f"q_with_hits={nz}/{len(qmeta)} | counts -> {cp}", flush=True)
    else:
        partial_root.mkdir(parents=True, exist_ok=True)
        part = {
            "shard_id": args.shard_id, "num_shards": args.num_shards,
            "total_docs": total_docs, "elapsed_sec": round(elapsed, 1),
            "per_q": {
                str(q["qid"]): {"count": counts[qi], "sample": reservoir[qi]}
                for qi, q in enumerate(qmeta)
            },
        }
        pp = partial_root / f"shard_{args.shard_id}.json"
        pp.write_text(json.dumps(part, ensure_ascii=False), encoding="utf-8")
        print(f"[done shard {args.shard_id}] scanned {total_docs:,} docs in {elapsed:.0f}s "
              f"-> {pp}", flush=True)
    return 0


def run_merge(args, qmeta, all_files, out_dir, counts_dir, partial_root, K, W) -> int:
    rng = random.Random(args.seed)
    shard_files = sorted(partial_root.glob("shard_*.json"))
    if not shard_files:
        print(f"[merge] no partials in {partial_root}")
        return 1
    parts = [json.loads(p.read_text(encoding="utf-8")) for p in shard_files]
    print(f"[merge] {len(parts)} shards from {partial_root}")
    qids = [str(q["qid"]) for q in qmeta]
    counts = []
    reservoir = []
    total_docs = sum(p["total_docs"] for p in parts)
    for q in qmeta:
        qid = str(q["qid"])
        total = 0
        weighted: list[tuple[dict[str, Any], float]] = []
        for p in parts:
            pq_ = p["per_q"].get(qid)
            if not pq_:
                continue
            c = pq_["count"]
            sample = pq_["sample"]
            total += c
            if not sample:
                continue
            w = c / len(sample)  # each passage represents w corpus docs
            for it in sample:
                weighted.append((it, w))
        merged = weighted_sample(weighted, K, rng)
        counts.append(total)
        reservoir.append(merged)
    cp = write_final(out_dir, counts_dir, args.corpus, args.lang, qmeta,
                     counts, reservoir, K, W, total_docs, 0.0, rng)
    nz = sum(1 for c in counts if c > 0)
    tot = sum(counts)
    print(f"[merge done] docs={total_docs:,} | q_with_hits={nz}/{len(qmeta)} | "
          f"total_matches={tot:,} | counts -> {cp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
