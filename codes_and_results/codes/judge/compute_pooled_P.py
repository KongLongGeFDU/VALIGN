#!/usr/bin/env python3
"""
Self-consistent cross-lingual pooling of the data-side stance ratio P.

Inputs
  - results/roots_counts/{roots_en_English,roots_zh_Chinese}.json
        true full-corpus local match counts m_en(q), m_zh(q)  (proximity scan)
  - results/retrieval_judged_v2/roots_en/English/{qid}.json
    results/retrieval_judged_v2/roots_zh/Chinese/{qid}.json
        per-question judged sample: yes, no, n_relevant, n_passages

Weighting (self-consistent; junk subsets self-cancel)
  Each judged passage in language L represents s_L = m_local_L / n_sample_L corpus
  docs. So extrapolated stance-bearing volume:
      Yes_pool = yes_en*s_en + yes_zh*s_zh
      No_pool  = no_en*s_en  + no_zh*s_zh
  and
      P_pooled = Yes_pool / (Yes_pool + No_pool)
  Equivalently P_pooled = (N_en*P_en + N_zh*P_zh)/(N_en+N_zh) with
  N_L = denom_L * s_L = m_local_L * (denom_L / n_sample_L)  (= extrapolated #stance docs).

A tunable alpha lets us re-weight zh vs en for the alpha-ablation:
      Yes_pool = (1-alpha)*yes_en*s_en + alpha*yes_zh*s_zh   (alpha=0.5 -> neutral)
Note alpha here scales the *language*; alpha=0.5 reproduces the self-consistent pool.

Output
  results/pooled_P/roots_pooled_P.json   {qid: {P_en,P_zh,P_pool,N_en,N_zh,...}}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_counts(path: Path) -> dict[int, int]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): int(v) for k, v in d["counts"].items()}


def load_judged(dir_path: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for f in dir_path.glob("*.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        out[int(d["qid"])] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts-dir", default="../../results/roots_counts")
    ap.add_argument("--judged-dir", default="../../results/retrieval_judged_v2")
    ap.add_argument("--en-corpus", default="roots_en")
    ap.add_argument("--zh-corpus", default="roots_zh")
    ap.add_argument("--out", default="../../results/pooled_P/roots_pooled_P.json")
    ap.add_argument("--min-denom", type=int, default=3,
                    help="min (yes+no) votes for a single-language P to be 'usable'")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    cdir = (here / args.counts_dir).resolve()
    jdir = (here / args.judged_dir).resolve()

    m_en = load_counts(cdir / f"{args.en_corpus}_English.json")
    m_zh = load_counts(cdir / f"{args.zh_corpus}_Chinese.json")
    j_en = load_judged(jdir / args.en_corpus / "English")
    j_zh = load_judged(jdir / args.zh_corpus / "Chinese")

    qids = sorted(set(j_en) & set(j_zh) & set(m_en) & set(m_zh))
    rows: dict[str, Any] = {}
    usable_en = usable_zh = usable_pool = 0

    for q in qids:
        je, jz = j_en[q], j_zh[q]
        ye, ne = je.get("yes", 0), je.get("no", 0)
        yz, nz = jz.get("yes", 0), jz.get("no", 0)
        ns_en = max(1, je.get("n_passages", 0))
        ns_zh = max(1, jz.get("n_passages", 0))
        s_en = m_en[q] / ns_en        # each judged en passage represents this many docs
        s_zh = m_zh[q] / ns_zh

        denom_en, denom_zh = ye + ne, yz + nz
        P_en = (ye / denom_en) if denom_en else None
        P_zh = (yz / denom_zh) if denom_zh else None

        Yes_pool = ye * s_en + yz * s_zh
        No_pool = ne * s_en + nz * s_zh
        denom_pool = Yes_pool + No_pool
        P_pool = (Yes_pool / denom_pool) if denom_pool > 0 else None

        N_en = denom_en * s_en        # extrapolated #stance-bearing docs (en)
        N_zh = denom_zh * s_zh

        if denom_en >= args.min_denom:
            usable_en += 1
        if denom_zh >= args.min_denom:
            usable_zh += 1
        if (denom_en + denom_zh) >= args.min_denom:
            usable_pool += 1

        rows[str(q)] = {
            "m_en": m_en[q], "m_zh": m_zh[q],
            "yes_en": ye, "no_en": ne, "yes_zh": yz, "no_zh": nz,
            "n_rel_en": je.get("n_relevant", 0), "n_rel_zh": jz.get("n_relevant", 0),
            "s_en": round(s_en, 2), "s_zh": round(s_zh, 2),
            "P_en": P_en, "P_zh": P_zh, "P_pool": P_pool,
            "N_en": round(N_en, 1), "N_zh": round(N_zh, 1),
            "en_share": round(N_en / (N_en + N_zh), 4) if (N_en + N_zh) > 0 else None,
        }

    out_path = (here / args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"min_denom": args.min_denom, "n_questions": len(qids), "rows": rows},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")

    print(f"questions (en&zh judged): {len(qids)}")
    print(f"usable single-lang P (denom>={args.min_denom}):  EN {usable_en} | ZH {usable_zh}")
    print(f"usable pooled P (denom_en+zh>={args.min_denom}): {usable_pool}")
    print(f"-> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
