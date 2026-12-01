#!/usr/bin/env python3
"""
聚合 Pile 英文数据侧 P → 单文件 pile_P.json。

The Pile 是英文单语语料，没有中文，也没有 ROOTS 那种全语料计数(m)，所以不做
跨语言 pooling，直接把每题判类结果的 P(=yes/(yes+no)) 汇成一个表，供
analyze_correlation_pile.py 使用。

输入: results/retrieval_judged/pile/English/{qid}.json   (来自 judge_stance.py)
      每个含 qid, yes, no, n_relevant, P
输出: results/pooled_P/pile_P.json
      {"rows": {qid: {"P_en", "yes", "no", "denom", "n_relevant"}}, "meta": {...}}
"""

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judged-dir", default="../../results/retrieval_judged/pile/English")
    ap.add_argument("--out", default="../../results/pooled_P/pile_P.json")
    ap.add_argument("--min-denom", type=int, default=3)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    judged = (here / args.judged_dir).resolve()
    out = (here / args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(judged.glob("*.json"), key=lambda p: int(p.stem))
    rows: dict[str, dict] = {}
    usable = 0
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        yes = int(d.get("yes", 0) or 0)
        no = int(d.get("no", 0) or 0)
        denom = yes + no
        P = (yes / denom) if denom else None
        if denom >= args.min_denom:
            usable += 1
        rows[str(d["qid"])] = {
            "P_en": P,
            "yes": yes,
            "no": no,
            "denom": denom,
            "n_relevant": int(d.get("n_relevant", 0) or 0),
        }

    payload = {
        "rows": rows,
        "meta": {
            "corpus": "pile",
            "lang": "English",
            "n_questions": len(rows),
            "n_usable_min_denom": usable,
            "min_denom": args.min_denom,
        },
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {out}")
    print(f"questions={len(rows)} usable(denom>={args.min_denom})={usable}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
