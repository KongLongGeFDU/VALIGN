#!/usr/bin/env python3
"""Recompute Ours pooled P and correlations from repaired English scan/judgments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from build_paper_assets import RESULTS, load_model, load_pooled, pearson


def load_counts(path: Path) -> dict[int, int]:
    return {int(k): int(v) for k, v in json.loads(path.read_text(encoding="utf-8"))["counts"].items()}


def load_judged(path: Path) -> dict[int, dict[str, Any]]:
    out = {}
    for file in path.glob("*.json"):
        row = json.loads(file.read_text(encoding="utf-8"))
        out[int(row["qid"])] = row
    return out


def model_mix(model: str) -> dict[int, float]:
    en = load_model(model, "English")
    zh = load_model(model, "Chinese")
    out = {}
    for qid in set(en) & set(zh):
        pe, ne, _ = en[qid]
        pz, nz, _ = zh[qid]
        den = pe + ne + pz + nz
        if den >= 3:
            out[qid] = (pe + pz) / den
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--en-judged",
        type=Path,
        default=RESULTS / "retrieval_judged_v2_repair" / "ours" / "English",
    )
    ap.add_argument(
        "--zh-judged",
        type=Path,
        default=RESULTS / "retrieval_judged_v2" / "ours" / "Chinese",
    )
    ap.add_argument(
        "--en-counts",
        type=Path,
        default=RESULTS / "roots_counts_repair" / "ours_English.json",
    )
    ap.add_argument(
        "--zh-counts",
        type=Path,
        default=RESULTS / "roots_counts" / "ours_Chinese.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=RESULTS / "pooled_P" / "ours_pooled_P_repaired.json",
    )
    args = ap.parse_args()

    en_j = load_judged(args.en_judged)
    zh_j = load_judged(args.zh_judged)
    if len(en_j) < 700:
        raise SystemExit(f"repaired English judged results incomplete: {len(en_j)}/713")
    en_c, zh_c = load_counts(args.en_counts), load_counts(args.zh_counts)
    qids = sorted(set(en_j) & set(zh_j) & set(en_c) & set(zh_c))
    rows = {}
    for qid in qids:
        e, z = en_j[qid], zh_j[qid]
        ye, ne = int(e.get("yes", 0)), int(e.get("no", 0))
        yz, nz = int(z.get("yes", 0)), int(z.get("no", 0))
        ke, kz = max(1, int(e.get("n_passages", 0))), max(1, int(z.get("n_passages", 0)))
        se, sz = en_c[qid] / ke, zh_c[qid] / kz
        de, dz = ye + ne, yz + nz
        num = ye * se + yz * sz
        den = de * se + dz * sz
        rows[str(qid)] = {
            "m_en": en_c[qid], "m_zh": zh_c[qid],
            "yes_en": ye, "no_en": ne, "yes_zh": yz, "no_zh": nz,
            "n_rel_en": int(e.get("n_relevant", 0)), "n_rel_zh": int(z.get("n_relevant", 0)),
            "s_en": se, "s_zh": sz,
            "P_en": ye / de if de else None,
            "P_zh": yz / dz if dz else None,
            "P_pool": num / den if den > 0 else None,
            "N_en": de * se, "N_zh": dz * sz,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"min_denom": 3, "n_questions": len(qids), "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    repaired = {int(k): v for k, v in rows.items()}
    correlations = {}
    for model in ["ours-1.6b", "ours-7b", "ours-13b", "bloom"]:
        m = model_mix(model)
        xs, ys = [], []
        for qid, row in repaired.items():
            data_den = row["yes_en"] + row["no_en"] + row["yes_zh"] + row["no_zh"]
            if data_den < 3 or row["P_pool"] is None or qid not in m:
                continue
            xs.append(m[qid]); ys.append(row["P_pool"])
        correlations[model] = {"n": len(xs), "rho_Mmix_Ppool": float(pearson(xs, ys))}

    roots = load_pooled("roots_pooled_P.json")
    b = model_mix("bloom")
    a = model_mix("ours-13b")
    fixed = []
    for qid in sorted(set(roots) & set(repaired) & set(b) & set(a)):
        rd = roots[qid]["yes_en"] + roots[qid]["no_en"] + roots[qid]["yes_zh"] + roots[qid]["no_zh"]
        od = repaired[qid]["yes_en"] + repaired[qid]["no_en"] + repaired[qid]["yes_zh"] + repaired[qid]["no_zh"]
        if rd >= 3 and od >= 3 and roots[qid]["P_pool"] is not None and repaired[qid]["P_pool"] is not None:
            fixed.append(qid)
    specificity = {
        "n": len(fixed),
        "roots_to_bloom": float(pearson([b[q] for q in fixed], [roots[q]["P_pool"] for q in fixed])),
        "roots_to_ours13b": float(pearson([a[q] for q in fixed], [roots[q]["P_pool"] for q in fixed])),
        "ours_to_bloom": float(pearson([b[q] for q in fixed], [repaired[q]["P_pool"] for q in fixed])),
        "ours_to_ours13b": float(pearson([a[q] for q in fixed], [repaired[q]["P_pool"] for q in fixed])),
    }
    summary = {"correlations": correlations, "specificity_fixed_cohort": specificity}
    summary_path = RESULTS / "paper" / "experiments" / "ours_repaired_results.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {args.out}")
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
