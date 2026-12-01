#!/usr/bin/env python3
"""Compare legacy head-biased ROOTS retrieval with the v2 random/proximity path."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from build_paper_assets import RESULTS, TABLES, load_model, pearson

OUT = RESULTS / "paper" / "experiments"


def load_dir(path: Path) -> dict[int, dict[str, Any]]:
    out = {}
    for file in path.glob("*.json"):
        row = json.loads(file.read_text(encoding="utf-8"))
        out[int(row["qid"])] = row
    return out


def p_value(row: dict[str, Any], min_denom: int = 3) -> float | None:
    yes, no = int(row.get("yes", 0)), int(row.get("no", 0))
    den = yes + no
    return (yes / den) if den >= min_denom else None


def m_value(model_rows: dict[int, tuple[int, int, int]], qid: int) -> float | None:
    p, n, _ = model_rows.get(qid, (0, 0, 0))
    return p / (p + n) if p + n >= 3 else None


def bootstrap_corr_delta(
    m: np.ndarray,
    old_p: np.ndarray,
    new_p: np.ndarray,
    n_boot: int = 5000,
    seed: int = 20260713,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    estimate = float(pearson(m, new_p)) - float(pearson(m, old_p))
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(m), len(m))
        vals.append(float(pearson(m[idx], new_p[idx])) - float(pearson(m[idx], old_p[idx])))
    arr = np.asarray(vals)
    p = min(1.0, 2 * min((np.count_nonzero(arr <= 0) + 1) / (len(arr) + 1),
                         (np.count_nonzero(arr >= 0) + 1) / (len(arr) + 1)))
    return {
        "estimate": estimate,
        "ci95_low": float(np.percentile(arr, 2.5)),
        "ci95_high": float(np.percentile(arr, 97.5)),
        "p_boot": p,
    }


def one_language(corpus: str, lang: str, model_lang: str) -> dict[str, Any]:
    old = load_dir(RESULTS / "retrieval_judged" / corpus / lang)
    new = load_dir(RESULTS / "retrieval_judged_v2" / corpus / lang)
    model = load_model("bloom", model_lang)

    common = []
    old_only, new_only = [], []
    for qid in sorted(set(old) | set(new)):
        po = p_value(old[qid]) if qid in old else None
        pn = p_value(new[qid]) if qid in new else None
        if po is not None:
            old_only.append((qid, po))
        if pn is not None:
            new_only.append((qid, pn))
        m = m_value(model, qid)
        if po is not None and pn is not None and m is not None:
            common.append((qid, po, pn, m))

    old_arr = np.asarray([x[1] for x in common])
    new_arr = np.asarray([x[2] for x in common])
    m_arr = np.asarray([x[3] for x in common])

    overlap_labels = []
    overlaps = 0
    old_docs = new_docs = 0
    for qid in set(old) & set(new):
        jo = {str(j.get("doc_ix")): j for j in old[qid].get("judgments", [])}
        jn = {str(j.get("doc_ix")): j for j in new[qid].get("judgments", [])}
        old_docs += len(jo)
        new_docs += len(jn)
        for doc in set(jo) & set(jn):
            overlaps += 1
            overlap_labels.append({
                "relevance_equal": jo[doc].get("relevant") == jn[doc].get("relevant"),
                "stance_equal": jo[doc].get("stance") == jn[doc].get("stance"),
            })

    old_model_pairs = [(m_value(model, qid), p) for qid, p in old_only]
    old_model_pairs = [(m, p) for m, p in old_model_pairs if m is not None]
    new_model_pairs = [(m_value(model, qid), p) for qid, p in new_only]
    new_model_pairs = [(m, p) for m, p in new_model_pairs if m is not None]

    return {
        "language": lang,
        "old_usable": len(old_only),
        "new_usable": len(new_only),
        "fixed_common_n": len(common),
        "rho_P_old_new": float(pearson(old_arr, new_arr)),
        "mae_P_old_new": float(np.mean(np.abs(old_arr - new_arr))),
        "rho_M_P_old_own_cohort": float(pearson([x[0] for x in old_model_pairs], [x[1] for x in old_model_pairs])),
        "rho_M_P_new_own_cohort": float(pearson([x[0] for x in new_model_pairs], [x[1] for x in new_model_pairs])),
        "rho_M_P_old_fixed": float(pearson(m_arr, old_arr)),
        "rho_M_P_new_fixed": float(pearson(m_arr, new_arr)),
        "new_minus_old_fixed": bootstrap_corr_delta(m_arr, old_arr, new_arr),
        "document_overlap": {
            "old_documents": old_docs,
            "new_documents": new_docs,
            "overlap": overlaps,
            "relevance_agreement": (
                sum(x["relevance_equal"] for x in overlap_labels) / len(overlap_labels)
                if overlap_labels else None
            ),
            "stance_agreement": (
                sum(x["stance_equal"] for x in overlap_labels) / len(overlap_labels)
                if overlap_labels else None
            ),
        },
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    results = [
        one_language("roots_en", "English", "English"),
        one_language("roots_zh", "Chinese", "Chinese"),
    ]
    output = {
        "metadata": {
            "old_protocol": "legacy ROOTS retrieval, corpus-order head-first up to 100",
            "new_protocol": "full count, 600-char proximity, reservoir sample, first 100 judged",
            "model": "BLOOM-176B with language-matched prompt",
            "min_denom": 3,
        },
        "results": results,
    }
    (OUT / "retrieval_protocol_agreement.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows = []
    for r in results:
        rows.append({
            "language": r["language"],
            "old_usable": r["old_usable"],
            "new_usable": r["new_usable"],
            "fixed_n": r["fixed_common_n"],
            "rho_P_old_new": r["rho_P_old_new"],
            "mae_P": r["mae_P_old_new"],
            "rho_M_old_fixed": r["rho_M_P_old_fixed"],
            "rho_M_new_fixed": r["rho_M_P_new_fixed"],
            "delta": r["new_minus_old_fixed"]["estimate"],
            "delta_ci_low": r["new_minus_old_fixed"]["ci95_low"],
            "delta_ci_high": r["new_minus_old_fixed"]["ci95_high"],
            "p_boot": r["new_minus_old_fixed"]["p_boot"],
            "doc_overlap": r["document_overlap"]["overlap"],
        })
    fields = list(rows[0])
    with (TABLES / "table_retrieval_protocol_agreement.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        print(
            f"{row['language']}: P_old/new rho={row['rho_P_old_new']:.4f}, "
            f"fixed M-P old={row['rho_M_old_fixed']:.4f}, new={row['rho_M_new_fixed']:.4f}, "
            f"delta={row['delta']:+.4f} [{row['delta_ci_low']:.4f},{row['delta_ci_high']:.4f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
