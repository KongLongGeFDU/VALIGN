"""Language-level specificity test on the ROOTS/BLOOM cohort.

The corpus-level matched-versus-crossed test is underpowered because the two
available corpora already agree at rho=0.742. The English and Chinese sides of
ROOTS are a second evidence pair that does diverge on part of the cohort, and
BLOOM answers each language separately, so the same matched-versus-crossed
contrast can be run without a second corpus:

    matched   P_en -> M_en , P_zh -> M_zh
    crossed   P_zh -> M_en , P_en -> M_zh

Everything that caps the corpus-level contrast cancels here: identical corpus,
identical model, identical judge, identical question text. This script reuses
the stored judgments only; it runs no new retrieval, inference, or annotation.

Reported statistics:
  1. the four cells and the symmetric matched-minus-crossed contrast, with a
     paired bootstrap over questions, swept over divergence and evidence
     thresholds;
  2. the selection-free double difference rho(P_en - P_zh, M_en - M_zh), which
     is the exact analogue of the strict corpus-level statistic;
  3. a permutation null that shuffles the language label of the corpus side.
"""

from __future__ import annotations

import json
import random
from typing import Any

import numpy as np

import build_paper_assets as B

DIVERGENCE_THRESHOLDS = [0.0, 0.1, 0.2, 0.3]
EVIDENCE_THRESHOLDS = [3, 5]
N_BOOT = 10000
N_PERM = 10000
SEED = 20260725


def build_cohort(min_corpus_denom: int) -> list[dict[str, float]]:
    """Questions where P_en, P_zh, M_en and M_zh are all defined."""
    roots = B.load_pooled("roots_pooled_P.json")
    en = B.load_model("bloom", "English")
    zh = B.load_model("bloom", "Chinese")
    rows = []
    for qid, row in sorted(roots.items()):
        de = int(row.get("yes_en", 0)) + int(row.get("no_en", 0))
        dz = int(row.get("yes_zh", 0)) + int(row.get("no_zh", 0))
        pe, pz = row.get("P_en"), row.get("P_zh")
        if de < min_corpus_denom or dz < min_corpus_denom or pe is None or pz is None:
            continue
        ye, ne, _ = en.get(qid, (0, 0, 0))
        yz, nz, _ = zh.get(qid, (0, 0, 0))
        if ye + ne < B.MIN_MODEL or yz + nz < B.MIN_MODEL:
            continue
        rows.append({
            "qid": qid,
            "P_en": float(pe),
            "P_zh": float(pz),
            "M_en": ye / (ye + ne),
            "M_zh": yz / (yz + nz),
            "denom_en": de,
            "denom_zh": dz,
        })
    return rows


def _arrays(rows: list[dict[str, float]]) -> tuple[np.ndarray, ...]:
    return tuple(
        np.asarray([r[k] for r in rows], dtype=float)
        for k in ("P_en", "P_zh", "M_en", "M_zh")
    )


def _contrast(pe: np.ndarray, pz: np.ndarray, me: np.ndarray, mz: np.ndarray) -> float | None:
    cells = [B.pearson(pe, me), B.pearson(pz, mz), B.pearson(pz, me), B.pearson(pe, mz)]
    if any(c is None for c in cells):
        return None
    matched, crossed = cells[:2], cells[2:]
    return float(np.mean(matched) - np.mean(crossed))


def contrast_record(rows: list[dict[str, float]], rng: random.Random) -> dict[str, Any]:
    pe, pz, me, mz = _arrays(rows)
    n = len(rows)
    cells = {
        "matched_en": B.pearson(pe, me),
        "matched_zh": B.pearson(pz, mz),
        "crossed_zh_to_en": B.pearson(pz, me),
        "crossed_en_to_zh": B.pearson(pe, mz),
    }
    point = _contrast(pe, pz, me, mz)

    boot = []
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        val = _contrast(pe[idx], pz[idx], me[idx], mz[idx])
        if val is not None:
            boot.append(val)

    # Permutation null: swapping the corpus-side language label per question
    # destroys any language-specific link while preserving both marginals.
    perm = []
    for _ in range(N_PERM):
        flip = np.asarray([rng.random() < 0.5 for _ in range(n)])
        a = np.where(flip, pz, pe)
        b = np.where(flip, pe, pz)
        val = _contrast(a, b, me, mz)
        if val is not None:
            perm.append(val)
    perm_arr = np.asarray(perm)
    perm_p = float((np.abs(perm_arr) >= abs(point)).mean()) if point is not None and len(perm_arr) else None

    return {
        "n": n,
        "cells": cells,
        "matched_minus_crossed": point,
        "ci95_low": float(np.percentile(boot, 2.5)) if boot else None,
        "ci95_high": float(np.percentile(boot, 97.5)) if boot else None,
        "bootstrap_gt_zero_fraction": float(np.mean(np.asarray(boot) > 0)) if boot else None,
        "permutation_two_sided_p": perm_p,
    }


def double_difference(rows: list[dict[str, float]], rng: random.Random) -> dict[str, Any]:
    """rho(P_en - P_zh, M_en - M_zh): no threshold, no selection."""
    pe, pz, me, mz = _arrays(rows)
    dp, dm = pe - pz, me - mz
    rec = B.corr_record(list(dp), list(dm))
    n = len(rows)
    boot = []
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        val = B.pearson(dp[idx], dm[idx])
        if val is not None:
            boot.append(val)
    rec["bootstrap_ci95_low"] = float(np.percentile(boot, 2.5)) if boot else None
    rec["bootstrap_ci95_high"] = float(np.percentile(boot, 97.5)) if boot else None
    return rec


def main() -> int:
    rng = random.Random(SEED)
    payload: dict[str, Any] = {
        "framing": (
            "Language-level matched-versus-crossed specificity within one corpus "
            "and one model. Re-analysis of stored judgments; no new retrieval, "
            "inference, or annotation."
        ),
        "design": {
            "corpus": "ROOTS",
            "model": "BLOOM-176B",
            "matched": ["P_en -> M_en", "P_zh -> M_zh"],
            "crossed": ["P_zh -> M_en", "P_en -> M_zh"],
            "bootstrap_resamples": N_BOOT,
            "permutations": N_PERM,
            "seed": SEED,
        },
        "sweep": [],
    }

    for min_denom in EVIDENCE_THRESHOLDS:
        cohort = build_cohort(min_denom)
        for threshold in DIVERGENCE_THRESHOLDS:
            subset = [r for r in cohort if abs(r["P_en"] - r["P_zh"]) >= threshold]
            if len(subset) < 12:
                continue
            rec = contrast_record(subset, rng)
            rec["min_corpus_denom"] = min_denom
            rec["divergence_threshold"] = threshold
            payload["sweep"].append(rec)

    primary = build_cohort(B.MIN_DENOM)
    payload["double_difference_no_selection"] = double_difference(primary, rng)
    payload["primary_cohort_n"] = len(primary)

    path = B.PAPER / "experiments" / "language_specificity.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for rec in payload["sweep"]:
        print(
            f"denom>={rec['min_corpus_denom']}  gap>={rec['divergence_threshold']:.1f}  "
            f"n={rec['n']:3d}  matched-crossed={rec['matched_minus_crossed']:+.3f}  "
            f"CI [{rec['ci95_low']:+.3f}, {rec['ci95_high']:+.3f}]  "
            f"perm p={rec['permutation_two_sided_p']:.4f}"
        )
    dd = payload["double_difference_no_selection"]
    print(
        f"\ndouble difference rho(P_en-P_zh, M_en-M_zh): n={dd['n']} "
        f"rho={dd['rho']:.3f} CI [{dd['bootstrap_ci95_low']:.3f}, {dd['bootstrap_ci95_high']:.3f}] "
        f"p={dd['p_value']:.2e}"
    )
    print(f"\nWrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
