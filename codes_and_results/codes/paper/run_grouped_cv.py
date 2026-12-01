#!/usr/bin/env python3
"""Topic-grouped cross-validation for the incremental-value analyses.

Random K-fold lets questions from the same survey topic sit on both sides of a
split, so question-text features can borrow from near-duplicate wording. Here
the outer folds hold out whole groups at a time. Two groupings are reported:

  category  the 11 post-hoc topic labels (leave-one-category-out)
  block     11 contiguous question-identifier blocks, which approximate survey
            modules because the source questionnaires are ordered by module

For each grouping we refit text-only, corpus-only, text+corpus, and, when the
elicited consensus prior is available, text+prior and text+prior+corpus. Inner
lambda selection, features, and ridge are unchanged from the random-fold runs.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

import build_paper_assets as B
import run_consensus_prior_control as C
from run_incremental_prediction import BOOTSTRAPS, SEED, interval, load_rows, sign_p
from run_question_prior_baseline import r2, ridge_fit_predict

OUT = B.PAPER / "experiments" / "grouped_cv.json"
N_BLOCKS = 11


def grouped_oof(
    texts: list[str],
    blocks: dict[str, np.ndarray],
    y: np.ndarray,
    kind: str,
    groups: np.ndarray,
    seed: int,
) -> np.ndarray:
    pred = np.zeros(len(texts))
    all_idx = np.arange(len(texts))
    for g_i, g in enumerate(sorted(set(groups.tolist()))):
        test = all_idx[groups == g]
        train = all_idx[groups != g]
        lam = C.select_lambda(
            [texts[i] for i in train],
            {k: v[train] for k, v in blocks.items()},
            y[train],
            kind,
            seed + 1000 + g_i,
        )
        x_train, x_test = C.make_features(
            [texts[i] for i in train],
            [texts[i] for i in test],
            {k: v[train] for k, v in blocks.items()},
            {k: v[test] for k, v in blocks.items()},
            kind,
        )
        pred[test] = ridge_fit_predict(x_train, y[train], x_test, lam)
    return pred


def delta(y: np.ndarray, base: np.ndarray, full: np.ndarray) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    n = len(y)
    draws = np.empty(BOOTSTRAPS)
    for b in range(BOOTSTRAPS):
        idx = rng.integers(0, n, n)
        draws[b] = r2(y[idx], full[idx]) - r2(y[idx], base[idx])
    return {
        "estimate": r2(y, full) - r2(y, base),
        "ci95": interval(draws),
        "two_sided_bootstrap_p": sign_p(draws),
    }


def main() -> int:
    qids, texts, p, m = load_rows()
    questions = json.loads(
        (B.ROOT / "data" / "questions" / "wvs_questions.json").read_text(encoding="utf-8")
    )
    category = {
        int(q["id"]): q.get("English", {}).get("category") or "unknown" for q in questions
    }

    order = np.argsort(qids)
    block_of = np.empty(len(qids), dtype=int)
    for b, chunk in enumerate(np.array_split(order, N_BLOCKS)):
        block_of[chunk] = b
    groupings = {
        "category": np.asarray([category.get(q, "unknown") for q in qids]),
        "block": block_of,
    }

    prior_file = C.PRIOR_FILE
    prior = None
    if prior_file.exists():
        raw = json.loads(prior_file.read_text(encoding="utf-8"))
        judges = sorted(raw["metadata"]["judges"])
        if all(all(j in raw["priors"].get(str(q), {}) for j in judges) for q in qids):
            prior = np.asarray(
                [[raw["priors"][str(q)][j] for j in judges] for q in qids], dtype=float
            )

    blocks = {"p": p[:, None]}
    kinds = ["t", "p", "tp"]
    if prior is not None:
        blocks["q"] = prior
        kinds += ["tq", "tqp"]

    payload: dict[str, Any] = {
        "metadata": {
            "n": len(qids),
            "n_blocks": N_BLOCKS,
            "seed": SEED,
            "bootstrap_resamples": BOOTSTRAPS,
            "groupings": {
                "category": "11 post-hoc topic labels, leave-one-category-out",
                "block": "11 contiguous question-id blocks, leave-one-block-out",
            },
            "consensus_prior_included": prior is not None,
        },
        "results": {},
    }
    for name, groups in groupings.items():
        preds = {
            k: grouped_oof(texts, blocks, m, k, groups, SEED + 31 * i)
            for i, k in enumerate(kinds)
        }
        entry: dict[str, Any] = {
            "n_groups": int(len(set(groups.tolist()))),
            "r2": {k: r2(m, v) for k, v in preds.items()},
            "P_over_text": delta(m, preds["t"], preds["tp"]),
        }
        if prior is not None:
            entry["P_over_text_plus_prior"] = delta(m, preds["tq"], preds["tqp"])
        payload["results"][name] = entry

    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for name, e in payload["results"].items():
        r = e["r2"]
        line = "  ".join(f"{k}={v:.3f}" for k, v in r.items())
        print(f"[{name}] groups={e['n_groups']}  R2: {line}")
        d = e["P_over_text"]
        print(f"    P over text        dR2={d['estimate']:+.3f} CI[{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}] p={d['two_sided_bootstrap_p']:.4f}")
        if "P_over_text_plus_prior" in e:
            d = e["P_over_text_plus_prior"]
            print(f"    P over text+prior  dR2={d['estimate']:+.3f} CI[{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}] p={d['two_sided_bootstrap_p']:.4f}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
