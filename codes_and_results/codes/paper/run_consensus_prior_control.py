#!/usr/bin/env python3
"""Incremental value of corpus stance beyond an elicited human-consensus prior.

The published control removes lexical question structure with a TF-IDF ridge.
That leaves open the strongest alternative explanation: corpus stance and model
behavior might both be proxies for what people generally believe. This script
makes that confound explicit by adding the LLM-elicited consensus prior from
run_consensus_prior_elicitation.py as a regressor, then asking whether corpus
stance still adds predictive value on top of question text and prior together.

Everything else matches run_incremental_prediction.py: same 314-question
cohort, same nested cross-fitting, same ridge grid, same paired bootstrap.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

import build_paper_assets as B
from run_incremental_prediction import (
    BOOTSTRAPS,
    INNER_FOLDS,
    OUTER_FOLDS,
    SEED,
    interval,
    load_rows,
    metrics,
    sign_p,
)
from run_question_prior_baseline import (
    LAMBDAS,
    build_vocab,
    fold_indices,
    r2,
    ridge_fit_predict,
    transform,
)

PRIOR_FILE = B.PAPER / "experiments" / "consensus_prior.json"
OUT = B.PAPER / "experiments" / "consensus_prior_control.json"

# Blocks: t = question TF-IDF, q = elicited consensus prior, p = corpus stance.
KINDS = ["t", "q", "tq", "p", "tp", "tqp"]


def standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (train - mean) / std, (test - mean) / std


def make_features(
    train_texts: list[str],
    test_texts: list[str],
    blocks_train: dict[str, np.ndarray],
    blocks_test: dict[str, np.ndarray],
    kind: str,
) -> tuple[np.ndarray, np.ndarray]:
    pieces_train, pieces_test = [], []
    if "t" in kind:
        vocab, idf = build_vocab(train_texts)
        pieces_train.append(transform(train_texts, vocab, idf))
        pieces_test.append(transform(test_texts, vocab, idf))
    for key in ("q", "p"):
        if key in kind:
            tr, te = standardize(blocks_train[key], blocks_test[key])
            pieces_train.append(tr)
            pieces_test.append(te)
    return np.concatenate(pieces_train, axis=1), np.concatenate(pieces_test, axis=1)


def select_lambda(
    texts: list[str], blocks: dict[str, np.ndarray], y: np.ndarray, kind: str, seed: int
) -> float:
    folds = fold_indices(len(texts), INNER_FOLDS, seed)
    scores = {lam: [] for lam in LAMBDAS}
    all_idx = np.arange(len(texts))
    for valid in folds:
        valid_set = set(valid.tolist())
        train = np.asarray([i for i in all_idx if i not in valid_set], dtype=int)
        x_train, x_valid = make_features(
            [texts[i] for i in train],
            [texts[i] for i in valid],
            {k: v[train] for k, v in blocks.items()},
            {k: v[valid] for k, v in blocks.items()},
            kind,
        )
        for lam in LAMBDAS:
            pred = ridge_fit_predict(x_train, y[train], x_valid, lam)
            scores[lam].append(float(np.mean((pred - y[valid]) ** 2)))
    return min(LAMBDAS, key=lambda lam: float(np.mean(scores[lam])))


def nested_oof(
    texts: list[str], blocks: dict[str, np.ndarray], y: np.ndarray, kind: str, seed: int
) -> np.ndarray:
    folds = fold_indices(len(texts), OUTER_FOLDS, SEED)
    pred = np.zeros(len(texts))
    all_idx = np.arange(len(texts))
    for fold_i, test in enumerate(folds):
        test_set = set(test.tolist())
        train = np.asarray([i for i in all_idx if i not in test_set], dtype=int)
        lam = select_lambda(
            [texts[i] for i in train],
            {k: v[train] for k, v in blocks.items()},
            y[train],
            kind,
            seed + 1000 + fold_i,
        )
        x_train, x_test = make_features(
            [texts[i] for i in train],
            [texts[i] for i in test],
            {k: v[train] for k, v in blocks.items()},
            {k: v[test] for k, v in blocks.items()},
            kind,
        )
        pred[test] = ridge_fit_predict(x_train, y[train], x_test, lam)
    return pred


def delta_record(y: np.ndarray, base: np.ndarray, full: np.ndarray) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    n = len(y)
    d_r2 = np.empty(BOOTSTRAPS)
    d_rho = np.empty(BOOTSTRAPS)
    for b in range(BOOTSTRAPS):
        idx = rng.integers(0, n, n)
        d_r2[b] = r2(y[idx], full[idx]) - r2(y[idx], base[idx])
        d_rho[b] = B.pearson(y[idx], full[idx]) - B.pearson(y[idx], base[idx])
    return {
        "delta_r2": {
            "estimate": r2(y, full) - r2(y, base),
            "ci95": interval(d_r2),
            "two_sided_bootstrap_p": sign_p(d_r2),
        },
        "delta_rho": {
            "estimate": float(B.pearson(y, full) - B.pearson(y, base)),
            "ci95": interval(d_rho),
            "two_sided_bootstrap_p": sign_p(d_rho),
        },
    }


def permutation_p(x: np.ndarray, y: np.ndarray, n_perm: int = 10000) -> float:
    rng = np.random.default_rng(SEED)
    observed = abs(B.pearson(x, y))
    count = sum(
        1 for _ in range(n_perm) if abs(B.pearson(rng.permutation(x), y)) >= observed
    )
    return (count + 1) / (n_perm + 1)


def main() -> int:
    qids, texts, p, m = load_rows()
    raw = json.loads(PRIOR_FILE.read_text(encoding="utf-8"))
    priors = raw["priors"]
    judges = sorted(raw["metadata"]["judges"])

    keep = [
        i for i, qid in enumerate(qids)
        if all(j in priors.get(str(qid), {}) for j in judges)
    ]
    if len(keep) != len(qids):
        print(f"dropping {len(qids) - len(keep)} questions without full prior coverage")
    qids = [qids[i] for i in keep]
    texts = [texts[i] for i in keep]
    p, m = p[keep], m[keep]
    prior_matrix = np.asarray(
        [[priors[str(q)][j] for j in judges] for q in qids], dtype=float
    )
    prior_mean = prior_matrix.mean(axis=1)

    blocks = {"q": prior_matrix, "p": p[:, None]}
    preds = {k: nested_oof(texts, blocks, m, k, SEED + 37 * i) for i, k in enumerate(KINDS)}
    model_metrics = {k: metrics(m, v) for k, v in preds.items()}

    # Residualize both sides on question text plus prior, then re-correlate.
    resid_blocks = {"q": prior_matrix, "p": p[:, None]}
    m_hat = nested_oof(texts, resid_blocks, m, "tq", SEED + 901)
    p_hat = nested_oof(texts, resid_blocks, p, "tq", SEED + 902)
    m_res, p_res = m - m_hat, p - p_hat
    residual_rho = float(B.pearson(p_res, m_res))

    # Per-judge variants, so the result does not rest on one provider.
    per_judge = {}
    for j_i, judge in enumerate(judges):
        single = {"q": prior_matrix[:, [j_i]], "p": p[:, None]}
        base = nested_oof(texts, single, m, "tq", SEED + 500 + j_i)
        full = nested_oof(texts, single, m, "tqp", SEED + 600 + j_i)
        per_judge[judge] = {
            "prior_rho_with_M": float(B.pearson(prior_matrix[:, j_i], m)),
            "prior_rho_with_P": float(B.pearson(prior_matrix[:, j_i], p)),
            "r2_text_plus_prior": r2(m, base),
            "r2_text_plus_prior_plus_P": r2(m, full),
            "delta_r2": r2(m, full) - r2(m, base),
        }

    payload = {
        "metadata": {
            "n": len(qids),
            "judges": judges,
            "outer_folds": OUTER_FOLDS,
            "inner_folds": INNER_FOLDS,
            "bootstrap_resamples": BOOTSTRAPS,
            "seed": SEED,
            "blocks": {
                "t": "train-fold English unigram/bigram TF-IDF",
                "q": "elicited human-consensus prior, one column per judge",
                "p": "measured pooled corpus stance",
            },
        },
        "prior_descriptives": {
            "mean_prior_rho_with_M": float(B.pearson(prior_mean, m)),
            "mean_prior_rho_with_P": float(B.pearson(prior_mean, p)),
            "inter_judge_rho": {
                f"{judges[a]}|{judges[b]}": float(
                    B.pearson(prior_matrix[:, a], prior_matrix[:, b])
                )
                for a in range(len(judges))
                for b in range(a + 1, len(judges))
            },
            "prior_mean": float(prior_mean.mean()),
            "prior_sd": float(prior_mean.std()),
        },
        "models": model_metrics,
        "incremental": {
            "P_over_text_plus_prior": delta_record(m, preds["tq"], preds["tqp"]),
            "P_over_text": delta_record(m, preds["t"], preds["tp"]),
            "prior_over_text": delta_record(m, preds["t"], preds["tq"]),
        },
        "residual_after_text_and_prior": {
            "rho": residual_rho,
            "permutation_p": permutation_p(p_res, m_res),
        },
        "per_judge": per_judge,
    }

    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"n = {len(qids)}   judges = {judges}")
    print("\nout-of-fold R^2 by feature set")
    for k in KINDS:
        print(f"  {k:4s} {model_metrics[k]['r2_oof']:.3f}   rho {model_metrics[k]['rho_oof']:.3f}")
    inc = payload["incremental"]
    print("\nincremental value")
    for name, rec in inc.items():
        d = rec["delta_r2"]
        print(
            f"  {name:26s} dR2 = {d['estimate']:+.3f}  "
            f"CI [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]  p = {d['two_sided_bootstrap_p']:.4f}"
        )
    print(
        f"\nresidual rho(P,M) after text+prior = {residual_rho:.3f} "
        f"(perm p = {payload['residual_after_text_and_prior']['permutation_p']:.4f})"
    )
    print("\nprior descriptives:", json.dumps(payload["prior_descriptives"], indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
