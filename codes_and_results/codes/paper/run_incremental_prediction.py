#!/usr/bin/env python3
"""Cross-fitted incremental value of corpus stance beyond question text."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from build_paper_assets import RESULTS, ROOT, load_model, load_pooled, pearson
from run_question_prior_baseline import (
    LAMBDAS,
    build_vocab,
    fold_indices,
    r2,
    ridge_fit_predict,
    transform,
)

OUT = RESULTS / "paper" / "experiments"
TABLES = RESULTS / "paper" / "tables"
SEED = 20260714
OUTER_FOLDS = 10
INNER_FOLDS = 5
BOOTSTRAPS = 10_000


def make_features(
    train_texts: list[str],
    test_texts: list[str],
    p_train: np.ndarray,
    p_test: np.ndarray,
    kind: str,
) -> tuple[np.ndarray, np.ndarray]:
    pieces_train, pieces_test = [], []
    if kind in {"text", "text_plus_p"}:
        vocab, idf = build_vocab(train_texts)
        pieces_train.append(transform(train_texts, vocab, idf))
        pieces_test.append(transform(test_texts, vocab, idf))
    if kind in {"p_only", "text_plus_p"}:
        mean = float(p_train.mean())
        std = float(p_train.std())
        if std == 0:
            std = 1.0
        pieces_train.append(((p_train - mean) / std)[:, None])
        pieces_test.append(((p_test - mean) / std)[:, None])
    return np.concatenate(pieces_train, axis=1), np.concatenate(pieces_test, axis=1)


def select_lambda(
    texts: list[str], p: np.ndarray, y: np.ndarray, kind: str, seed: int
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
            p[train],
            p[valid],
            kind,
        )
        for lam in LAMBDAS:
            pred = ridge_fit_predict(x_train, y[train], x_valid, lam)
            scores[lam].append(float(np.mean((pred - y[valid]) ** 2)))
    return min(LAMBDAS, key=lambda lam: float(np.mean(scores[lam])))


def nested_oof(
    texts: list[str], p: np.ndarray, y: np.ndarray, kind: str, seed: int
) -> tuple[np.ndarray, list[float]]:
    folds = fold_indices(len(texts), OUTER_FOLDS, SEED)
    pred = np.zeros(len(texts))
    selected = []
    all_idx = np.arange(len(texts))
    for fold_i, test in enumerate(folds):
        test_set = set(test.tolist())
        train = np.asarray([i for i in all_idx if i not in test_set], dtype=int)
        lam = select_lambda(
            [texts[i] for i in train],
            p[train],
            y[train],
            kind,
            seed + 1000 + fold_i,
        )
        selected.append(lam)
        x_train, x_test = make_features(
            [texts[i] for i in train],
            [texts[i] for i in test],
            p[train],
            p[test],
            kind,
        )
        pred[test] = ridge_fit_predict(x_train, y[train], x_test, lam)
    return pred, selected


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "rho_oof": float(pearson(y, pred)),
        "r2_oof": r2(y, pred),
        "mae_oof": float(np.mean(np.abs(y - pred))),
        "rmse_oof": float(np.sqrt(np.mean((y - pred) ** 2))),
    }


def interval(values: np.ndarray) -> list[float]:
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def sign_p(values: np.ndarray) -> float:
    lower = (np.count_nonzero(values <= 0) + 1) / (len(values) + 1)
    upper = (np.count_nonzero(values >= 0) + 1) / (len(values) + 1)
    return float(min(1.0, 2 * min(lower, upper)))


def paired_bootstrap(
    y: np.ndarray, text_pred: np.ndarray, combined_pred: np.ndarray
) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    n = len(y)
    delta_r2 = np.empty(BOOTSTRAPS)
    delta_mae = np.empty(BOOTSTRAPS)
    delta_rho = np.empty(BOOTSTRAPS)
    for b in range(BOOTSTRAPS):
        idx = rng.integers(0, n, n)
        delta_r2[b] = r2(y[idx], combined_pred[idx]) - r2(y[idx], text_pred[idx])
        delta_mae[b] = (
            np.mean(np.abs(y[idx] - text_pred[idx]))
            - np.mean(np.abs(y[idx] - combined_pred[idx]))
        )
        delta_rho[b] = (
            pearson(y[idx], combined_pred[idx]) - pearson(y[idx], text_pred[idx])
        )
    return {
        "delta_r2_combined_minus_text": {
            "estimate": r2(y, combined_pred) - r2(y, text_pred),
            "ci95": interval(delta_r2),
            "two_sided_bootstrap_p": sign_p(delta_r2),
        },
        "mae_reduction_text_minus_combined": {
            "estimate": float(
                np.mean(np.abs(y - text_pred))
                - np.mean(np.abs(y - combined_pred))
            ),
            "ci95": interval(delta_mae),
            "two_sided_bootstrap_p": sign_p(delta_mae),
        },
        "delta_rho_combined_minus_text": {
            "estimate": float(
                pearson(y, combined_pred) - pearson(y, text_pred)
            ),
            "ci95": interval(delta_rho),
            "two_sided_bootstrap_p": sign_p(delta_rho),
        },
    }


def load_rows() -> tuple[list[int], list[str], np.ndarray, np.ndarray]:
    questions = json.loads(
        (ROOT / "data" / "questions" / "wvs_questions.json").read_text(encoding="utf-8")
    )
    text_by_qid = {
        int(q["id"]): q["English"]["question"]
        for q in questions
        if q.get("English", {}).get("question")
    }
    roots = load_pooled("roots_pooled_P.json")
    en = load_model("bloom", "English")
    zh = load_model("bloom", "Chinese")
    qids, texts, p_values, m_values = [], [], [], []
    for qid, row in sorted(roots.items()):
        den_p = (
            int(row["yes_en"]) + int(row["no_en"])
            + int(row["yes_zh"]) + int(row["no_zh"])
        )
        pe, ne, _ = en.get(qid, (0, 0, 0))
        pz, nz, _ = zh.get(qid, (0, 0, 0))
        den_m = pe + ne + pz + nz
        if (
            den_p < 3 or den_m < 3 or row.get("P_pool") is None
            or qid not in text_by_qid
        ):
            continue
        qids.append(qid)
        texts.append(text_by_qid[qid])
        p_values.append(float(row["P_pool"]))
        m_values.append((pe + pz) / den_m)
    return qids, texts, np.asarray(p_values), np.asarray(m_values)


def main() -> int:
    qids, texts, p, m = load_rows()
    predictions, lambdas = {}, {}
    for offset, kind in enumerate(("text", "p_only", "text_plus_p")):
        predictions[kind], lambdas[kind] = nested_oof(
            texts, p, m, kind, SEED + 100 * offset
        )
    model_metrics = {kind: metrics(m, pred) for kind, pred in predictions.items()}
    result = {
        "metadata": {
            "n": len(qids),
            "cohort": "same BLOOM-176B/ROOTS pooled cohort as the primary result",
            "outer_folds": OUTER_FOLDS,
            "inner_folds": INNER_FOLDS,
            "bootstrap_resamples": BOOTSTRAPS,
            "seed": SEED,
            "question_features": "train-fold English unigram/bigram TF-IDF",
        },
        "models": {
            kind: {
                **model_metrics[kind],
                "selected_lambdas": lambdas[kind],
            }
            for kind in predictions
        },
        "incremental_value": paired_bootstrap(
            m, predictions["text"], predictions["text_plus_p"]
        ),
        "rows": [
            {
                "qid": qid,
                "question": text,
                "P": float(pv),
                "M": float(mv),
                "pred_text": float(predictions["text"][i]),
                "pred_p_only": float(predictions["p_only"][i]),
                "pred_text_plus_p": float(predictions["text_plus_p"][i]),
            }
            for i, (qid, text, pv, mv) in enumerate(zip(qids, texts, p, m))
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    (OUT / "incremental_prediction.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (TABLES / "table_incremental_prediction.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        fields = ["model", "rho_oof", "r2_oof", "mae_oof", "rmse_oof"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for kind, record in model_metrics.items():
            writer.writerow({"model": kind, **record})
    print(json.dumps({
        "n": len(qids),
        "models": model_metrics,
        "incremental_value": result["incremental_value"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
