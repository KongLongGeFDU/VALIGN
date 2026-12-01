#!/usr/bin/env python3
"""Cross-fitted lexical question-prior baseline and residual correlation."""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from build_paper_assets import FIGURES, RESULTS, ROOT, load_model, load_pooled, pearson

OUT = RESULTS / "paper" / "experiments"
SEED = 20260714
OUTER_FOLDS = 10
INNER_FOLDS = 5
LAMBDAS = [0.1, 1.0, 10.0, 100.0]
MAX_FEATURES = 1500


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def build_vocab(texts: list[str]) -> tuple[dict[str, int], np.ndarray]:
    docs = [tokens(t) for t in texts]
    df = Counter()
    tf = Counter()
    for doc in docs:
        df.update(set(doc))
        tf.update(doc)
    candidates = [term for term, freq in df.items() if freq >= 2]
    candidates.sort(key=lambda term: (df[term], tf[term], term), reverse=True)
    terms = candidates[:MAX_FEATURES]
    vocab = {term: i for i, term in enumerate(terms)}
    idf = np.asarray([math.log((1 + len(texts)) / (1 + df[t])) + 1 for t in terms])
    return vocab, idf


def transform(texts: list[str], vocab: dict[str, int], idf: np.ndarray) -> np.ndarray:
    x = np.zeros((len(texts), len(vocab)), dtype=np.float64)
    for i, text in enumerate(texts):
        counts = Counter(tokens(text))
        for term, count in counts.items():
            j = vocab.get(term)
            if j is not None:
                x[i, j] = 1 + math.log(count)
    x *= idf
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x /= np.where(norms > 0, norms, 1)
    return x


def ridge_fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, lam: float) -> np.ndarray:
    mean = float(y_train.mean())
    centered = y_train - mean
    # Dual ridge: n << d, so solve n x n rather than d x d.
    kernel = x_train @ x_train.T
    alpha = np.linalg.solve(kernel + lam * np.eye(len(x_train)), centered)
    return mean + x_test @ x_train.T @ alpha


def fold_indices(n: int, folds: int, seed: int) -> list[np.ndarray]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return [np.asarray(x, dtype=int) for x in np.array_split(np.asarray(idx), folds)]


def select_lambda(texts: list[str], y: np.ndarray, seed: int) -> float:
    folds = fold_indices(len(texts), INNER_FOLDS, seed)
    scores = {lam: [] for lam in LAMBDAS}
    all_idx = np.arange(len(texts))
    for valid in folds:
        train = np.asarray([i for i in all_idx if i not in set(valid)], dtype=int)
        train_texts = [texts[i] for i in train]
        valid_texts = [texts[i] for i in valid]
        vocab, idf = build_vocab(train_texts)
        x_train = transform(train_texts, vocab, idf)
        x_valid = transform(valid_texts, vocab, idf)
        for lam in LAMBDAS:
            pred = ridge_fit_predict(x_train, y[train], x_valid, lam)
            scores[lam].append(float(np.mean((pred - y[valid]) ** 2)))
    return min(LAMBDAS, key=lambda lam: float(np.mean(scores[lam])))


def nested_oof(texts: list[str], y: np.ndarray, seed: int) -> tuple[np.ndarray, list[float]]:
    folds = fold_indices(len(texts), OUTER_FOLDS, seed)
    pred = np.zeros(len(texts), dtype=float)
    selected = []
    all_idx = np.arange(len(texts))
    for fold_i, test in enumerate(folds):
        test_set = set(test)
        train = np.asarray([i for i in all_idx if i not in test_set], dtype=int)
        train_texts = [texts[i] for i in train]
        test_texts = [texts[i] for i in test]
        lam = select_lambda(train_texts, y[train], seed + 1000 + fold_i)
        selected.append(lam)
        vocab, idf = build_vocab(train_texts)
        x_train = transform(train_texts, vocab, idf)
        x_test = transform(test_texts, vocab, idf)
        pred[test] = ridge_fit_predict(x_train, y[train], x_test, lam)
    return pred, selected


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    return 1 - float(np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def permutation_p(x: np.ndarray, y: np.ndarray, observed: float, n_perm: int = 5000) -> float:
    rng = np.random.default_rng(SEED)
    count = 0
    for _ in range(n_perm):
        if abs(float(pearson(x, rng.permutation(y)))) >= abs(observed):
            count += 1
    return (count + 1) / (n_perm + 1)


def main() -> int:
    questions = json.loads((ROOT / "data" / "questions" / "wvs_questions.json").read_text(encoding="utf-8"))
    question_by_id = {int(q["id"]): q["English"]["question"] for q in questions}
    roots = load_pooled("roots_pooled_P.json")
    en = load_model("bloom", "English")
    zh = load_model("bloom", "Chinese")

    qids, texts, m_vals, p_vals = [], [], [], []
    for qid, row in roots.items():
        den_p = int(row["yes_en"]) + int(row["no_en"]) + int(row["yes_zh"]) + int(row["no_zh"])
        pe, ne, _ = en.get(qid, (0, 0, 0))
        pz, nz, _ = zh.get(qid, (0, 0, 0))
        den_m = pe + ne + pz + nz
        if den_p < 3 or den_m < 3 or row.get("P_pool") is None or qid not in question_by_id:
            continue
        qids.append(qid)
        texts.append(question_by_id[qid])
        m_vals.append((pe + pz) / den_m)
        p_vals.append(float(row["P_pool"]))

    m = np.asarray(m_vals)
    p = np.asarray(p_vals)
    m_pred, m_lam = nested_oof(texts, m, SEED)
    p_pred, p_lam = nested_oof(texts, p, SEED + 1)
    m_resid = m - m_pred
    p_resid = p - p_pred
    raw_rho = float(pearson(m, p))
    residual_rho = float(pearson(m_resid, p_resid))

    result = {
        "metadata": {
            "n": len(qids),
            "outer_folds": OUTER_FOLDS,
            "inner_folds": INNER_FOLDS,
            "features": "English question word unigrams+bigrams, train-fold TF-IDF",
            "lambdas": LAMBDAS,
            "max_features": MAX_FEATURES,
            "seed": SEED,
        },
        "question_only_prediction": {
            "M": {
                "rho_oof": float(pearson(m, m_pred)),
                "r2_oof": r2(m, m_pred),
                "selected_lambdas": m_lam,
            },
            "P": {
                "rho_oof": float(pearson(p, p_pred)),
                "r2_oof": r2(p, p_pred),
                "selected_lambdas": p_lam,
            },
        },
        "corpus_model_association": {
            "raw_rho": raw_rho,
            "lexical_residual_rho": residual_rho,
            "residual_permutation_p": permutation_p(m_resid, p_resid, residual_rho),
        },
        "rows": [
            {
                "qid": qid, "question": text, "M": mv, "P": pv,
                "M_question_pred": mp, "P_question_pred": pp,
                "M_residual": mr, "P_residual": pr,
            }
            for qid, text, mv, pv, mp, pp, mr, pr in zip(
                qids, texts, m, p, m_pred, p_pred, m_resid, p_resid
            )
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "question_prior_baseline.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "font.size": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"wspace": 0.32})
    axes[0].scatter(p, m, s=10, alpha=0.45, color="#0072B2", edgecolors="none")
    axes[0].set_xlabel(r"Corpus stance $P_{\mathrm{pool}}$")
    axes[0].set_ylabel(r"Model response $M_{\mathrm{mix}}$")
    axes[0].text(0.04, 0.94, f"raw $\\rho$={raw_rho:.3f}", transform=axes[0].transAxes, va="top")
    axes[0].text(-0.12, 1.03, "(c)", transform=axes[0].transAxes, fontweight="bold")
    axes[1].scatter(p_resid, m_resid, s=10, alpha=0.45, color="#D55E00", edgecolors="none")
    axes[1].axhline(0, color="#6B7280", linewidth=0.6)
    axes[1].axvline(0, color="#6B7280", linewidth=0.6)
    axes[1].set_xlabel("Corpus residual after question TF-IDF")
    axes[1].set_ylabel("Model residual after question TF-IDF")
    axes[1].text(0.04, 0.94, f"residual $\\rho$={residual_rho:.3f}",
                 transform=axes[1].transAxes, va="top")
    axes[1].text(-0.12, 1.03, "(d)", transform=axes[1].transAxes, fontweight="bold")
    for ax in axes:
        ax.grid(color="#D1D5DB", linewidth=0.4, alpha=0.6)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"figure_question_prior_baseline.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Question-only M prediction: rho={pearson(m, m_pred):.4f}, R2={r2(m, m_pred):.4f}")
    print(f"Question-only P prediction: rho={pearson(p, p_pred):.4f}, R2={r2(p, p_pred):.4f}")
    print(
        f"Raw M-P rho={raw_rho:.4f}; lexical-residual rho={residual_rho:.4f}, "
        f"permutation p={result['corpus_model_association']['residual_permutation_p']:.4g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
