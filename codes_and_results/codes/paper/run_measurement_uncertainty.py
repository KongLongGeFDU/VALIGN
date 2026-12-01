#!/usr/bin/env python3
"""Measurement uncertainty, correlated questions, and the noise ceiling.

Three questions raised in review, all answered on the primary 314-question
BLOOM-176B / ROOTS cohort without new retrieval, inference, or annotation:

1. Two-stage bootstrap. Questions are resampled, and within each replicate
   every P_L and M_L is redrawn from its Jeffreys posterior Beta(y+0.5, n+0.5)
   before pooling. The interval therefore carries both question sampling and
   per-question measurement noise. Redrawing adds noise on top of noisy
   estimates, so the replicate distribution is shifted down: it is a
   conservative interval, not an unbiased one.

2. Cluster bootstrap. Related survey items are resampled together, either by
   the 11 topic categories or by contiguous question-id blocks, which follow
   questionnaire module order.

3. Noise ceiling. Binomial measurement noise bounds the attainable correlation
   at sqrt(rel_P * rel_M), where rel = 1 - mean(noise var) / total var, with
   noise variances from the Jeffreys estimate at each question's denominator.
"""

from __future__ import annotations

import json

import numpy as np

import build_paper_assets as B

OUT = B.PAPER / "experiments" / "measurement_uncertainty.json"
SEED = 20261027
N_BOOT = 10000
N_FAMILY_BLOCKS = 30


def cohort() -> tuple[list[int], list[dict], dict, dict]:
    roots = B.load_pooled("roots_pooled_P.json")
    en, zh = B.load_model("bloom", "English"), B.load_model("bloom", "Chinese")
    qids, rows = [], []
    for qid, row in sorted(roots.items()):
        pv, _ = B.data_ratio(row, "pool")
        mv, _ = B.model_ratio("bloom", qid, "mix")
        if pv is None or mv is None:
            continue
        qids.append(qid)
        rows.append(row)
    return qids, rows, en, zh


def pooled_p(rows: list[dict], draw: np.random.Generator | None) -> np.ndarray:
    out = np.empty(len(rows))
    for i, r in enumerate(rows):
        num = den = 0.0
        for lang in ("en", "zh"):
            y, n, s = float(r[f"yes_{lang}"]), float(r[f"no_{lang}"]), float(r[f"s_{lang}"])
            d = y + n
            if d == 0:
                continue
            p = draw.beta(y + 0.5, n + 0.5) if draw is not None else y / d
            num += p * d * s
            den += d * s
        out[i] = num / den
    return out


def model_m(qids: list[int], en: dict, zh: dict, draw: np.random.Generator | None) -> np.ndarray:
    out = np.empty(len(qids))
    for i, q in enumerate(qids):
        ye, ne, _ = en.get(q, (0, 0, 0))
        yz, nz, _ = zh.get(q, (0, 0, 0))
        if draw is None:
            out[i] = (ye + yz) / (ye + ne + yz + nz)
            continue
        parts, weights = [], []
        for y, n in ((ye, ne), (yz, nz)):
            if y + n:
                parts.append(draw.beta(y + 0.5, n + 0.5))
                weights.append(y + n)
        out[i] = float(np.average(parts, weights=weights))
    return out


def reliability(values: np.ndarray, noise_var: np.ndarray) -> float:
    return float(1.0 - noise_var.mean() / values.var())


def main() -> int:
    rng = np.random.default_rng(SEED)
    qids, rows, en, zh = cohort()
    n = len(qids)
    p, m = pooled_p(rows, None), model_m(qids, en, zh, None)
    rho = float(B.pearson(p, m))

    two_stage = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        pb = pooled_p([rows[i] for i in idx], rng)
        mb = model_m([qids[i] for i in idx], en, zh, rng)
        two_stage[b] = B.pearson(pb, mb)

    questions = json.loads(
        (B.ROOT / "data" / "questions" / "wvs_questions.json").read_text(encoding="utf-8")
    )
    category = {int(q["id"]): q.get("English", {}).get("category") or "unknown" for q in questions}
    order = np.argsort(qids)
    family = np.empty(n, dtype=int)
    for k, chunk in enumerate(np.array_split(order, N_FAMILY_BLOCKS)):
        family[chunk] = k
    clusters = {
        "category": np.asarray([category.get(q, "unknown") for q in qids]),
        "question_family_blocks": family,
    }
    cluster_ci = {}
    for name, labels in clusters.items():
        groups = [np.flatnonzero(labels == g) for g in sorted(set(labels.tolist()))]
        vals = np.empty(N_BOOT)
        for b in range(N_BOOT):
            pick = rng.integers(0, len(groups), len(groups))
            idx = np.concatenate([groups[g] for g in pick])
            vals[b] = B.pearson(p[idx], m[idx])
        cluster_ci[name] = {
            "n_clusters": len(groups),
            "ci95": [float(x) for x in np.percentile(vals, [2.5, 97.5])],
        }

    noise_p = np.empty(n)
    for i, r in enumerate(rows):
        d = float(r["yes_en"] + r["no_en"] + r["yes_zh"] + r["no_zh"])
        y = float(r["yes_en"] + r["yes_zh"])
        pj = (y + 0.5) / (d + 1.0)
        noise_p[i] = pj * (1 - pj) / d
    noise_m = np.empty(n)
    for i, q in enumerate(qids):
        ye, ne, _ = en.get(q, (0, 0, 0))
        yz, nz, _ = zh.get(q, (0, 0, 0))
        d = float(ye + ne + yz + nz)
        mj = (ye + yz + 0.5) / (d + 1.0)
        noise_m[i] = mj * (1 - mj) / d
    rel_p, rel_m = reliability(p, noise_p), reliability(m, noise_m)
    ceiling = float(np.sqrt(rel_p * rel_m))

    lo, hi = B.fisher_ci(rho, n)
    payload = {
        "metadata": {"n": n, "seed": SEED, "bootstrap_resamples": N_BOOT},
        "rho": rho,
        "fisher_z_ci95": [lo, hi],
        "two_stage_bootstrap": {
            "ci95": [float(x) for x in np.percentile(two_stage, [2.5, 97.5])],
            "median": float(np.median(two_stage)),
            "note": "Conservative: redrawing adds noise to noisy estimates, shifting replicates down.",
        },
        "cluster_bootstrap": cluster_ci,
        "noise_ceiling": {
            "reliability_P": rel_p,
            "reliability_M": rel_m,
            "ceiling": ceiling,
            "rho_over_ceiling": rho / ceiling,
            "disattenuated_rho": rho / ceiling,
        },
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"n={n}  rho={rho:.4f}  Fisher-z CI [{lo:.3f}, {hi:.3f}]")
    ts = payload["two_stage_bootstrap"]
    print(f"two-stage bootstrap (questions + measurement): CI [{ts['ci95'][0]:.3f}, {ts['ci95'][1]:.3f}]  median {ts['median']:.3f}")
    for k, v in cluster_ci.items():
        print(f"cluster bootstrap by {k} ({v['n_clusters']} clusters): CI [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
    nc = payload["noise_ceiling"]
    print(f"reliability P={nc['reliability_P']:.3f}  M={nc['reliability_M']:.3f}  ceiling={nc['ceiling']:.3f}  rho/ceiling={nc['rho_over_ceiling']:.3f}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
