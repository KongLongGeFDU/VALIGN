#!/usr/bin/env python3
"""Stress test: how far could judge false negatives move the P-M association?

The uniform human audit finds Gemini misses relevant passages at a rate of 13
per 240 judged candidates (5.42%), and those misses lean yes at 9:3. For every
primary-cohort question and language we add back that share of the judged but
rejected candidates as stance-bearing passages, split yes:no at a chosen ratio,
recompute P, and re-correlate with model behavior.

The baseline and every injected variant use the same pooling estimator, so the
reported change is attributable to the injection alone. Both the paper's
evidence-weighted estimator and unweighted pooling are reported.

Adding misses uniformly is pessimistic: it assumes every question loses the
same yes-heavy evidence. The audit itself shows recall of 2/11 for yes and 1/4
for no, i.e. misses roughly in proportion to the base rate rather than tilted
toward one direction.
"""

from __future__ import annotations

import json

import numpy as np

import build_paper_assets as B

OUT = B.PAPER / "experiments" / "fn_injection_sensitivity.json"
EMPIRICAL_RATE = 13 / 240
RATES = [0.03, EMPIRICAL_RATE, 0.08]
YES_SHARES = [9 / 12, 0.818, 0.857, 0.900]


def cohort() -> tuple[list[dict], np.ndarray]:
    roots = B.load_pooled("roots_pooled_P.json")
    rows, m = [], []
    for qid, row in sorted(roots.items()):
        pv, _ = B.data_ratio(row, "pool")
        mv, _ = B.model_ratio("bloom", qid, "mix")
        if pv is None or mv is None:
            continue
        rows.append(row)
        m.append(mv)
    return rows, np.asarray(m, dtype=float)


def pooled(row: dict, rate: float, yes_share: float, weighted: bool) -> float:
    num = den = 0.0
    for lang in ("en", "zh"):
        y, n = float(row[f"yes_{lang}"]), float(row[f"no_{lang}"])
        s = float(row[f"s_{lang}"])
        judged = float(row[f"m_{lang}"]) / s if s else 0.0
        rejected = max(0.0, judged - float(row[f"n_rel_{lang}"]))
        y += rate * rejected * yes_share
        n += rate * rejected * (1.0 - yes_share)
        w = s if weighted else 1.0
        num += y * w
        den += (y + n) * w
    return num / den if den else float("nan")


def rho(rows: list[dict], m: np.ndarray, rate: float, yes_share: float, weighted: bool) -> float:
    p = np.asarray([pooled(r, rate, yes_share, weighted) for r in rows])
    return float(B.pearson(p, m))


def main() -> int:
    rows, m = cohort()
    payload: dict = {
        "metadata": {
            "n": len(rows),
            "empirical_fn_rate": EMPIRICAL_RATE,
            "note": "Baseline and injected variants share one estimator per column.",
        },
        "results": {},
    }
    for label, weighted in (("weighted", True), ("unweighted", False)):
        base = rho(rows, m, 0.0, 0.75, weighted)
        cells = {
            f"rate={r:.4f}|yes_share={ys:.3f}": rho(rows, m, r, ys, weighted)
            for r in RATES
            for ys in YES_SHARES
        }
        payload["results"][label] = {"baseline": base, "injected": cells}

    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for label, res in payload["results"].items():
        print(f"[{label}] baseline rho = {res['baseline']:.4f}")
        for key, val in res["injected"].items():
            print(f"    {key:32s} rho = {val:.4f}  (change {val - res['baseline']:+.4f})")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
