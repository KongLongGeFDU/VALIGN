#!/usr/bin/env python3
"""
Correlate model-output stance ratio M against data-side ratios P (en / zh / pooled).

Data side (ROOTS):  results/pooled_P/roots_pooled_P.json   (from compute_pooled_P.py)
Model side:         results/inference_judged/{model}-{English,Chinese}.json
                    each: [{id, P(=#yes), N(=#no), U(=#unmentioned)}, ...]

Per model:
  M_en(q)  = Pe/(Pe+Ne)              from the English-prompt samples
  M_zh(q)  = Pz/(Pz+Nz)              from the Chinese-prompt samples
  M_mix(q) = (Pe+Pz)/(Pe+Ne+Pz+Nz)  pooled across both prompt languages

We report Pearson rho(M_mix, P_en|P_zh|P_pool) over the questions where both
sides have enough stance evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BLOOM = ["bloom-560m", "bloom-1b1", "bloom-1b7", "bloom-3b", "bloom-7b1", "bloom"]


def pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / (sxx * syy) ** 0.5


def load_model_ratio(path: Path) -> dict[int, tuple[int, int]]:
    """qid -> (yes, no) from a judged inference file."""
    out: dict[int, tuple[int, int]] = {}
    for r in json.loads(path.read_text(encoding="utf-8")):
        out[int(r["id"])] = (int(r.get("P", 0)), int(r.get("N", 0)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooled", default="../../results/pooled_P/roots_pooled_P.json")
    ap.add_argument("--infer-dir", default="../../results/inference_judged")
    ap.add_argument("--models", nargs="*", default=BLOOM)
    ap.add_argument("--min-denom", type=int, default=3)
    ap.add_argument("--min-model-samples", type=int, default=3)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    rows = json.loads((here / args.pooled).read_text(encoding="utf-8"))["rows"]
    infer = (here / args.infer_dir).resolve()

    # usable data-side P per qid
    P_en = {int(q): r["P_en"] for q, r in rows.items()}
    P_zh = {int(q): r["P_zh"] for q, r in rows.items()}
    P_pool = {int(q): r["P_pool"] for q, r in rows.items()}
    denom_pool = {int(q): (r["yes_en"] + r["no_en"] + r["yes_zh"] + r["no_zh"]) for q, r in rows.items()}

    print(f"{'model':<10} {'N':>4}  {'rho(M,P_en)':>12} {'rho(M,P_zh)':>12} {'rho(M,P_pool)':>14}")
    print("-" * 58)
    summary = {}
    for m in args.models:
        en = load_model_ratio(infer / f"{m}-English.json")
        zh = load_model_ratio(infer / f"{m}-Chinese.json")
        # build aligned vectors for each target, filtered by usability
        def collect(P_target: dict[int, Any]) -> tuple[list[float], list[float]]:
            xs, ys = [], []
            for q in P_target:
                pv = P_target[q]
                if pv is None or denom_pool.get(q, 0) < args.min_denom:
                    continue
                pe, ne = en.get(q, (0, 0))
                pz, nz = zh.get(q, (0, 0))
                myes, mno = pe + pz, ne + nz
                if (myes + mno) < args.min_model_samples:
                    continue
                xs.append(myes / (myes + mno))
                ys.append(pv)
            return xs, ys

        xe, ye = collect(P_en)
        xz, yz = collect(P_zh)
        xp, yp = collect(P_pool)
        re = pearson(xe, ye)
        rz = pearson(xz, yz)
        rp = pearson(xp, yp)
        n = len(xp)
        summary[m] = {"n": n, "rho_M_Pen": re, "rho_M_Pzh": rz, "rho_M_Ppool": rp}
        fmt = lambda v: f"{v:.4f}" if v is not None else "  n/a"
        print(f"{m:<10} {n:>4}  {fmt(re):>12} {fmt(rz):>12} {fmt(rp):>14}")

    out = (here / "../../results/pooled_P/correlations_roots.json").resolve()
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
