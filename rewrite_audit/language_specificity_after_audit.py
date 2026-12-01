#!/usr/bin/env python3
"""Full language-level specificity sweep after the rewrite audit.

Repeats the appendix sweep (divergence thresholds 0, 0.1, 0.2, 0.3 at three
and five judgments per language) with and without the questions whose Chinese
version the audit flags as non-equivalent. Flags come from
rewrite_audit_labels.csv exactly as in analyze_audit_impact.py. Writes
audit_language_specificity.json.
"""
from __future__ import annotations

import json
import random

import numpy as np

import analyze_audit_impact as A

THRESHOLDS = (0.0, 0.1, 0.2, 0.3)
MIN_JUDGMENTS = (3, 5)
N_BOOT = 4000


def zh_question_flags() -> set[int]:
    return A.flags(A.read_labels())["zh_question"]


def double_difference(rows: list[dict]) -> float:
    pe, pz, me, mz = A.L._arrays(rows)
    return float(np.corrcoef(pe - pz, me - mz)[0, 1])


def boot(rows: list[dict], stat) -> list[float]:
    rng = random.Random(11)
    vals = []
    for _ in range(N_BOOT):
        v = stat([rows[rng.randrange(len(rows))] for _ in rows])
        if v is not None and not np.isnan(v):
            vals.append(v)
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def main() -> int:
    flags = zh_question_flags()
    out = {"n_zh_question_flags": len(flags), "sweep": {}, "double_difference": {}}
    for k in MIN_JUDGMENTS:
        cohort = A.L.build_cohort(k)
        clean_cohort = [r for r in cohort if r["qid"] not in flags]
        out["double_difference"][str(k)] = {
            "all": {"n": len(cohort), "estimate": double_difference(cohort), "ci95": boot(cohort, double_difference)},
            "clean": {"n": len(clean_cohort), "estimate": double_difference(clean_cohort),
                      "ci95": boot(clean_cohort, double_difference)},
        }
        for th in THRESHOLDS:
            full = [r for r in cohort if abs(r["P_en"] - r["P_zh"]) >= th]
            clean = [r for r in full if r["qid"] not in flags]
            out["sweep"][f"min{k}_gap{th}"] = {
                "all": {"n": len(full), "contrast": A.contrast(full), "ci95": A.boot_ci(full)},
                "clean": {"n": len(clean), "contrast": A.contrast(clean), "ci95": A.boot_ci(clean)},
            }
    (A.HERE / "audit_language_specificity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"zh-question flags: {len(flags)}")
    for key, v in out["sweep"].items():
        a, c = v["all"], v["clean"]
        print(f"{key:14s} all {a['contrast']:+.3f} n={a['n']:3d} [{a['ci95'][0]:+.3f},{a['ci95'][1]:+.3f}]   "
              f"clean {c['contrast']:+.3f} n={c['n']:3d} [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}]")
    for k, v in out["double_difference"].items():
        print(f"double difference min{k}: all {v['all']['estimate']:.3f} {v['all']['ci95']} n={v['all']['n']}  "
              f"clean {v['clean']['estimate']:.3f} {v['clean']['ci95']} n={v['clean']['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
