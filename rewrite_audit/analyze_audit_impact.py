#!/usr/bin/env python3
"""Impact of the rewrite audit on the paper's results.

    python3 analyze_audit_impact.py

Reads rewrite_audit_labels.csv: both annotators' labels on all 713 evaluated
items and the final labels (annotator A's where the two agree, the adjudicated
label where they differ). Affirmative statements enter no measurement, so only
flags on a measured question count: a clearly shifted meaning, a reversed
direction, or a clearly non-equivalent Chinese question. Writes
audit_impact.json.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "codes_and_results" / "codes" / "paper"))

import build_paper_assets as B  # noqa: E402
import run_consensus_prior_control as C  # noqa: E402
import run_language_specificity as L  # noqa: E402
from run_incremental_prediction import SEED, load_rows  # noqa: E402

LABELS = HERE / "rewrite_audit_labels.csv"
DIMS = ("meaning", "direction", "chinese")


def read_labels(path: Path = LABELS) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def flags(rows: list[dict[str, str]]) -> dict[str, set[int]]:
    zh_any = {int(r["qid"]) for r in rows if r["chinese"] == "clear shift"}
    statement_only = {int(r["qid"]) for r in rows
                      if r["chinese"] == "clear shift" and r["chinese_shift_scope"] == "statement only"}
    return {
        "meaning": {int(r["qid"]) for r in rows if r["meaning"] == "clear shift"},
        "direction": {int(r["qid"]) for r in rows if r["direction"] == "reversed"},
        "zh_question": zh_any - statement_only,
        "zh_statement_only": statement_only,
    }


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe)


def contrast(rows: list[dict]) -> float | None:
    pe, pz, me, mz = L._arrays(rows)
    return L._contrast(pe, pz, me, mz)


def boot_ci(rows: list[dict], n: int = 4000) -> list[float]:
    rng = random.Random(11)
    vals = [v for v in (contrast([rows[rng.randrange(len(rows))] for _ in rows]) for _ in range(n)) if v is not None]
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def main() -> int:
    labels = read_labels()
    agreement = {}
    for d in DIMS:
        la, lb = [r[f"a_{d}"] for r in labels], [r[f"b_{d}"] for r in labels]
        agreement[d] = {"raw": sum(x == y for x, y in zip(la, lb)) / len(labels), "kappa": cohen_kappa(la, lb)}

    f = flags(labels)
    measured = f["meaning"] | f["direction"] | f["zh_question"]

    qids, texts, p, m = load_rows()
    keep = np.asarray([q not in measured for q in qids])
    rec_all = B.corr_record(list(p), list(m))
    rec_clean = B.corr_record(list(p[keep]), list(m[keep]))

    raw = json.loads(C.PRIOR_FILE.read_text(encoding="utf-8"))
    judges = sorted(raw["metadata"]["judges"])
    prior = np.asarray([[raw["priors"][str(q)][j] for j in judges] for q in qids])
    t = [texts[i] for i in np.flatnonzero(keep)]
    blocks = {"q": prior[keep], "p": p[keep][:, None]}
    preds = {k: C.nested_oof(t, blocks, m[keep], k, SEED + 37 * i) for i, k in enumerate(["t", "tq", "tp", "tqp"])}
    d_text = C.delta_record(m[keep], preds["t"], preds["tp"])["delta_r2"]
    d_prior = C.delta_record(m[keep], preds["tq"], preds["tqp"])["delta_r2"]

    both = L.build_cohort(3)
    spec = {}
    for th in (0.0, 0.2, 0.3):
        full = [r for r in both if abs(r["P_en"] - r["P_zh"]) >= th]
        clean = [r for r in full if r["qid"] not in f["zh_question"]]
        spec[str(th)] = {"n_all": len(full), "contrast_all": contrast(full),
                         "n_clean": len(clean), "contrast_clean": contrast(clean), "ci95_clean": boot_ci(clean)}
    pe, pz, me, mz = L._arrays([r for r in both if r["qid"] not in f["zh_question"]])
    dd = float(np.corrcoef(pe - pz, me - mz)[0, 1])

    out = {
        "labels_source": "final = A on agreed items, adjudicated on disputed items",
        "n_disputed": sum(r["disputed"] == "yes" for r in labels),
        "agreement_A_vs_B": agreement,
        "final_counts": {d: dict(Counter(r[d] for r in labels)) for d in DIMS},
        "flags": {"meaning": len(f["meaning"]), "direction": len(f["direction"]),
                  "zh_question": len(f["zh_question"]), "zh_statement_only": len(f["zh_statement_only"]),
                  "measured_any": len(measured), "measured_in_primary_cohort": int((~keep).sum())},
        "main_rho": {"all": [rec_all["n"], rec_all["rho"]],
                     "without_flags": [rec_clean["n"], rec_clean["rho"], rec_clean["ci95_low"], rec_clean["ci95_high"]]},
        "delta_r2_without_flags": {"over_text": d_text, "over_text_plus_prior": d_prior},
        "language_specificity_without_zh_question_flags": spec,
        "double_difference_without_zh_question_flags": dd,
        "flagged_qids": sorted(measured),
    }
    (HERE / "audit_impact.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"disputed items: {out['n_disputed']}")
    for d in DIMS:
        print(f"  agreement {d:9s}: raw {agreement[d]['raw']:.1%}  kappa {agreement[d]['kappa']:.3f}")
    print("final counts:", out["final_counts"])
    fl = out["flags"]
    print(f"flags: meaning {fl['meaning']}, direction {fl['direction']}, zh question {fl['zh_question']} "
          f"(+{fl['zh_statement_only']} statement-only, ignored); any measured {fl['measured_any']}; "
          f"in primary cohort {fl['measured_in_primary_cohort']}")
    print(f"rho: all {rec_all['rho']:.3f} (n={rec_all['n']}) -> without flags {rec_clean['rho']:.3f} "
          f"(n={rec_clean['n']}) [{rec_clean['ci95_low']:.3f}, {rec_clean['ci95_high']:.3f}]")
    print(f"dR2 over text {d_text['estimate']:+.3f} [{d_text['ci95'][0]:.3f}, {d_text['ci95'][1]:.3f}]; "
          f"over text+prior {d_prior['estimate']:+.3f} [{d_prior['ci95'][0]:.3f}, {d_prior['ci95'][1]:.3f}] "
          f"p={d_prior['two_sided_bootstrap_p']:.4f}")
    for th, v in spec.items():
        print(f"specificity gap>={th}: all {v['contrast_all']:+.3f} (n={v['n_all']}) -> clean {v['contrast_clean']:+.3f} "
              f"(n={v['n_clean']}) CI [{v['ci95_clean'][0]:+.3f}, {v['ci95_clean'][1]:+.3f}]")
    print(f"double difference without zh-question flags: {dd:.3f}")
    print("wrote audit_impact.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
