#!/usr/bin/env python3
"""Diagnose heterogeneous Pile correlations and the Pythia-70M outlier."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from build_paper_assets import RESULTS, corr_record

OUT = RESULTS / "paper" / "experiments"
TABLES = RESULTS / "paper" / "tables"
SEED = 20260721
BOOTSTRAPS = 10_000

MODELS = [
    ("pythia-14m", 0.014, "Pythia"),
    ("pythia-31m", 0.031, "Pythia"),
    ("pythia-70m", 0.070, "Pythia"),
    ("pythia-160m", 0.160, "Pythia"),
    ("pythia-410m", 0.410, "Pythia"),
    ("pythia-1.4b", 1.4, "Pythia"),
    ("pythia-2.8b", 2.8, "Pythia"),
    ("pythia-6.9b", 6.9, "Pythia"),
    ("pythia-12b", 12.0, "Pythia"),
    ("gpt-neo125m", 0.125, "GPT"),
    ("gpt-neo-1.3B", 1.3, "GPT"),
    ("gpt-neo-2.7B", 2.7, "GPT"),
    ("gpt-j-6b", 6.0, "GPT"),
    ("gpt-neox20b", 20.0, "GPT"),
]


def load_model(model: str) -> dict[int, dict[str, int]]:
    path = RESULTS / "inference_judged" / f"{model}-English.json"
    return {
        int(row["id"]): {
            "yes": int(row.get("P", 0)),
            "no": int(row.get("N", 0)),
            "unmentioned": int(row.get("U", 0)),
        }
        for row in json.loads(path.read_text(encoding="utf-8"))
    }


def paired(model: dict[int, dict[str, int]], pile: dict[int, dict[str, Any]], threshold: int = 3):
    qids, m_values, p_values, denominators = [], [], [], []
    for qid, record in sorted(pile.items()):
        response = model.get(qid, {"yes": 0, "no": 0, "unmentioned": 0})
        denom = response["yes"] + response["no"]
        if (
            record.get("P_en") is None
            or int(record.get("denom", 0)) < 3
            or denom < threshold
        ):
            continue
        qids.append(qid)
        m_values.append(response["yes"] / denom)
        p_values.append(float(record["P_en"]))
        denominators.append(denom)
    return qids, np.asarray(m_values), np.asarray(p_values), np.asarray(denominators)


def model_record(
    model_name: str, size_b: float, family: str, pile: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    model = load_model(model_name)
    qids, m, p, den = paired(model, pile)
    totals = {
        key: sum(row[key] for row in model.values())
        for key in ("yes", "no", "unmentioned")
    }
    total = sum(totals.values())
    stance_total = totals["yes"] + totals["no"]
    rec = corr_record(m.tolist(), p.tolist())
    return {
        "model": model_name,
        "family": family,
        "params_b": size_b,
        "n": len(qids),
        "rho": rec["rho"],
        "ci95_low": rec["ci95_low"],
        "ci95_high": rec["ci95_high"],
        "p_value": rec["p_value"],
        "model_stance_response_rate": stance_total / total,
        "global_yes_rate_among_stance": totals["yes"] / stance_total,
        "mean_question_yes_ratio": float(m.mean()),
        "std_question_yes_ratio": float(m.std()),
        "median_stance_samples_per_question": float(np.median(den)),
        "total_yes": totals["yes"],
        "total_no": totals["no"],
        "total_unmentioned": totals["unmentioned"],
    }


def threshold_sweep(pile: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    model = load_model("pythia-70m")
    rows = []
    for threshold in (3, 5, 10, 20):
        _, m, p, _ = paired(model, pile, threshold)
        rec = corr_record(m.tolist(), p.tolist())
        rows.append({"min_model_stance_samples": threshold, **rec})
    return rows


def paired_difference(pile: dict[int, dict[str, Any]]) -> dict[str, Any]:
    low, high = load_model("pythia-70m"), load_model("pythia-12b")
    qids, p_values, low_values, high_values = [], [], [], []
    for qid, record in sorted(pile.items()):
        lo = low.get(qid, {"yes": 0, "no": 0})
        hi = high.get(qid, {"yes": 0, "no": 0})
        dlo, dhi = lo["yes"] + lo["no"], hi["yes"] + hi["no"]
        if (
            record.get("P_en") is None or int(record.get("denom", 0)) < 3
            or dlo < 3 or dhi < 3
        ):
            continue
        qids.append(qid)
        p_values.append(float(record["P_en"]))
        low_values.append(lo["yes"] / dlo)
        high_values.append(hi["yes"] / dhi)
    p = np.asarray(p_values)
    low_m, high_m = np.asarray(low_values), np.asarray(high_values)
    estimate = float(np.corrcoef(high_m, p)[0, 1] - np.corrcoef(low_m, p)[0, 1])
    rng = np.random.default_rng(SEED)
    deltas = np.empty(BOOTSTRAPS)
    for b in range(BOOTSTRAPS):
        idx = rng.integers(0, len(qids), len(qids))
        deltas[b] = (
            np.corrcoef(high_m[idx], p[idx])[0, 1]
            - np.corrcoef(low_m[idx], p[idx])[0, 1]
        )
    lower = (np.count_nonzero(deltas <= 0) + 1) / (BOOTSTRAPS + 1)
    upper = (np.count_nonzero(deltas >= 0) + 1) / (BOOTSTRAPS + 1)
    return {
        "comparison": "Pythia-12B minus Pythia-70M correlation",
        "n_common_questions": len(qids),
        "estimate": estimate,
        "ci95": [float(x) for x in np.percentile(deltas, [2.5, 97.5])],
        "two_sided_bootstrap_p": float(min(1.0, 2 * min(lower, upper))),
    }


def main() -> int:
    pile_raw = json.loads(
        (RESULTS / "pooled_P" / "pile_P.json").read_text(encoding="utf-8")
    )["rows"]
    pile = {int(qid): row for qid, row in pile_raw.items()}
    records = [model_record(*spec, pile) for spec in MODELS]
    pythia = [row for row in records if row["family"] == "Pythia"]
    log_size = np.log10([row["params_b"] for row in pythia])
    rho = np.asarray([row["rho"] for row in pythia])
    stance_rate = np.asarray([row["model_stance_response_rate"] for row in pythia])
    payload = {
        "interpretation": (
            "Pile evidence is heterogeneous. Pythia-70M is a genuine near-zero "
            "boundary case rather than a denominator-threshold artifact."
        ),
        "models": records,
        "pythia_descriptive_trends": {
            "pearson_log_params_vs_rho": float(np.corrcoef(log_size, rho)[0, 1]),
            "pearson_stance_response_rate_vs_rho": float(
                np.corrcoef(stance_rate, rho)[0, 1]
            ),
        },
        "pythia70m_threshold_sweep": threshold_sweep(pile),
        "paired_12b_vs_70m": paired_difference(pile),
        "retrieval_boundary": (
            "Pile uses infini-gram top-100 retrieval rather than local full "
            "counts plus reservoir sampling, so it is supporting evidence."
        ),
        "seed": SEED,
        "bootstrap_resamples": BOOTSTRAPS,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    (OUT / "pile_boundary_analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (TABLES / "table_pile_boundary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        fields = [
            "model", "family", "params_b", "n", "rho", "ci95_low",
            "ci95_high", "p_value", "model_stance_response_rate",
            "global_yes_rate_among_stance", "std_question_yes_ratio",
            "median_stance_samples_per_question",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({key: row[key] for key in fields})
    p70 = next(row for row in records if row["model"] == "pythia-70m")
    print(json.dumps({
        "pythia70m": p70,
        "threshold_sweep": payload["pythia70m_threshold_sweep"],
        "paired_12b_vs_70m": payload["paired_12b_vs_70m"],
        "trends": payload["pythia_descriptive_trends"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
