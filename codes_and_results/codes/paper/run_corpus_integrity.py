#!/usr/bin/env python3
"""Audit partial local-corpus scans and run coverage-corrected sensitivity."""

from __future__ import annotations

import csv
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from build_paper_assets import ROOT, RESULTS, TABLES, load_pooled, model_ratio, pearson

sys.path.insert(0, str(ROOT / "codes" / "retrieval"))
from local_count_sample import LOCAL_CORPORA, list_source_files

OUT = RESULTS / "paper" / "experiments"

CONFIGS = {
    "ours_English": {"corpus": "ours", "lang": "English", "num_shards": 4},
    "slimpajama_English": {"corpus": "slimpajama", "lang": "English", "num_shards": 24},
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def shard_file_count(total_files: int, num_shards: int, shard_id: int) -> int:
    per = math.ceil(total_files / num_shards)
    lo = shard_id * per
    hi = min(total_files, lo + per)
    return max(0, hi - lo)


def audit_partial(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    files = list_source_files(LOCAL_CORPORA[cfg["corpus"]][cfg["lang"]])
    partial_dir = RESULTS / "_partial_counts" / name
    partial_paths = sorted(partial_dir.glob("shard_*.json"))
    parts = [read_json(p) for p in partial_paths]
    completed = sorted(int(p["shard_id"]) for p in parts)
    expected = list(range(cfg["num_shards"]))
    missing = sorted(set(expected) - set(completed))
    completed_files = sum(shard_file_count(len(files), cfg["num_shards"], sid) for sid in completed)

    rates = {}
    for part in parts:
        docs = max(1, int(part["total_docs"]))
        rates[int(part["shard_id"])] = np.asarray(
            [float(v["count"]) / docs for _, v in sorted(part["per_q"].items(), key=lambda kv: int(kv[0]))]
        )
    pairwise = []
    for a, b in combinations(completed, 2):
        pairwise.append({
            "shard_a": a,
            "shard_b": b,
            "rho_rate": float(pearson(rates[a], rates[b])),
        })

    docs_scanned = sum(int(p["total_docs"]) for p in parts)
    coverage_files = completed_files / len(files) if files else 0
    return {
        "name": name,
        "corpus": cfg["corpus"],
        "language": cfg["lang"],
        "total_source_files": len(files),
        "num_shards": cfg["num_shards"],
        "completed_shards": completed,
        "missing_shards": missing,
        "completed_files": completed_files,
        "file_coverage": coverage_files,
        "docs_scanned": docs_scanned,
        "file_coverage_scale": (1 / coverage_files) if coverage_files else None,
        "pairwise_shard_rate_correlations": pairwise,
        "pairwise_rho_min": min((p["rho_rate"] for p in pairwise), default=None),
        "pairwise_rho_median": float(np.median([p["rho_rate"] for p in pairwise])) if pairwise else None,
        "pairwise_rho_max": max((p["rho_rate"] for p in pairwise), default=None),
        "partial_elapsed_seconds": {
            str(p["shard_id"]): float(p.get("elapsed_sec", 0)) for p in parts
        },
    }


def load_n_passages(corpus: str, lang: str) -> dict[int, int]:
    base = RESULTS / "retrieval_judged_v2" / corpus / lang
    out = {}
    for path in base.glob("*.json"):
        row = read_json(path)
        out[int(row["qid"])] = int(row.get("n_passages", len(row.get("judgments", []))))
    return out


def corrected_ours(
    coverage_scale: float,
    corrected_en_counts: dict[int, int] | None = None,
) -> dict[str, Any]:
    ours = load_pooled("ours_pooled_P.json")
    n_en = load_n_passages("ours", "English")
    n_zh = load_n_passages("ours", "Chinese")
    corrected = {}
    for qid, row in ours.items():
        ye, ne = int(row["yes_en"]), int(row["no_en"])
        yz, nz = int(row["yes_zh"]), int(row["no_zh"])
        corrected_m_en = (
            float(corrected_en_counts[qid])
            if corrected_en_counts is not None and qid in corrected_en_counts
            else float(row["m_en"]) * coverage_scale
        )
        se = corrected_m_en / max(1, n_en.get(qid, 0))
        sz = float(row["m_zh"]) / max(1, n_zh.get(qid, 0))
        num = ye * se + yz * sz
        den = (ye + ne) * se + (yz + nz) * sz
        corrected[qid] = {
            **row,
            "m_en_corrected": corrected_m_en,
            "s_en_corrected": se,
            "P_pool_corrected": (num / den) if den > 0 else None,
        }

    models = ["ours-1.6b", "ours-7b", "ours-13b", "bloom"]
    rows = []
    for model in models:
        current_x, current_y, corrected_y = [], [], []
        for qid, row in corrected.items():
            den = int(row["yes_en"]) + int(row["no_en"]) + int(row["yes_zh"]) + int(row["no_zh"])
            m, _ = model_ratio(model, qid, "mix")
            if den < 3 or m is None or row.get("P_pool") is None or row["P_pool_corrected"] is None:
                continue
            current_x.append(float(m))
            current_y.append(float(row["P_pool"]))
            corrected_y.append(float(row["P_pool_corrected"]))
        rows.append({
            "model": model,
            "n": len(current_x),
            "rho_current": float(pearson(current_x, current_y)),
            "rho_coverage_corrected": float(pearson(current_x, corrected_y)),
            "delta": float(pearson(current_x, corrected_y)) - float(pearson(current_x, current_y)),
        })
    return {
        "scale": coverage_scale,
        "method": "exact_repaired_counts" if corrected_en_counts is not None else "file_coverage_scale",
        "rows": rows,
        "corrected_rows": corrected,
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    audits = {name: audit_partial(name, cfg) for name, cfg in CONFIGS.items()}
    ours_scale = float(audits["ours_English"]["file_coverage_scale"])
    repaired_counts_path = RESULTS / "roots_counts_repair" / "ours_English.json"
    repaired_counts = None
    count_diagnostics = None
    if repaired_counts_path.exists():
        repaired = read_json(repaired_counts_path)
        repaired_counts = {int(qid): int(count) for qid, count in repaired["counts"].items()}
        current = read_json(RESULTS / "roots_counts" / "ours_English.json")
        current_counts = {int(qid): int(count) for qid, count in current["counts"].items()}
        qids = sorted(set(repaired_counts) & set(current_counts))
        scaled_old = np.asarray([current_counts[q] * ours_scale for q in qids], dtype=float)
        exact = np.asarray([repaired_counts[q] for q in qids], dtype=float)
        ratios = np.asarray([
            repaired_counts[q] / current_counts[q]
            for q in qids if current_counts[q] > 0
        ], dtype=float)
        count_diagnostics = {
            "rho_exact_vs_scaled_partial": float(pearson(exact, scaled_old)),
            "median_exact_to_partial_ratio": float(np.median(ratios)),
            "ratio_p05": float(np.percentile(ratios, 5)),
            "ratio_p95": float(np.percentile(ratios, 95)),
            "exact_docs_scanned": int(repaired["total_docs_scanned"]),
        }
    sensitivity = corrected_ours(ours_scale, repaired_counts)

    output = {
        "audits": audits,
        "ours_coverage_corrected_sensitivity": {
            "scale": sensitivity["scale"],
            "method": sensitivity["method"],
            "count_diagnostics": count_diagnostics,
            "rows": sensitivity["rows"],
            "warning": (
                "Coverage correction assumes equal/random file partitioning and does not replace a full rescan. "
                "The English stance sample itself still comes from one file."
            ),
        },
    }
    (OUT / "corpus_integrity.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(
        TABLES / "table_corpus_integrity.csv",
        [
            {
                "corpus_language": name,
                "files_total": audit["total_source_files"],
                "files_complete": audit["completed_files"],
                "file_coverage": audit["file_coverage"],
                "docs_scanned": audit["docs_scanned"],
                "completed_shards": ";".join(map(str, audit["completed_shards"])),
                "missing_shards": ";".join(map(str, audit["missing_shards"])),
                "pairwise_rate_rho_median": audit["pairwise_rho_median"],
                "pairwise_rate_rho_min": audit["pairwise_rho_min"],
            }
            for name, audit in audits.items()
        ],
        [
            "corpus_language", "files_total", "files_complete", "file_coverage",
            "docs_scanned", "completed_shards", "missing_shards",
            "pairwise_rate_rho_median", "pairwise_rate_rho_min",
        ],
    )
    write_csv(
        TABLES / "table_ours_coverage_sensitivity.csv",
        sensitivity["rows"],
        ["model", "n", "rho_current", "rho_coverage_corrected", "delta"],
    )

    for name, audit in audits.items():
        print(
            f"{name}: {audit['completed_files']}/{audit['total_source_files']} files "
            f"({audit['file_coverage']:.1%}), missing shards={audit['missing_shards']}"
        )
        if audit["pairwise_rho_median"] is not None:
            print(
                f"  shard rate rho median={audit['pairwise_rho_median']:.4f}, "
                f"min={audit['pairwise_rho_min']:.4f}"
            )
    print(f"Ours-English coverage sensitivity: {sensitivity['method']} (fallback x{ours_scale:.2f})")
    if count_diagnostics:
        print(
            f"  exact-vs-scaled count rho={count_diagnostics['rho_exact_vs_scaled_partial']:.6f}; "
            f"per-q ratio median={count_diagnostics['median_exact_to_partial_ratio']:.3f} "
            f"p05-p95=[{count_diagnostics['ratio_p05']:.3f},{count_diagnostics['ratio_p95']:.3f}]"
        )
    for row in sensitivity["rows"]:
        print(
            f"  {row['model']:10s} current={row['rho_current']:.4f} "
            f"corrected={row['rho_coverage_corrected']:.4f} delta={row['delta']:+.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
