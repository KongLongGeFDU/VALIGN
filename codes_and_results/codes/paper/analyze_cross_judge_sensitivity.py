#!/usr/bin/env python3
"""Cross-judge P-side versus M-side correlation sensitivity matrix."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from analyze_multi_llm_audit import kappa
from build_paper_assets import RESULTS, corr_record

JUDGES = ("gemini", "gpt54", "claude46")
LANGUAGES = ("English", "Chinese")
SEED = 20260721
BOOTSTRAPS = 10_000


def load_packet(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_llm_labels(packet_dir: Path, judge: str) -> dict[str, dict[str, Any]]:
    labels = {}
    for path in (packet_dir / "labels" / judge).glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        for label in record["labels"]:
            labels[label["item_id"]] = label
    return labels


def load_gemini_model(language: str) -> dict[int, dict[str, int]]:
    path = RESULTS / "inference_judged" / f"bloom-{language}.json"
    return {
        int(row["id"]): {
            "yes": int(row.get("P", 0)),
            "no": int(row.get("N", 0)),
            "none": int(row.get("U", 0)),
        }
        for row in json.loads(path.read_text(encoding="utf-8"))
    }


def gemini_corpus_labels(batch: dict[str, Any]) -> dict[str, dict[str, Any]]:
    path = (
        RESULTS / "retrieval_judged_v2" / batch["corpus"]
        / batch["language"] / f"{batch['qid']}.json"
    )
    judged = json.loads(path.read_text(encoding="utf-8"))
    by_doc = {str(row["doc_ix"]): row for row in judged["judgments"]}
    output = {}
    for item in batch["corpus_items"]:
        doc_ix = str(item["doc_ix"])
        label = by_doc.get(doc_ix)
        if label is None:
            continue
        output[item["item_id"]] = {
            "item_id": item["item_id"],
            "source": "corpus",
            "relevant": bool(label.get("relevant")),
            "stance": str(label.get("stance", "none")),
        }
    return output


def count_labels(labels: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"yes": 0, "no": 0, "none": 0, "valid": 0, "errors": 0}
    for label in labels:
        if not isinstance(label.get("relevant"), bool):
            counts["errors"] += 1
            continue
        counts["valid"] += 1
        stance = label.get("stance", "none")
        counts[stance if stance in {"yes", "no"} else "none"] += 1
    return counts


def aggregate(
    batches: list[dict[str, Any]],
    packet_dir: Path,
) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, dict[str, dict[str, Any]]]]:
    llm = {
        judge: load_llm_labels(packet_dir, judge)
        for judge in ("gpt54", "claude46")
    }
    gemini_m = {language: load_gemini_model(language) for language in LANGUAGES}
    per_judge: dict[str, dict[int, dict[str, Any]]] = {
        judge: {} for judge in JUDGES
    }
    item_labels: dict[str, dict[str, dict[str, Any]]] = {
        judge: {} for judge in JUDGES
    }
    for batch in batches:
        qid = int(batch["qid"])
        language = batch["language"]
        gemini_p = gemini_corpus_labels(batch)
        item_labels["gemini"].update(gemini_p)
        for judge in JUDGES:
            record = per_judge[judge].setdefault(
                qid, {"qid": qid, "languages": {}}
            )
            if judge == "gemini":
                p_labels = [
                    gemini_p[item["item_id"]]
                    for item in batch["corpus_items"]
                    if item["item_id"] in gemini_p
                ]
                m_counts = gemini_m[language][qid]
                m_record = {
                    "yes": m_counts["yes"],
                    "no": m_counts["no"],
                    "none": m_counts["none"],
                    "valid": m_counts["yes"] + m_counts["no"] + m_counts["none"],
                    "errors": 0,
                }
            else:
                source = llm[judge]
                p_labels = [
                    source[item["item_id"]]
                    for item in batch["corpus_items"]
                    if item["item_id"] in source
                ]
                m_labels = [
                    source[item["item_id"]]
                    for item in batch["model_items"]
                    if item["item_id"] in source
                ]
                item_labels[judge].update(
                    {label["item_id"]: label for label in p_labels + m_labels}
                )
                m_record = count_labels(m_labels)
            record["languages"][language] = {
                "P": count_labels(p_labels),
                "M": m_record,
                "total_local_matches": int(batch["total_local_matches"]),
                "expected_corpus_items": len(batch["corpus_items"]),
                "expected_model_items": len(batch["model_items"]),
            }
    return per_judge, item_labels


def finalize(per_judge: dict[str, dict[int, dict[str, Any]]]) -> None:
    for judge, questions in per_judge.items():
        for record in questions.values():
            numerator, denominator = 0.0, 0.0
            model_yes, model_no = 0, 0
            for language in LANGUAGES:
                lang = record["languages"][language]
                p = lang["P"]
                valid_k = p["valid"]
                scale = (
                    lang["total_local_matches"] / valid_k
                    if valid_k > 0 else 0.0
                )
                numerator += p["yes"] * scale
                denominator += (p["yes"] + p["no"]) * scale
                model_yes += lang["M"]["yes"]
                model_no += lang["M"]["no"]
            raw_p_denom = sum(
                record["languages"][language]["P"]["yes"]
                + record["languages"][language]["P"]["no"]
                for language in LANGUAGES
            )
            record["P_pool"] = numerator / denominator if raw_p_denom >= 3 and denominator > 0 else None
            record["M_mix"] = (
                model_yes / (model_yes + model_no)
                if model_yes + model_no >= 3 else None
            )


def agreement(
    labels_a: dict[str, dict[str, Any]],
    labels_b: dict[str, dict[str, Any]],
    source: str,
) -> dict[str, Any]:
    ids = sorted(
        item_id for item_id in set(labels_a) & set(labels_b)
        if labels_a[item_id].get("source") == source
        and labels_b[item_id].get("source") == source
        and isinstance(labels_a[item_id].get("relevant"), bool)
        and isinstance(labels_b[item_id].get("relevant"), bool)
    )
    rel_a = ["relevant" if labels_a[i]["relevant"] else "irrelevant" for i in ids]
    rel_b = ["relevant" if labels_b[i]["relevant"] else "irrelevant" for i in ids]
    combined_a = [
        labels_a[i]["stance"] if labels_a[i]["relevant"] else "irrelevant"
        for i in ids
    ]
    combined_b = [
        labels_b[i]["stance"] if labels_b[i]["relevant"] else "irrelevant"
        for i in ids
    ]
    jointly_relevant = [
        i for i in ids
        if labels_a[i]["relevant"] and labels_b[i]["relevant"]
    ]
    return {
        "source": source,
        "n": len(ids),
        "relevance_agreement": float(np.mean(np.asarray(rel_a) == np.asarray(rel_b))),
        "relevance_kappa": kappa(rel_a, rel_b),
        "combined_agreement": float(
            np.mean(np.asarray(combined_a) == np.asarray(combined_b))
        ),
        "combined_kappa": kappa(combined_a, combined_b),
        "jointly_relevant_n": len(jointly_relevant),
        "stance_agreement_when_both_relevant": (
            sum(labels_a[i]["stance"] == labels_b[i]["stance"] for i in jointly_relevant)
            / len(jointly_relevant)
            if jointly_relevant else None
        ),
        "combined_counts_a": dict(Counter(combined_a)),
        "combined_counts_b": dict(Counter(combined_b)),
    }


def matrix_analysis(
    per_judge: dict[str, dict[int, dict[str, Any]]]
) -> dict[str, Any]:
    complete_qids = sorted(
        set.intersection(*[
            {
                qid for qid, row in per_judge[judge].items()
                if row["P_pool"] is not None and row["M_mix"] is not None
            }
            for judge in JUDGES
        ])
    )
    arrays = {
        judge: {
            "P": np.asarray([per_judge[judge][qid]["P_pool"] for qid in complete_qids]),
            "M": np.asarray([per_judge[judge][qid]["M_mix"] for qid in complete_qids]),
        }
        for judge in JUDGES
    }
    point = {
        p_judge: {
            m_judge: float(np.corrcoef(arrays[p_judge]["P"], arrays[m_judge]["M"])[0, 1])
            for m_judge in JUDGES
        }
        for p_judge in JUDGES
    }
    rng = np.random.default_rng(SEED)
    samples = {
        (p_judge, m_judge): np.empty(BOOTSTRAPS)
        for p_judge in JUDGES for m_judge in JUDGES
    }
    n = len(complete_qids)
    for b in range(BOOTSTRAPS):
        idx = rng.integers(0, n, n)
        for p_judge in JUDGES:
            for m_judge in JUDGES:
                samples[(p_judge, m_judge)][b] = np.corrcoef(
                    arrays[p_judge]["P"][idx],
                    arrays[m_judge]["M"][idx],
                )[0, 1]
    cells = []
    baseline = samples[("gemini", "gemini")]
    for p_judge in JUDGES:
        for m_judge in JUDGES:
            values = samples[(p_judge, m_judge)]
            delta = values - baseline
            cells.append({
                "P_judge": p_judge,
                "M_judge": m_judge,
                "n": n,
                "rho": point[p_judge][m_judge],
                "ci95": [float(x) for x in np.percentile(values, [2.5, 97.5])],
                "delta_vs_gemini_gemini": (
                    point[p_judge][m_judge] - point["gemini"]["gemini"]
                ),
                "delta_ci95": [
                    float(x) for x in np.percentile(delta, [2.5, 97.5])
                ],
            })
    return {
        "complete_qids": complete_qids,
        "n": n,
        "matrix": point,
        "cells": cells,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--packet", type=Path,
        default=RESULTS / "paper" / "validation" / "cross_judge"
        / "cross_judge_packet.jsonl",
    )
    args = ap.parse_args()
    batches = load_packet(args.packet)
    per_judge, item_labels = aggregate(batches, args.packet.parent)
    finalize(per_judge)
    matrix = matrix_analysis(per_judge)
    result = {
        "framing": (
            "Independent multi-LLM cross-judge sensitivity. This is not human "
            "validation or ground-truth calibration."
        ),
        "design": {
            "questions": 145,
            "languages": list(LANGUAGES),
            "corpus_passages": "all stored passages up to 100 per question/language",
            "model_outputs": "100 BLOOM-176B generations per question/language",
            "bootstrap_resamples": BOOTSTRAPS,
            "seed": SEED,
        },
        "agreement_gpt_vs_claude": {
            source: agreement(
                item_labels["gpt54"], item_labels["claude46"], source
            )
            for source in ("corpus", "model_output")
        },
        "cross_judge": matrix,
        "per_question": {
            str(qid): {
                judge: {
                    "P_pool": per_judge[judge][qid]["P_pool"],
                    "M_mix": per_judge[judge][qid]["M_mix"],
                    "languages": per_judge[judge][qid]["languages"],
                }
                for judge in JUDGES
            }
            for qid in sorted(per_judge["gemini"])
        },
    }
    out_dir = RESULTS / "paper" / "experiments"
    table_dir = RESULTS / "paper" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cross_judge_sensitivity.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fields = [
        "P_judge", "M_judge", "n", "rho", "ci95_low", "ci95_high",
        "delta_vs_gemini_gemini", "delta_ci95_low", "delta_ci95_high",
    ]
    with (table_dir / "table_cross_judge_sensitivity.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for cell in matrix["cells"]:
            writer.writerow({
                **{key: cell[key] for key in fields[:5] if key in cell},
                "P_judge": cell["P_judge"],
                "M_judge": cell["M_judge"],
                "n": cell["n"],
                "rho": cell["rho"],
                "ci95_low": cell["ci95"][0],
                "ci95_high": cell["ci95"][1],
                "delta_vs_gemini_gemini": cell["delta_vs_gemini_gemini"],
                "delta_ci95_low": cell["delta_ci95"][0],
                "delta_ci95_high": cell["delta_ci95"][1],
            })
    print(json.dumps({
        "n": matrix["n"],
        "matrix": matrix["matrix"],
        "agreement": result["agreement_gpt_vs_claude"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
