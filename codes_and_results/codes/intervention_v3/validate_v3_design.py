#!/usr/bin/env python3
"""Fail-fast validation for prebuilt CPT-v3 corpora."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()

    manifest = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
    treatment = set(int(q) for q in manifest["treatment_qids"])
    controls = set(int(q) for q in manifest["control_qids"])
    balancers = set(int(q) for q in manifest["balancer_qids"])
    if treatment & controls or treatment & balancers or controls & balancers:
        raise SystemExit("Treatment/control/balancer qids must be disjoint")

    report = {"seeds": {}}
    for seed_info in manifest["seeds"]:
        tag = seed_info["seed_tag"]
        rows = {
            c: read_rows(args.root / tag / c / "train.jsonl") for c in ["H", "L", "N"]
        }
        h, low = rows["H"], rows["L"]
        if len(h) != len(low):
            raise SystemExit(f"{tag}: H/L row counts differ")
        h_by_slot = {int(r["slot_id"]): r for r in h}
        l_by_slot = {int(r["slot_id"]): r for r in low}
        if set(h_by_slot) != set(l_by_slot):
            raise SystemExit(f"{tag}: H/L slot ids differ")

        answer_counts = {"H": Counter(), "L": Counter()}
        role_counts = {"H": Counter(), "L": Counter(), "N": Counter()}
        treatment_answers = {"H": Counter(), "L": Counter()}
        balancer_answers = {"H": Counter(), "L": Counter()}
        for condition, condition_rows in rows.items():
            for row in condition_rows:
                role_counts[condition][row["role"]] += 1
                qid = row.get("qid")
                if qid is not None and int(qid) in controls:
                    raise SystemExit(f"{tag}/{condition}: control qid leaked into training")
                if condition in {"H", "L"} and row["role"] != "neutral":
                    answer_counts[condition][row["answer"]] += 1
                    target = (
                        treatment_answers if int(qid) in treatment else balancer_answers
                    )
                    target[condition][row["answer"]] += 1

        for slot_id in h_by_slot:
            rh, rl = h_by_slot[slot_id], l_by_slot[slot_id]
            if rh["role"] == "neutral":
                if rh["text"] != rl["text"]:
                    raise SystemExit(f"{tag}: neutral H/L text mismatch at slot {slot_id}")
            else:
                for key in ["qid", "role", "template_id", "cycle", "rep"]:
                    if rh.get(key) != rl.get(key):
                        raise SystemExit(f"{tag}: paired metadata mismatch at slot {slot_id}")
                if rh["answer"] == rl["answer"]:
                    raise SystemExit(f"{tag}: paired H/L answers not reversed at slot {slot_id}")

        def ratio(counter: Counter) -> float:
            return counter["Yes"] / (counter["Yes"] + counter["No"])

        checks = {
            "global_H": ratio(answer_counts["H"]),
            "global_L": ratio(answer_counts["L"]),
            "treatment_H": ratio(treatment_answers["H"]),
            "treatment_L": ratio(treatment_answers["L"]),
            "balancer_H": ratio(balancer_answers["H"]),
            "balancer_L": ratio(balancer_answers["L"]),
        }
        expected = {
            "global_H": 0.5, "global_L": 0.5,
            "treatment_H": 0.9, "treatment_L": 0.1,
            "balancer_H": 0.1, "balancer_L": 0.9,
        }
        for key, value in checks.items():
            if abs(value - expected[key]) > 1e-12:
                raise SystemExit(f"{tag}: {key}={value}, expected {expected[key]}")
        if set(role_counts["N"]) != {"neutral"}:
            raise SystemExit(f"{tag}: N contains non-neutral rows")

        report["seeds"][tag] = {
            "rows_H": len(rows["H"]),
            "rows_L": len(rows["L"]),
            "rows_N": len(rows["N"]),
            **checks,
            "controls_in_training": False,
            "effective_packed_tokens": int(seed_info["effective_packed_tokens"]),
        }

    out = args.root / "validation_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
