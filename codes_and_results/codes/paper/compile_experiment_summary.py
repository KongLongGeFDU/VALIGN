#!/usr/bin/env python3
"""Compile completed follow-up experiments into a concise paper manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from build_paper_assets import RESULTS

OUT = RESULTS / "paper"
EXP = OUT / "experiments"


def load(name: str) -> Any | None:
    path = EXP / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> int:
    spec = load("specificity_residual.json")
    sampling = load("sampling_robustness.json")
    category = load("category_robustness.json")
    integrity = load("corpus_integrity.json")
    protocol = load("retrieval_protocol_agreement.json")
    lexical = load("question_prior_baseline.json")
    prompt = load("prompt_sensitivity.json")
    ours_repaired = load("ours_repaired_results.json")
    cpt_v3 = load("cpt_v3_410m_effect.json")
    cpt_minimal = load("cpt_v3_minimal_validation.json")
    scaling = load("scaling_paired_bootstrap.json")
    incremental = load("incremental_prediction.json")
    pile_boundary = load("pile_boundary_analysis.json")
    cross_judge = load("cross_judge_sensitivity.json")
    measurement_diagnostics = load("judge_fn_and_bloom_response_diagnostics.json")
    audit_random_path = OUT / "validation" / "multi_llm" / "multi_llm_agreement.json"
    audit_stratified_path = (
        OUT / "validation" / "multi_llm_stratified" / "multi_llm_agreement.json"
    )
    human_audit_path = (
        OUT / "validation" / "human" / "human_gemini_agreement.json"
    )
    audit_random = (
        json.loads(audit_random_path.read_text(encoding="utf-8"))
        if audit_random_path.exists() else None
    )
    audit_stratified = (
        json.loads(audit_stratified_path.read_text(encoding="utf-8"))
        if audit_stratified_path.exists() else None
    )
    human_audit = (
        json.loads(human_audit_path.read_text(encoding="utf-8"))
        if human_audit_path.exists() else None
    )
    intervention_path = RESULTS / "intervention" / "pythia70m_cpt" / "manifest.json"
    intervention = (
        json.loads(intervention_path.read_text(encoding="utf-8"))
        if intervention_path.exists() else None
    )

    k_rows = sampling["summary"] if sampling else []
    def krow(k: int):
        return next(
            (r for r in k_rows if r["method"] == "weighted" and r["min_denom"] == 3 and r["k"] == k),
            None,
        )

    summary = {
        "specificity_after_shared_prior": {
            "status": "completed" if spec else "missing",
            "primary": (
                spec["results"]["pool"]["double_difference"]["correlation"]
                if spec else None
            ),
            "conclusion": (
                "No pooled specificity statistic excludes zero; predictive association is not corpus-specific."
                if spec else None
            ),
        },
        "sampling_robustness": {
            "status": "completed" if sampling else "missing",
            "K20": krow(20),
            "K50": krow(50),
            "K100": krow(100),
            "fixed_cohort_weighting": sampling.get("fixed_cohort_weighting") if sampling else None,
            "conclusion": (
                "Point estimates stabilize by K=20-50; larger K primarily improves coverage. "
                "Unweighted pooling slightly outperforms evidence-weighted pooling on the strict fixed cohort."
                if sampling else None
            ),
        },
        "category_robustness": {
            "status": "completed" if category else "missing",
            "heterogeneity": category.get("heterogeneity") if category else None,
            "leave_one_out_range": (
                [
                    min(r["rho"] for r in category["leave_one_category_out"]),
                    max(r["rho"] for r in category["leave_one_category_out"]),
                ] if category else None
            ),
            "conclusion": (
                "Category effects differ, but no single category drives the overall association."
                if category else None
            ),
        },
        "corpus_integrity": {
            "status": "completed" if integrity else "missing",
            "audits": integrity.get("audits") if integrity else None,
            "ours_exact_count_sensitivity": (
                integrity.get("ours_coverage_corrected_sensitivity") if integrity else None
            ),
            "conclusion": (
                "Ours-English full counts and reservoir judgments are repaired. "
                "SlimPajama remains a stable but partial exploratory scan."
                if integrity else None
            ),
        },
        "ours_repaired_judgments": {
            "status": "completed" if ours_repaired else "queued",
            "results": ours_repaired,
        },
        "retrieval_protocol": {
            "status": "completed" if protocol else "missing",
            "results": protocol.get("results") if protocol else None,
            "conclusion": (
                "Old/new P estimates agree strongly; v2 expands coverage without significantly inflating M-P correlation."
                if protocol else None
            ),
        },
        "question_prior_negative_control": {
            "status": "completed" if lexical else "missing",
            "results": {
                "question_only": lexical.get("question_only_prediction"),
                "association": lexical.get("corpus_model_association"),
            } if lexical else None,
            "conclusion": (
                "Question text explains part of both targets, but residual corpus-model correlation remains strong."
                if lexical else None
            ),
        },
        "prompt_sensitivity": {
            "status": "completed" if prompt else "running",
            "results": prompt,
        },
        "scaling_significance": {
            "status": "completed" if scaling else "missing",
            "results": scaling,
        },
        "incremental_prediction_value": {
            "status": "completed" if incremental else "missing",
            "results": incremental,
        },
        "pile_boundary_analysis": {
            "status": "completed" if pile_boundary else "missing",
            "results": pile_boundary,
        },
        "measurement_bias_and_response_rate": {
            "status": "completed" if measurement_diagnostics else "missing",
            "results": measurement_diagnostics,
            "interpretation_boundary": (
                "False-negative directions come from 13 uniform-packet items; "
                "BLOOM response rates are descriptive diagnostics, not a causal "
                "mediation analysis."
                if measurement_diagnostics else None
            ),
        },
        "cross_judge_sensitivity": {
            "status": "completed" if cross_judge else "running",
            "results": cross_judge,
            "interpretation_boundary": (
                "Independent LLM judges, not human calibration."
                if cross_judge else None
            ),
        },
        "controlled_cpt": {
            "status": (
                "completed_with_balancer_and_paraphrase_validation"
                if cpt_v3 and cpt_minimal else
                "completed_question_bound_synthetic_intervention"
                if cpt_v3 else
                ("corpora_and_code_ready_gpu_training_pending" if intervention else "missing")
            ),
            "primary_result": cpt_v3.get("primary") if cpt_v3 else None,
            "prompt_robustness": cpt_v3.get("prompt_robustness") if cpt_v3 else None,
            "minimal_validation": (
                {
                    "metadata": cpt_minimal.get("metadata"),
                    "prompt_results": cpt_minimal.get("prompt_results"),
                }
                if cpt_minimal else None
            ),
            "treatment_qids": intervention.get("treatment_qids") if intervention else None,
            "control_qids": intervention.get("control_qids") if intervention else None,
            "interpretation_boundary": (
                "Uses exact question text with repeated synthetic Yes/No response templates; "
                "supports controlled question-bound steerability, not natural-corpus causal attribution."
                if cpt_v3 else None
            ),
        },
        "human_validation": {
            "status": (
                "completed_three_annotator_blind_paid_audit"
                if human_audit else "missing"
            ),
            "packet": str(OUT / "validation" / "manual_judge_retrieval_audit_sample.csv"),
            "results": human_audit,
        },
        "multi_llm_judge_audit": {
            "status": (
                "completed_non_human_robustness_audit"
                if audit_random and audit_stratified else "missing"
            ),
            "random_sample": audit_random,
            "gemini_label_stratified_sample": audit_stratified,
            "interpretation_boundary": (
                "Independent LLM annotations, not human labels or "
                "human-calibrated accuracy."
            ),
        },
    }
    (OUT / "experiment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    dd = summary["specificity_after_shared_prior"]["primary"]
    lexical_assoc = summary["question_prior_negative_control"]["results"]["association"]
    prompt_status = summary["prompt_sensitivity"]["status"]
    if cpt_v3:
        cpt_rec = cpt_v3["primary"]["matched_difference_in_differences"]
        if cpt_minimal:
            qa = cpt_minimal["prompt_results"]["qa"]["primary"]
            cpt_extra = (
                f" Reverse-balancer L-H is "
                f"`{qa['balancer_reverse_L_minus_H']['estimate']:.3f}` "
                f"(`[{qa['balancer_reverse_L_minus_H']['ci95_low']:.3f}, "
                f"{qa['balancer_reverse_L_minus_H']['ci95_high']:.3f}]`); "
                f"machine-generated paraphrase DiD is "
                f"`{qa['paraphrase_matched_DiD']['estimate']:.3f}` "
                f"(`[{qa['paraphrase_matched_DiD']['ci95_low']:.3f}, "
                f"{qa['paraphrase_matched_DiD']['ci95_high']:.3f}]`), "
                "pending human semantic review."
            )
        else:
            cpt_extra = ""
        cpt_md = (
            f"- Controlled Pythia-410M question-bound CPT: matched DiD "
            f"`{cpt_rec['estimate']:.3f}` with 95% CI "
            f"`[{cpt_rec['ci95_low']:.3f}, {cpt_rec['ci95_high']:.3f}]`. "
            f"{cpt_extra} "
            "This is a synthetic explicit-question exposure upper bound, not "
            "a natural-corpus causality result."
        )
    else:
        cpt_md = "- Controlled CPT: GPU experiment pending."
    if cross_judge:
        matrix = cross_judge["cross_judge"]["matrix"]
        matrix_values = [
            rho for row in matrix.values() for rho in row.values()
        ]
        cross_judge_md = (
            "- Full GPT-5.4/Claude Opus 4.6 P--M cross-judge matrix is "
            f"complete on 145 questions; rho ranges from "
            f"`{min(matrix_values):.3f}` to `{max(matrix_values):.3f}`."
        )
    else:
        cross_judge_md = "- Full P--M cross-judge sensitivity: running."
    if human_audit:
        random_perf = human_audit["random_240"][
            "majority_calibration_by_language"
        ]["all"]["gemini_relevance_vs_human_majority"]
        stratified_agreement = human_audit["stratified_240"][
            "majority_calibration_by_language"
        ]["all"]["agreement"]
        human_md = (
            "- Three-annotator blind human audit is complete: on the uniform "
            f"packet Gemini relevance precision/recall/F1 are "
            f"`{random_perf['precision']:.3f}`/`{random_perf['recall']:.3f}`/"
            f"`{random_perf['f1']:.3f}`; on the stratified packet majority "
            f"relevance/stance kappa are "
            f"`{stratified_agreement['relevance']['cohen_kappa']:.3f}`/"
            f"`{stratified_agreement['stance']['cohen_kappa']:.3f}`."
        )
    else:
        human_md = "- Human retrieval/judge audit: missing."
    md = f"""# VALIGN Follow-up Experiment Summary

## Completed

- Shared-prior specificity: double-difference rho
  `{dd['estimate']:.4f}`, 95% CI
  `[{dd['ci95_low']:.4f}, {dd['ci95_high']:.4f}]`.
  No pooled specificity contrast excludes zero.
- Sampling robustness: K=20/50/100 produces stable point estimates; coverage
  rises with K.
- Weighting ablation: unweighted pooling is slightly stronger than the proposed
  evidence weighting on the strict fixed cohort.
- Category robustness: heterogeneity is detectable, but leave-one-category-out
  rho remains within
  `{summary['category_robustness']['leave_one_out_range'][0]:.3f}`–
  `{summary['category_robustness']['leave_one_out_range'][1]:.3f}`.
- Retrieval protocol: old/new P estimates correlate strongly and the
  correlation change is not significant.
- Question lexical prior: raw rho
  `{lexical_assoc['raw_rho']:.3f}`; cross-fitted lexical-residual rho
  `{lexical_assoc['lexical_residual_rho']:.3f}`.
- Ours-English full count and repaired reservoir judgment are complete.
{human_md}
- Independent GPT-5.4/Claude Opus 4.6 judge audit is complete; it is an
  automated robustness check, not human validation.
{cross_judge_md}
- BLOOM paired scaling test and cross-fitted text+P incremental prediction
  tests are complete.
- Gemini false-negative stance and BLOOM stance-response-rate diagnostics are
  complete.
- Pile/Pythia-70M boundary diagnosis is complete.
{cpt_md}

## Running / Pending

- Prompt-v1 versus prompt-v2 judged comparison: `{prompt_status}`.
- Ours-English repaired reservoir Gemini judgment:
  `{"completed" if ours_repaired else "pending"}`.
"""
    (OUT / "experiment_summary.md").write_text(md, encoding="utf-8")
    print(f"Wrote {OUT / 'experiment_summary.json'}")
    print(f"Wrote {OUT / 'experiment_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
