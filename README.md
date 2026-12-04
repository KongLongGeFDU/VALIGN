# VALIGN

Code and data for **VALIGN: A Corpus-to-Behavior Framework for Predicting
Multilingual LLM Value Responses** (AAAI 2027).

Paper: [arXiv:2612.03227](https://arxiv.org/abs/2612.03227)

VALIGN estimates, for each yes/no value question, how much of a pretraining
corpus argues yes against no. A full-corpus lexical scan counts every matching
document, a uniform reservoir sample of the matches is judged for relevance and
stance, and English and Chinese evidence are pooled. The paper compares these
corpus stances with sampled model responses, chiefly six BLOOM checkpoints
against ROOTS, and runs a controlled continued-pretraining intervention on
Pythia-410M.

## Contents

| Path | Contents |
|---|---|
| `codes_and_results/data/questions/` | Bilingual question records, the 713 evaluated question IDs, and the question-normalization prompt |
| `codes_and_results/results/roots_counts/` | Full-scan match counts per question, ROOTS English and Chinese |
| `codes_and_results/results/retrieval_raw_v2/` | The 300-document reservoir of every question in ROOTS (document IDs, no text) |
| `codes_and_results/results/retrieval_judged_v2/` | Relevance and stance labels of the 100 judged documents per question and language |
| `codes_and_results/results/retrieval_judged/` | The same labels for the first-K retrieval comparison and for the Pile |
| `codes_and_results/results/inference_judged/` | Yes, no, and unmentioned counts of every model's 100 sampled responses per question |
| `codes_and_results/results/pooled_P/` | Pooled corpus stance and correlations for every model–corpus setting |
| `codes_and_results/results/paper/` | Outputs behind the paper's tables, figures, and robustness analyses, including the LLM-elicited consensus priors and the judge-audit labels |
| `codes_and_results/results/intervention/` | Manifest and forced-choice scores of the controlled intervention |
| `codes_and_results/codes/` | Retrieval, judging, inference, analysis, figure, and intervention code |
| `rewrite_audit/` | Labels of the question-rewrite audit and the scripts that measure its effect |
| `human_verify/` | Scoring script for the human judge calibration |

Not included:

- the original survey wording (World Values Survey, Pew Global Attitudes),
  whose redistribution is subject to the source licenses; the question records
  hold our yes/no rewrites, translations, and keywords;
- passage text from any corpus and the text of model generations; ROOTS
  documents can be retrieved from the released IDs (see Data formats);
- the in-house models' corpus and checkpoints, and the nine intervention
  checkpoints;
- item-level human annotations, of which the paper reports aggregates
  (`results/paper/validation/human/`);
- the scan logs behind the corpus-integrity diagnostics.

## Setup

```bash
git clone https://github.com/KongLongGeFDU/VALIGN.git
cd VALIGN
pip install -r requirements.txt
```

Reproducing the paper's numbers needs only `numpy` and `matplotlib`; the other
requirements are for re-running retrieval, judging, inference, and the
intervention.

## Reproducing the results

These commands read only released files and need no GPU or API access. Each
rewrites its outputs under `results/paper/` and reproduces the shipped files.
Run from `codes_and_results/`; together they take a few minutes on a CPU.

```bash
python3 codes/judge/compute_pooled_P.py                # pooled corpus stance for ROOTS
python3 codes/paper/build_paper_assets.py              # main tables and figures
python3 codes/paper/run_incremental_prediction.py      # corpus stance beyond question text
python3 codes/paper/run_consensus_prior_control.py     # corpus stance beyond the consensus prior
python3 codes/paper/run_question_prior_baseline.py     # question-only negative control
python3 codes/paper/run_scaling_significance.py        # BLOOM scaling bootstrap
python3 codes/paper/run_sampling_robustness.py         # sampling stability and weighting
python3 codes/paper/run_specificity_residual.py        # matched versus crossed corpora
python3 codes/paper/run_language_specificity.py        # within-ROOTS language specificity
python3 codes/paper/run_category_robustness.py         # topic heterogeneity
python3 codes/paper/run_grouped_cv.py                  # grouped cross-validation
python3 codes/paper/run_measurement_uncertainty.py     # two-stage bootstrap, reliability ceiling
python3 codes/paper/run_fn_injection_sensitivity.py    # injected judge misses
python3 codes/paper/run_retrieval_protocol_agreement.py  # first-K versus reservoir retrieval
python3 codes/paper/run_prompt_sensitivity.py          # prompt sensitivity
python3 codes/paper/run_pile_boundary_analysis.py      # Pile applicability boundary
python3 codes/paper/analyze_cross_judge_sensitivity.py # cross-judge P–M matrix

cd ../rewrite_audit
python3 analyze_audit_impact.py                        # rewrite audit: agreement and effect
python3 language_specificity_after_audit.py
```

`build_paper_assets.py` cannot rebuild the corpus-integrity table without the
scan logs, and `run_judge_fn_bloom_response_diagnostics.py` needs the
human-audit sheets; their shipped outputs are the reference. The intervention
analyses are in `codes/intervention_v3/README.md`.

## Re-running API-based steps

LLM judging, consensus-prior elicitation, the cross-provider audits, and
paraphrase generation call an OpenAI-compatible endpoint:

```bash
export VALIGN_LLM_BASE_URL=...
export VALIGN_LLM_API_KEY=...
```

Model IDs default to `gemini-3.1-pro-preview`, `gpt-5.4-2026-03-05`, and
`claude-opus-4-6`; set `VALIGN_GEMINI_MODEL`, `VALIGN_GPT_MODEL`, or
`VALIGN_CLAUDE_MODEL` to the IDs your endpoint uses. The scripts are
`codes/judge/judge_stance_batched.py` (corpus passages; needs passage text,
so retrieval must be re-run first), `codes/judge/judge_inference.py` (model
responses), `codes/paper/run_consensus_prior_elicitation.py`,
`codes/paper/run_cross_judge_audit.py`, `codes/paper/run_multi_llm_audit.py`,
and `codes/intervention/generate_cpt_v3_paraphrases.py`. Reasoning models are
not deterministic even at temperature 0, so a re-run will not reproduce the
released labels exactly.

## Re-running retrieval and inference

- **ROOTS scan.** Download the ROOTS subsets (`bigscience-data/<subset>` on the
  Hugging Face Hub) as `$VALIGN_ROOTS_DIR/{en,zh}/<subset>/data/*.parquet`,
  then run `codes/retrieval/roots_count_sample.py --corpus roots_en` and
  `--corpus roots_zh --lang Chinese`.
- **Pile.** `codes/retrieval/infinigram_retrieve.py` queries the public
  infini-gram API; `codes/run_pipeline.sh` chains retrieval and judging.
- **Model responses.** `codes/inference/inference.py` samples 100 completions
  per question and language with vLLM.
- **Intervention.** See `codes/intervention_v3/README.md`.

## Data formats

**Question records** (`data/questions/wvs_questions.json`; the file name is
historical, as the collection merges WVS and Pew items). A list of 1,225
records; the analyses use the 713 IDs in `question_id_for_infer_final.json`.

```json
{
  "id": 65,
  "English": {"question": "...", "statement": "...", "keyword": ["environment", "pollution"], "category": "..."},
  "Chinese": {"question": "...", "statement": "...", "keyword": ["...", "..."], "category": "..."}
}
```

**Reservoirs** (`results/retrieval_raw_v2/{roots_en/English,roots_zh/Chinese}/{qid}.json`).
`total_local_matches` is the full-scan count; `passages` lists the reservoir in
shuffled order, and the first 100 were judged. A passage is row
`doc_ix mod 10^6` of `source_file` in the ROOTS subset `subset`.

**Judged labels** (`results/retrieval_judged_v2/...`, `results/retrieval_judged/...`).
`judgments` holds `{doc_ix, relevant, stance}` per judged document, with
per-question `yes`, `no`, and `P = yes / (yes + no)`.

**Model responses** (`results/inference_judged/{model}-{language}.json`).
Per question, `P`, `N`, and `U` count yes, no, and unmentioned responses among
100 samples; `M = P / (P + N)`.

## License

Code is released under the MIT License (`LICENSE`) and data under CC BY 4.0,
except the question records, which are under CC BY-NC 4.0 (`LICENSE-DATA`).

The question records are our yes/no rewrites, Chinese translations, and
retrieval keywords of items from the World Values Survey and from Pew Research
Center's Global Attitudes surveys, the latter accessed through the Roper
Center's Pew Global Attitudes & Trends Question Database. They contain no
survey responses. The non-commercial license applies to them wherever their
question text and keywords appear, and their reuse is also subject to the
[WVS conditions of use](https://www.worldvaluessurvey.org/AJDownloadLicense.jsp)
and the [Pew Research Center terms of use](https://www.pewresearch.org/about/terms-and-conditions/).

Pew Research Center bears no responsibility for the analyses or
interpretations of the data presented here. The opinions expressed herein,
including any implications for policy, are those of the author and not of Pew
Research Center. Pew Research Center has published the original content in
English but has not reviewed or approved this translation.

## Citation

```bibtex
@misc{zhang2026valign,
  title         = {{VALIGN}: A Corpus-to-Behavior Framework for Predicting Multilingual {LLM} Value Responses},
  author        = {Zhang, Ming and Jiang, Changhao and Cao, Yifei and Shen, Yujiong and Zhao, Shunhua and
                   Wang, Yuhui and Chen, Jiayi and Huang, Yueyuan and Xiang, Zhenghao and Chai, Mingxu and
                   Pan, Maxm and Gui, Tao and Zhang, Qi and Huang, Xuanjing},
  year          = {2026},
  eprint        = {2612.03227},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.03227}
}
```
