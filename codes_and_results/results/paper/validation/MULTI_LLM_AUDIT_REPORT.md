# Independent Multi-LLM Judge Audit

This is an automated robustness audit, not human validation. The annotations
must not be described as human labels, human verification, or human-calibrated
accuracy.

## Design

- Independent annotators: GPT-5.4 (`api_azure_openai_gpt-5.4-2026-03-05`)
  and Claude Opus 4.6 (`api_aws_third_anthropic.claude-opus-4-6-v1`).
- Both annotators received the same question, passage, and labeling policy.
  Neither received the original Gemini label or the other annotator's output.
- The original 240-passage packet is a uniform random sample from the judged
  retrieval candidates and preserves the low natural relevance prevalence.
- A second 240-passage packet is stratified within each language: 30 original
  Gemini-Yes, 25 Gemini-No, 5 Gemini-relevant-none, and 60 Gemini-irrelevant.
  It is suitable for conditional agreement analysis, not prevalence estimation.
- One stratified GPT-5.4 item was blocked by Azure content filtering and is
  recorded as missing; no label was imputed.

## Random-Sample Results

- Relevant rates: Gemini 1.25% (3/240), GPT-5.4 14.58% (35/240), and Claude
  Opus 4.6 19.58% (47/240).
- GPT-5.4 versus Claude relevance agreement is 88.33% with Cohen's
  kappa 0.590.
- GPT-5.4 versus Claude combined relevance/stance agreement is 87.08% with
  kappa 0.567.
- The two models jointly mark 27 passages relevant and agree on stance for
  24/27 (88.89%).
- Three-way combined-label unanimity is 77.92%.
- Gemini comparisons have high raw agreement because most passages are
  irrelevant, but low kappa (0.086--0.138). The three judges therefore do not
  agree on the absolute relevance threshold in the natural-prevalence sample.

## Stratified-Sample Results

- Gemini versus GPT-5.4 relevance agreement is 92.89%, kappa 0.858; combined
  relevance/stance agreement is 89.54%, kappa 0.840.
- Gemini versus Claude relevance agreement is 91.25%, kappa 0.825; combined
  agreement is 86.67%, kappa 0.797.
- GPT-5.4 versus Claude relevance agreement is 92.47%, kappa 0.847; combined
  agreement is 89.96%, kappa 0.848.
- Three-way combined-label unanimity is 83.26%.
- GPT-5.4 retains 118/120 Gemini-positive passages and matches Gemini stance
  on 110/118 retained positives. Claude retains 116/120 and matches stance on
  105/116.
- Among Gemini-negative passages, GPT-5.4 calls 15/119 valid items relevant
  and Claude calls 17/120 relevant, confirming a systematic threshold shift.

## Interpretation Boundary

The stratified audit indicates strong reproducibility of Gemini-positive
stance labels and high cross-provider agreement. The random sample
simultaneously shows that absolute relevance prevalence is judge-dependent:
GPT-5.4 and Claude use a materially broader relevance threshold than Gemini.
This audit therefore supports conditional label robustness but does not
calibrate accuracy, identify a ground-truth judge, or replace a human study.
Absolute corpus stance estimates remain subject to judge-threshold measurement
error.

## Artifacts

- `multi_llm/gpt54_labels.json`
- `multi_llm/claude46_labels.json`
- `multi_llm/multi_llm_agreement.json`
- `multi_llm/multi_llm_labels.csv`
- `multi_llm_stratified/gpt54_labels.json`
- `multi_llm_stratified/claude46_labels.json`
- `multi_llm_stratified/multi_llm_agreement.json`
- `multi_llm_stratified/multi_llm_labels.csv`
- `stratified_judge_audit_sample.csv`
- `stratified_judge_audit_sample.metadata.json`
