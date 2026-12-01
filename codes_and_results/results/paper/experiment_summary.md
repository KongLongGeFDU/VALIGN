# VALIGN Follow-up Experiment Summary

## Completed

- Shared-prior specificity: double-difference rho
  `0.0121`, 95% CI
  `[-0.1156, 0.1432]`.
  No pooled specificity contrast excludes zero.
- Sampling robustness: K=20/50/100 produces stable point estimates; coverage
  rises with K.
- Weighting ablation: unweighted pooling is slightly stronger than the proposed
  evidence weighting on the strict fixed cohort.
- Category robustness: heterogeneity is detectable, but leave-one-category-out
  rho remains within
  `0.673`–
  `0.709`.
- Retrieval protocol: old/new P estimates correlate strongly and the
  correlation change is not significant.
- Question lexical prior: raw rho
  `0.688`; cross-fitted lexical-residual rho
  `0.615`.
- Ours-English full count and repaired reservoir judgment are complete.
- Three-annotator blind human audit is complete: on the uniform packet Gemini relevance precision/recall/F1 are `1.000`/`0.188`/`0.316`; on the stratified packet majority relevance/stance kappa are `0.850`/`0.854`.
- Independent GPT-5.4/Claude Opus 4.6 judge audit is complete; it is an
  automated robustness check, not human validation.
- Full GPT-5.4/Claude Opus 4.6 P--M cross-judge matrix is complete on 145 questions; rho ranges from `0.720` to `0.780`.
- BLOOM paired scaling test and cross-fitted text+P incremental prediction
  tests are complete.
- Gemini false-negative stance and BLOOM stance-response-rate diagnostics are
  complete.
- Pile/Pythia-70M boundary diagnosis is complete.
- Controlled Pythia-410M question-bound CPT: matched DiD `2.378` with 95% CI `[1.990, 2.746]`.  Reverse-balancer L-H is `2.199` (`[2.098, 2.306]`); machine-generated paraphrase DiD is `0.600` (`[0.433, 0.782]`), pending human semantic review. This is a synthetic explicit-question exposure upper bound, not a natural-corpus causality result.

## Running / Pending

- Prompt-v1 versus prompt-v2 judged comparison: `completed`.
- Ours-English repaired reservoir Gemini judgment:
  `completed`.
