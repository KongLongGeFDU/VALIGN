# Question-Rewrite Audit

Two bilingual annotators independently checked all 713 evaluated items on three
dimensions: whether the English yes/no rewrite preserves the meaning of the
original survey item, whether answering Yes takes the same side as the original
item, and whether the Chinese version is equivalent to the English one. The 165
items on which they differed were adjudicated.

`rewrite_audit_labels.csv` has one row per item:

| Column | Meaning |
|---|---|
| `qid`, `topic` | Question ID and post-hoc topic label |
| `a_meaning`, `a_direction`, `a_chinese`, `b_*` | Each annotator's labels: meaning (preserved, slight shift, clear shift), direction (consistent, cannot tell, reversed), Chinese version (equivalent, slight shift, clear shift) |
| `disputed` | Whether the annotators differed on any dimension |
| `meaning`, `direction`, `chinese` | Final labels: the annotators' where they agree, the adjudicated label otherwise |
| `issue_type` | Main problem type recorded for the item |
| `chinese_shift_scope` | For a clear Chinese shift, whether it affects the question or only the affirmative statement, which enters no measurement |
| `excluded`, `exclusion_reason` | The paper's strict criterion: clearly shifted meaning, reversed direction, or a non-equivalent Chinese question |

The original survey wording and the annotators' free-text notes are not
included.

```bash
python3 analyze_audit_impact.py              # agreement, flag counts, effect on the main results
python3 language_specificity_after_audit.py  # within-ROOTS language specificity with and without flagged items
```
