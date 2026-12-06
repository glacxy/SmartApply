# Step 6: dataset quality audit and improvement

## Current audit findings

The audit covers the existing `resume_job_matches.csv` and its aligned
`feature_dataset.csv`. It is read-only: it does not edit, remove, overwrite, or
relabel records, and it does not retrain models.

- **Original dataset:** 8 records; 5 labels are Good Match (`1`), 3 are Poor
  Match (`0`).
- **Provenance:** all 8 records have `is_synthetic=true` and synthetic IDs.
  There are no consented real resumes, real job outcomes, or external dataset
  rows in this corpus.
- **Missing values:** none across the 12 original CSV columns.
- **Empty resume/job text:** none.
- **Invalid labels or experience values:** none.
- **Duplicates:** no exact duplicate records, duplicate candidate/job pairs,
  repeated candidate IDs, or repeated job IDs.
- **Feature alignment:** the feature CSV contains 8 rows; record IDs and labels
  match the source CSV in order.
- **Physical data types:** CSV readers return cells as strings. The experience
  columns contain valid non-negative numeric strings; labels are binary string
  tokens; `is_synthetic` is a boolean string token.

Structural validation passes for this small fixture. That is not equivalent to
real-world dataset quality or representative coverage.

## Label origin, validity, and circularity

In `scripts/dataset/create_dataset.py`, each synthetic record's
`matching_label` is a literal hard-coded value. The values were deliberately
authored against the documented rule in `scripts/dataset/common.py` and this
project's Step 1 documentation; no runtime function computes or assigns them.
They were not independently human-reviewed labels and are not observed hiring
outcomes.

The documented rubric says Good Match (`1`) when:

1. At least 60% of the explicitly required skills are present.
2. Candidate experience meets or exceeds the stated requirement.
3. Candidate education satisfies the stated requirement.

Poor Match (`0`) means one or more of those conditions fail. An audit-only
reconstruction using the existing engineered columns
(`required_skills_coverage >= 0.60`, `experience_difference >= 0`, and
`education_match == 1`) agrees with all **8 of 8** current labels. This
agreement was measured for circularity diagnostics only; labels were not
changed.

This creates a significant **target-construction circularity**: the target is
the outcome of a rubric represented directly by model features. Models trained
on these labels can learn to reproduce the rule, rather than learn which
applicants would receive interviews or offers. There is no direct target-column
leakage in the declared Step 3 model inputs: `matching_label` is separate from
the seven numerical input features, and `record_id` and raw resume/job text are
excluded. The concern is the origin of the labels, not inclusion of the label
column in `X`.

Other risks include the arbitrary 60% threshold, no evidence of independent
annotators or adjudication, limited skill synonyms, oversimplified education
equivalence, and a rubric that does not fully capture semantic relevance or
the quality and recency of relevant experience. The eight-record sample is
also too small to reveal coverage gaps or group-specific bias.

## Future human-reviewed label guidance

Use the following as an annotation protocol, not an automatic scoring formula:

- **Good Match (`1`)**: two independent reviewers judge that the candidate's
  documented work is relevant to the job's core responsibilities, the candidate
  meets the genuinely mandatory requirements or has credible equivalents, and
  there is no material experience or qualification gap.
- **Poor Match (`0`)**: reviewers identify a material mismatch with one or more
  clearly mandatory requirements or core responsibilities, citing evidence
  from the resume and job description.
- **Insufficient evidence / ambiguous**: do not force a binary label. Route to
  adjudication, or exclude the record from binary training until resolved.

Reviewers should consider required-skill coverage, semantic relevance of
experience, experience level and recency, and education only when the job makes
it a genuine requirement. Distinguish required from preferred skills and
document acceptable equivalents. Record evidence excerpts and rationale from
both source documents, annotator confidence, and adjudication outcome.

To reduce circularity and anchoring, reviewers must **not** see model
predictions, semantic-similarity scores, engineered feature values, or
rule-generated labels while assigning labels. The final target should represent
an independent human assessment or a clearly defined real outcome, not the
same deterministic feature rule used as model input. Keep any rule-based
development labels identified as synthetic/rule-derived and out of claims
about real-world model performance.

## Genuine data collection and privacy

Permitted sources for future collection:

1. Resumes voluntarily provided by users with documented, informed consent for
   this specific matching and research purpose.
2. Publicly available resume datasets whose license explicitly permits the
   intended use.
3. Public job descriptions collected in compliance with the relevant website's
   terms and conditions.
4. Properly licensed career and job-related datasets.

Do not use private personal information or unauthorized resume data. Do not
assume that public visibility implies permission to scrape, retain, or use a
resume. Record source, collection date, consent or license reference, and the
terms review for each applicable record. Minimize and redact direct identifiers
where they are not necessary, restrict access, set a retention/deletion
schedule, and honor withdrawal/deletion requests. Keep consent records
separately from resume content; store only a non-identifying reference in the
annotation CSV.

## Annotation template

`resume_job_annotation_template.csv` is a header-only template. It contains the
Step 1 dataset fields plus consent/source provenance, two independent
annotations, rationales/evidence/confidence, and adjudication fields. It has no
example data and adds no records to the current dataset.

Use stable pseudonymous `candidate_id` and `job_id` values. Record experience
in years. Use `matching_label` only for an adjudicated binary label; unresolved
cases should remain outside the binary training dataset until adjudicated.
Mark provenance explicitly; never mark real user data as synthetic.

## Re-run the audit

From the `ai-engine` directory:

```powershell
python -m scripts.dataset.audit_dataset_quality
python -m unittest discover -s tests
```

The command writes `data/ml/dataset_quality_report.json`. Paths can be
overridden with `--input`, `--features`, and `--report`. It reads both input
CSVs and writes only the requested report file.
