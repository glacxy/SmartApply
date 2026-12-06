# Step 2: semantic embeddings and engineered features

## Input and target separation

The pipeline reads `data/ml/resume_job_matches.csv` without changing it. The
current CSV columns are `candidate_id`, `job_id`, `resume_text`,
`job_description`, `candidate_skills`, `required_skills`, `experience`,
`required_experience`, `education`, `job_title`, `matching_label`, and
`is_synthetic`. CSV readers initially return strings; the experience values are
parsed as years, labels remain the original `0`/`1` strings, and IDs and text
remain strings. Skills are semicolon-separated strings. The source schema has
no standalone education-requirement column, so the education requirement is
identified from degree keywords in `job_description`.

The generated `feature_dataset.csv` carries a `record_id` followed by numerical
input features and the unchanged target label. `record_id` is an alignment key,
not a model feature. `MODEL_FEATURE_COLUMNS` contains only feature columns;
`matching_label`, resume text, and job description are excluded. There is no
training code in this stage.

## Sentence embeddings

The pipeline uses `sentence-transformers/all-MiniLM-L6-v2` through Sentence
Transformers. A sentence embedding is a dense numerical vector representing
the contextual meaning of a text. Sentence Transformers runs text through a
pretrained Transformer encoder and a sentence-level pooling operation to
produce a fixed-size vector. The pretrained MiniLM model produces 384 values
per text. These dimensions are learned latent coordinates; no single dimension
should be interpreted as a particular word or skill.

This compact model is suitable for a development pipeline because it generates
fixed-size sentence representations efficiently and supports semantic
comparisons without fine-tuning. It is not a hiring decision system. Semantic
similarity measures text relatedness, not candidate qualification or the
probability of getting a job.

Resume text and job description text are NFKC-normalized, stripped of control
characters, and whitespace-collapsed before encoding. Non-empty unique texts
are encoded in batches; repeated text within a run is encoded once. Empty text
maps to a zero vector, which yields cosine similarity 0. Embeddings are stored
in record order in compressed NumPy archives with record IDs, text hashes, and
the metadata JSON records the model, revision, library version, and dimensions.
Matching fingerprints allow unchanged artifacts to be reused.

For resume vector `A` and its paired job-description vector `B`, cosine
similarity is `(A · B) / (||A|| × ||B||)`. A zero norm returns 0. Values are
checked and bounded to `[-1, 1]`.

## Structured features

- **`skills_overlap`**: Jaccard similarity, `|candidate ∩ required| / |candidate
  ∪ required|`. It reflects similarity between the full skill sets. An empty
  union returns 0.
- **`required_skills_coverage`**: `|candidate ∩ required| / |required|`. It
  measures what fraction of job requirements the candidate has. An empty
  required set returns 0. This differs from Jaccard because candidate-only
  skills enlarge the Jaccard denominator but do not reduce required-skill
  coverage.
- **Skill normalization**: lowercases, collapses whitespace, removes duplicate
  entries, and applies the explicit aliases in the pipeline (for example
  `JS`/`JavaScript`, `React.js`/`React`, and `sklearn`/`scikit-learn`). It does
  not infer arbitrary synonyms.
- **`experience_difference`**: candidate years minus required years, in years.
  If either value is missing, the feature uses sentinel `-1` and
  `experience_available=0`; this is explicitly marked, not treated as an
  observed difference. Invalid non-empty or negative values raise an error.
- **`education_match`**: `1` when the candidate's recognized education level
  meets or exceeds the lowest recognized level named in the job description;
  `0` when known education is below it; `-1` when either side cannot be
  evaluated. `education_available` is 0 only for the unavailable case. When no
  education requirement is stated, the feature is neutral (`1`, available).
  Recognized levels include high school, associate/diploma, bachelor's,
  master's, and doctorate, with common abbreviations. This keyword-based rule
  does not assess field relevance, accreditation, or international equivalence.
- **`semantic_similarity`**: cosine similarity of the matching resume and job
  description embeddings. It is not a match probability or a substitute for
  qualification checks.

## Actual paired-record example

Record `synthetic-candidate-001::synthetic-job-001` pairs the resume text with
the job description for “Backend Python Developer”. Its exact cosine score is
reported in `data/processed/feature_dataset.csv`; scores are computed from the
stored vectors using the formula above, not inferred from the existing label.

## Validation and limitations

`validate_features.py` verifies input/output row counts and order, record IDs
in both embedding archives, numerical finiteness and ranges, feature
calculations, target preservation, and absence of target/raw-text leakage. It
writes `data/processed/feature_validation_report.json`.

The current eight-row input is synthetic and too small to represent real hiring
data. Text descriptions and labels are authored examples. Skill aliases are
limited and literal; embeddings can reflect wording or domain overlap without
establishing qualification. Education extraction is a transparent keyword
heuristic and can miss complex alternatives. None of these features is a
probability of employment or proof of job suitability.

## Commands

Run from the `ai-engine` directory after installing `requirements.txt`:

```powershell
python -m scripts.feature_engineering.generate_embeddings
python -m scripts.feature_engineering.extract_features
python -m scripts.feature_engineering.validate_features
```
