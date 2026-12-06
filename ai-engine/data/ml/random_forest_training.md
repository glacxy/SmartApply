# Step 4: Random Forest training and evaluation

## What Random Forest does

A decision tree repeatedly selects feature thresholds that divide training
examples into groups with purer target labels. For SmartApply, a split could
separate rows by `required_skills_coverage`, `experience_difference`, or
`semantic_similarity`. A tree predicts by following its learned splits from
the root to a leaf.

Random Forest fits many decision trees on bootstrap samples of the training
rows and considers a subset of features when selecting each split. For
classification, their votes are aggregated; `predict_proba` averages tree
class probabilities. This helps reduce the variance of a single tree. The
forest is deterministic here through `random_state=42`.

## Inputs and split

The existing `data/processed/feature_dataset.csv` is used as-is. Inputs, in
order, are `semantic_similarity`, `skills_overlap`,
`required_skills_coverage`, `experience_difference`,
`experience_available`, `education_match`, and `education_available`.
`record_id` is retained only for traceability. `matching_label` is the binary
target (`0 = Poor Match`, `1 = Good Match`) and is not included in the inputs.
Unexpected columns, invalid targets, duplicate rows/IDs, non-finite values, and
invalid numeric features fail validation. The Step 3 data loader performs these
schema and label checks.

The 80/20 split uses `train_test_split(test_size=0.20, random_state=42,
stratify=y)`. The resulting train/test record IDs are checked against the
saved Logistic Regression split metadata before fitting, ensuring this run uses
the same experimental rows.

## Preprocessing and configuration

The sklearn Pipeline contains a training-fitted median imputer followed by
`RandomForestClassifier` with `n_estimators=100`, `random_state=42`,
`max_depth=None`, `min_samples_split=2`, and `min_samples_leaf=1`. Missing
feature values, if any, are imputed using medians learned from training rows
only. There is intentionally no `StandardScaler`: tree splits compare feature
values to thresholds, so a monotonic rescaling does not require standardizing
the units.

## Evaluation terms

Metrics are calculated on the held-out test set only. The confusion matrix has
actual labels as rows `[0, 1]` and predicted labels as columns `[0, 1]`:

- **True Positive**: an actual Good Match predicted Good Match.
- **True Negative**: an actual Poor Match predicted Poor Match.
- **False Positive**: an actual Poor Match predicted Good Match.
- **False Negative**: an actual Good Match predicted Poor Match.

**Precision** is the fraction of predicted Good Matches that are truly Good
Matches. **Recall** is the fraction of actual Good Matches found.
**F1-score** is the harmonic mean of precision and recall. Accuracy is also
reported but does not show which class's errors dominate.

The current held-out test set has only two records, one from each class, so
ROC-AUC is omitted. Accuracy, precision, recall, F1, and the confusion matrix
are reported with the test sample count, but are experimental only.

## Feature importance

The report stores the forest's impurity-based `feature_importances_`, sorted
from largest to smallest. These values summarize how much a feature contributed
to split impurity reductions in this fitted forest. They do not establish
causation or the importance of a factor in real hiring decisions. With eight
synthetic records, the importance rankings are highly unstable and sensitive
to individual records.

## Artifacts and commands

From `ai-engine`:

```powershell
python -m pip install -r requirements.txt
python -m scripts.model_training.train_random_forest
python -m scripts.model_training.test_random_forest_model
python -m unittest discover -s tests
python -m pip check
python -m compileall -q scripts/model_training tests
```

Training saves the complete imputer/forest Pipeline to
`data/models/random_forest_pipeline.joblib` and evaluation details to
`data/models/random_forest_evaluation.json`. The smoke test uses an actual row
from the feature dataset; optional `--record-id` selects a specific row.
Predicted probability is not a guarantee of job selection or suitability.

## Limitations

The dataset contains only eight synthetic records (five Good Match and three
Poor Match), with a two-record held-out test set. These measurements cannot
demonstrate real-world generalization and must not be used to claim this model
is better than Logistic Regression. The model was not tuned, and feature
importance from this tiny dataset is not a reliable hiring insight. Further
assessment requires a larger representative labeled dataset and a validation
design that accounts for repeated candidates or jobs.
