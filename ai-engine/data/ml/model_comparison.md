# Step 5: Saved model comparison

## What is compared

This comparison loads the existing
`data/models/logistic_regression_pipeline.joblib` and
`data/models/random_forest_pipeline.joblib` artifacts and their evaluation JSON
files. It does not retrain either model, tune parameters, or add another
classifier. The feature dataset is `data/processed/feature_dataset.csv`.

The comparison verifies the seven-feature order, `matching_label` target and
binary class mapping, current dataset path and class distribution, saved model
metadata, and exact train/test record IDs. It re-runs inference (not fitting)
on the reproduced two-row holdout and checks that predictions, probabilities,
metrics, and confusion matrices agree with the saved evaluation reports. The
Random Forest artifact did not save a dataset checksum, so its path, schema,
class distribution, split IDs, and saved predictions are verified, but a
byte-for-byte identity of the training input cannot be independently proven.

## Results

The current dataset has eight records (five Good Match, three Poor Match). Both
models use the same stratified split with `test_size=0.20` and
`random_state=42`: six training records and two test records.

Actual saved results on the **2-record test set**:

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.50 | 0.50 |
| Good Match precision | 0.50 | 0.50 |
| Good Match recall | 1.00 | 1.00 |
| Good Match F1 | 0.667 | 0.667 |

Confusion matrices use actual labels as rows `[Poor Match (0), Good Match (1)]`
and predictions as columns in the same order. Both are:

```text
[[TN=0, FP=1],
 [FN=0, TP=1]]
```

Both models predicted Good Match for both held-out records. They correctly
predicted the Good Match and made one false-positive Good Match prediction for
the Poor Match. Their predicted probabilities differ, but a probability
difference on this sample does not indicate which model is better.

## Model interpretation

Logistic Regression coefficients are signed effects on log-odds per
standardized feature unit. Random Forest feature importances are non-negative
summaries of split impurity reduction. The two values have different
definitions and units; their magnitudes must not be ranked against one another
or interpreted causally.

The comparison report preserves Logistic Regression coefficients and Random
Forest importances separately so readers can understand each model on its own
terms. Forest importance values show how this fitted forest used features for
tree decisions, not real-world hiring priorities.

## Limitations

The dataset has only eight **synthetic** records, and the test set has only two
records. The measurements are unstable and cannot establish generalization or
a reliable winner. The synthetic rubric labels are not real hiring outcomes;
the models' errors and interpretation statistics are not evidence of actual
candidate suitability. A representative, quality-reviewed dataset and a
validation design appropriate for repeated candidates and jobs are needed for
meaningful comparison.

## Run

From `ai-engine`:

```powershell
python -m scripts.model_training.compare_models
python -m unittest discover -s tests
```

The command writes `data/models/model_comparison.json` and does not alter either
saved model.
