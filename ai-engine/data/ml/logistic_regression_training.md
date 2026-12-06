# Step 3: Logistic Regression training and evaluation

## Input data and split

The script reads `data/processed/feature_dataset.csv`. Its model inputs are
exactly `semantic_similarity`, `skills_overlap`,
`required_skills_coverage`, `experience_difference`,
`experience_available`, `education_match`, and `education_available`.
`record_id` is retained only to report row identity and is excluded from `X`.
`matching_label` is the binary target `y` and is excluded from the input
features. An unexpected column is rejected so an identifier, text, or target
copy cannot be silently included.

The dataset is checked for numeric values, missing data, non-finite values,
duplicate records/IDs, and both target classes. The deterministic split uses
`train_test_split(test_size=0.2, random_state=42, stratify=y)`.

## Preprocessing and model

Training uses one scikit-learn `Pipeline`:

1. `SimpleImputer(strategy="median")` handles missing feature values, if any.
2. `StandardScaler` standardizes features.
3. Binary `LogisticRegression(solver="liblinear", C=1.0, max_iter=1000,
   random_state=42)` fits class probabilities.

The pipeline is fitted only on training data. Consequently, imputation
statistics and scaling means/standard deviations are learned from training
rows only; test rows are transformed using those fitted values. Scaling is
important because feature units and ranges differ (for example semantic
similarity is near `[-1, 1]`, while experience difference is measured in years).
It also makes coefficient magnitudes more comparable. No class weighting was
used: the observed 5:3 label ratio is not severely imbalanced, and this
synthetic sample is too small to justify weighting or resampling.

## Logistic Regression, in brief

For the SmartApply feature vector `x`, the model computes

`z = b0 + b1*x1 + b2*x2 + ... + bn*xn`

and maps it through the sigmoid:

`P(y=1 | x) = 1 / (1 + e^(-z))`

The sigmoid maps any real value to a value between 0 and 1. The model learns
intercept `b0` and feature coefficients `b1...bn` from training examples by
optimizing logistic loss with L2 regularization. Here, `y=1` means Good Match
and `y=0` means Poor Match. At the default 0.5 decision threshold, probability
at least 0.5 predicts Good Match; below 0.5 predicts Poor Match. A coefficient
is the change in log-odds associated with a one-unit increase in its input while
other inputs are held fixed. Since inputs are standardized, one unit means one
training-set standard deviation. Coefficients describe model associations, not
causes or proof of job suitability.

Hyperparameters: `solver="liblinear"` is appropriate for a small binary task;
`C=1.0` controls inverse regularization strength (smaller values regularize
more); `max_iter=1000` allows optimization to converge; and `random_state=42`
makes stochastic solver behavior reproducible. L2 regularization is the
scikit-learn default. `class_weight=None` leaves the observed class counts
unweighted.

## Evaluation meaning

The report includes accuracy, Good Match precision/recall/F1, confusion matrix,
and per-class classification report. With rows as actual labels `[0, 1]` and
columns as predicted labels `[0, 1]`:

- **True Positive**: a Good Match correctly predicted Good Match.
- **True Negative**: a Poor Match correctly predicted Poor Match.
- **False Positive**: a Poor Match incorrectly predicted Good Match.
- **False Negative**: a Good Match incorrectly predicted Poor Match.

Accuracy alone can hide a model that favors the majority label. Precision
measures how often predicted Good Matches are actually positive; low precision
means more poor recommendations. Recall measures how many actual Good Matches
are found; low recall misses suitable candidates. F1 balances the two. These
metrics have different product costs and should not be treated as interchangeable.

ROC-AUC is reported only when the held-out test data has at least two samples
from each class. The current two-row test set has one per class, so ROC-AUC is
omitted as too unstable to interpret.

## Artifacts and commands

From `ai-engine`:

```powershell
python -m pip install -r requirements.txt
python -m scripts.model_training.train_logistic_regression
python -m scripts.model_training.test_saved_model
python -m unittest discover -s tests
```

Training writes `data/models/logistic_regression_pipeline.joblib` (the complete
imputer/scaler/classifier pipeline with feature order and model metadata) and
`data/models/logistic_regression_evaluation.json`. The smoke-test script loads
the saved pipeline and uses the first actual feature row; pass
`--record-id "<candidate-id>::<job-id>"` to choose another.

Predicted probability is a score from this model, not a guarantee of job
selection or a calibrated real-world likelihood.

## Limitations

The current dataset has only eight synthetic rows (five Good Match, three Poor
Match). The stratified 80/20 split yields six training rows and two test rows,
one from each class. Every metric and coefficient is therefore highly unstable
and cannot establish real-world model performance or suitability. The
development labels are rubric-based, and some feature columns have no
variation in this sample. Future model assessment needs a larger,
representative, quality-reviewed labeled dataset and a validation strategy
appropriate to repeated candidates/jobs before any deployment decision.
