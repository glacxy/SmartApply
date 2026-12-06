import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts.dataset.common import AI_ENGINE_ROOT


DEFAULT_DATASET_PATH = (
    AI_ENGINE_ROOT / "data" / "processed" / "feature_dataset.csv"
)
DEFAULT_MODEL_PATH = (
    AI_ENGINE_ROOT / "data" / "models" / "logistic_regression_pipeline.joblib"
)
DEFAULT_REPORT_PATH = (
    AI_ENGINE_ROOT / "data" / "models" / "logistic_regression_evaluation.json"
)

ID_COLUMN = "record_id"
TARGET_COLUMN = "matching_label"
FEATURE_COLUMNS = (
    "semantic_similarity",
    "skills_overlap",
    "required_skills_coverage",
    "experience_difference",
    "experience_available",
    "education_match",
    "education_available",
)
EXPECTED_COLUMNS = (ID_COLUMN,) + FEATURE_COLUMNS + (TARGET_COLUMN,)
CLASS_NAMES = {0: "Poor Match", 1: "Good Match"}


class TrainingDataError(ValueError):
    pass


def load_training_data(
    dataset_path: Path,
) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, Any]]:
    if not dataset_path.is_file():
        raise TrainingDataError(
            "Feature dataset does not exist: {}.".format(dataset_path)
        )

    with dataset_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise TrainingDataError("Feature dataset has no CSV header.")
        if reader.fieldnames != list(EXPECTED_COLUMNS):
            raise TrainingDataError(
                "Feature dataset columns are {}, expected exactly {}. "
                "Unexpected columns could introduce leakage.".format(
                    reader.fieldnames, list(EXPECTED_COLUMNS)
                )
            )
        rows = list(reader)

    if not rows:
        raise TrainingDataError("Feature dataset contains no records.")

    record_ids = []
    feature_rows = []
    labels = []
    exact_rows = Counter()
    id_counts = Counter()
    missing_by_feature = {column: 0 for column in FEATURE_COLUMNS}

    for row_number, row in enumerate(rows, start=2):
        record_id = (row.get(ID_COLUMN) or "").strip()
        if not record_id:
            raise TrainingDataError(
                "Row {} is missing required record_id.".format(row_number)
            )
        record_ids.append(record_id)
        id_counts[record_id] += 1
        exact_rows[tuple(row.get(column, "") for column in EXPECTED_COLUMNS)] += 1

        values = []
        for column in FEATURE_COLUMNS:
            raw_value = (row.get(column) or "").strip()
            if not raw_value:
                missing_by_feature[column] += 1
                values.append(np.nan)
                continue
            try:
                value = float(raw_value)
            except ValueError as exc:
                raise TrainingDataError(
                    "Row {} has a non-numeric value in feature {!r}: {!r}.".format(
                        row_number, column, raw_value
                    )
                ) from exc
            if not math.isfinite(value):
                raise TrainingDataError(
                    "Row {} has a non-finite value in feature {!r}.".format(
                        row_number, column
                    )
                )
            values.append(value)
        feature_rows.append(values)

        raw_label = (row.get(TARGET_COLUMN) or "").strip()
        if raw_label not in {"0", "1"}:
            raise TrainingDataError(
                "Row {} has invalid matching_label {!r}; expected 0 or 1.".format(
                    row_number, raw_label
                )
            )
        labels.append(int(raw_label))

    duplicate_ids = [record_id for record_id, count in id_counts.items() if count > 1]
    if duplicate_ids:
        raise TrainingDataError(
            "Duplicate record_id values found: {}.".format(", ".join(duplicate_ids))
        )
    duplicate_records = sum(count - 1 for count in exact_rows.values() if count > 1)
    if duplicate_records:
        raise TrainingDataError(
            "Found {} duplicate feature records; remove/resolve duplicates before training.".format(
                duplicate_records
            )
        )

    X = np.asarray(feature_rows, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if np.isinf(X).any():
        raise TrainingDataError("Features contain infinite values.")
    if any(np.isnan(X).all(axis=0)):
        empty_columns = [
            FEATURE_COLUMNS[index]
            for index in np.where(np.isnan(X).all(axis=0))[0]
        ]
        raise TrainingDataError(
            "Features are entirely missing for column(s): {}.".format(
                ", ".join(empty_columns)
            )
        )
    if set(np.unique(y)) != {0, 1}:
        raise TrainingDataError(
            "Training requires both target classes 0 and 1; found {}.".format(
                sorted(set(np.unique(y).tolist()))
            )
        )

    data_checks = {
        "record_count": len(rows),
        "feature_columns": list(FEATURE_COLUMNS),
        "id_excluded_from_features": ID_COLUMN not in FEATURE_COLUMNS,
        "target_excluded_from_features": TARGET_COLUMN not in FEATURE_COLUMNS,
        "numeric_feature_dtype": str(X.dtype),
        "missing_values_by_feature": missing_by_feature,
        "duplicate_record_count": duplicate_records,
        "duplicate_record_id_count": len(duplicate_ids),
        "class_distribution": {
            str(label): int(count) for label, count in sorted(Counter(labels).items())
        },
        "target_classes": sorted(set(labels)),
    }
    return record_ids, X, y, data_checks


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    solver="liblinear",
                    random_state=42,
                    max_iter=1000,
                    C=1.0,
                    class_weight=None,
                ),
            ),
        ]
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_and_evaluate(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    record_ids, X, y, data_checks = load_training_data(dataset_path)
    if len(y) < 5:
        raise TrainingDataError(
            "At least 5 records are required for an 80/20 stratified split; "
            "found {}.".format(len(y))
        )
    class_counts = Counter(y.tolist())
    if min(class_counts.values()) < 2:
        raise TrainingDataError(
            "Stratified splitting requires at least two records in each class; "
            "class counts are {}.".format(dict(class_counts))
        )

    indices = np.arange(len(y))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test).astype(int)
    probabilities = pipeline.predict_proba(X_test)
    classes = pipeline.named_steps["classifier"].classes_
    positive_class_index = int(np.where(classes == 1)[0][0])
    positive_probabilities = probabilities[:, positive_class_index]

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    test_class_counts = Counter(y_test.tolist())
    roc_auc = None
    roc_auc_reason = None
    if all(test_class_counts.get(label, 0) >= 2 for label in (0, 1)):
        roc_auc = float(roc_auc_score(y_test, positive_probabilities))
    else:
        roc_auc_reason = (
            "Not calculated: held-out test data has fewer than two observations "
            "from each class, making ROC-AUC too unstable to interpret."
        )

    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["classifier"]
    coefficients = classifier.coef_[0]
    coefficient_details = [
        {
            "feature": feature,
            "coefficient": float(coefficient),
            "absolute_magnitude": float(abs(coefficient)),
            "direction": "positive" if coefficient > 0 else (
                "negative" if coefficient < 0 else "zero"
            ),
            "training_mean": float(scaler.mean_[index]),
            "training_scale": float(scaler.scale_[index]),
        }
        for index, (feature, coefficient) in enumerate(
            zip(FEATURE_COLUMNS, coefficients)
        )
    ]
    coefficient_details.sort(
        key=lambda item: item["absolute_magnitude"], reverse=True
    )
    pipeline.feature_columns_ = tuple(FEATURE_COLUMNS)

    created_at = datetime.now(timezone.utc).isoformat()
    model_metadata = {
        "model_type": "sklearn.linear_model.LogisticRegression",
        "pipeline_steps": ["median_imputer", "standard_scaler", "logistic_regression"],
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "class_labels": {str(key): value for key, value in CLASS_NAMES.items()},
        "dataset_path": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "training_record_count": int(len(train_indices)),
        "test_record_count": int(len(test_indices)),
        "split": {
            "test_size": 0.2,
            "random_state": 42,
            "stratified": True,
            "training_record_ids": [record_ids[index] for index in train_indices],
            "test_record_ids": [record_ids[index] for index in test_indices],
        },
        "logistic_regression": {
            "solver": "liblinear",
            "random_state": 42,
            "max_iter": 1000,
            "C": 1.0,
            "penalty": "l2",
            "class_weight": None,
            "decision_threshold": 0.5,
        },
        "created_at_utc": created_at,
    }
    pipeline.model_metadata_ = model_metadata
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_good_match": float(
            precision_score(y_test, predictions, pos_label=1, zero_division=0)
        ),
        "recall_good_match": float(
            recall_score(y_test, predictions, pos_label=1, zero_division=0)
        ),
        "f1_good_match": float(
            f1_score(y_test, predictions, pos_label=1, zero_division=0)
        ),
        "roc_auc": roc_auc,
        "roc_auc_not_calculated_reason": roc_auc_reason,
    }
    report = {
        "created_at_utc": created_at,
        "dataset_path": str(dataset_path),
        "model_path": str(model_path),
        "dataset_size": int(len(y)),
        "data_checks": data_checks,
        "training_record_count": int(len(train_indices)),
        "test_record_count": int(len(test_indices)),
        "training_class_distribution": {
            str(label): int(count)
            for label, count in sorted(Counter(y_train.tolist()).items())
        },
        "test_class_distribution": {
            str(label): int(count)
            for label, count in sorted(test_class_counts.items())
        },
        "held_out_record_predictions": [
            {
                "record_id": record_ids[index],
                "actual_label": int(y[index]),
                "predicted_label": int(prediction),
                "probability_good_match": float(probability),
            }
            for index, prediction, probability in zip(
                test_indices, predictions, positive_probabilities
            )
        ],
        "metrics": metrics,
        "confusion_matrix": {
            "labels": ["Poor Match (0)", "Good Match (1)"],
            "rows_actual_columns_predicted": cm.tolist(),
            "true_negative": int(cm[0, 0]),
            "false_positive": int(cm[0, 1]),
            "false_negative": int(cm[1, 0]),
            "true_positive": int(cm[1, 1]),
        },
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[CLASS_NAMES[0], CLASS_NAMES[1]],
            zero_division=0,
            output_dict=True,
        ),
        "coefficient_interpretation": {
            "intercept": float(classifier.intercept_[0]),
            "features_sorted_by_absolute_coefficient": coefficient_details,
            "note": (
                "Coefficients are for standardized inputs, are conditional model "
                "associations, and do not establish causal effects."
            ),
        },
        "limitations": [
            "The dataset contains only 8 synthetic records and is not representative of real candidates or hiring outcomes.",
            "The held-out test set contains only 2 records (one per class); all metrics are highly unstable and cannot establish generalization.",
            "The small dataset makes coefficient estimates highly sensitive to individual rows and correlated features.",
            "No class weighting was applied because the observed 5:3 class distribution is only mildly imbalanced and the sample is too small to justify resampling or weighting.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a binary Logistic Regression pipeline."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    try:
        report = train_and_evaluate(args.dataset, args.model, args.report)
    except TrainingDataError as exc:
        parser.error(str(exc))

    print("Dataset records: {}".format(report["dataset_size"]))
    print(
        "Train/test records: {}/{}".format(
            report["training_record_count"], report["test_record_count"]
        )
    )
    for metric, value in report["metrics"].items():
        if metric.endswith("_reason"):
            if value:
                print("ROC-AUC: {}".format(value))
        else:
            print("{}: {}".format(metric, value))
    print("Confusion matrix [actual rows 0,1; predicted cols 0,1]:")
    for row in report["confusion_matrix"]["rows_actual_columns_predicted"]:
        print(row)
    print("Saved pipeline: {}".format(args.model))
    print("Evaluation report: {}".format(args.report))
    print("WARNING: metrics are highly unstable on this 8-row synthetic dataset.")


if __name__ == "__main__":
    main()
