import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from scripts.dataset.common import AI_ENGINE_ROOT
from scripts.model_training.train_logistic_regression import (
    CLASS_NAMES,
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TrainingDataError,
    load_training_data,
)


DEFAULT_MODEL_PATH = (
    AI_ENGINE_ROOT / "data" / "models" / "random_forest_pipeline.joblib"
)
DEFAULT_REPORT_PATH = (
    AI_ENGINE_ROOT / "data" / "models" / "random_forest_evaluation.json"
)
DEFAULT_LOGISTIC_MODEL_PATH = (
    AI_ENGINE_ROOT / "data" / "models" / "logistic_regression_pipeline.joblib"
)

RANDOM_FOREST_CONFIG = {
    "n_estimators": 100,
    "random_state": 42,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
}


class RandomForestTrainingError(ValueError):
    pass


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("classifier", RandomForestClassifier(**RANDOM_FOREST_CONFIG)),
        ]
    )


def split_records(
    record_ids: list[str],
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if len(labels) < 5:
        raise RandomForestTrainingError(
            "At least 5 records are required for an 80/20 split; found {}.".format(
                len(labels)
            )
        )
    class_counts = Counter(labels.tolist())
    if min(class_counts.values()) < 2:
        raise RandomForestTrainingError(
            "Stratified splitting requires at least two records in each class; "
            "class counts are {}.".format(dict(class_counts))
        )
    indices = np.arange(len(labels))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )
    if len(train_indices) + len(test_indices) != len(record_ids):
        raise RandomForestTrainingError(
            "Train/test split dropped or duplicated input rows."
        )
    return train_indices, test_indices


def verify_logistic_split(
    record_ids: list[str],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    logistic_model_path: Path,
) -> dict[str, Any]:
    if not logistic_model_path.is_file():
        raise RandomForestTrainingError(
            "The saved Logistic Regression pipeline is required to verify the "
            "shared split: {}.".format(logistic_model_path)
        )
    logistic_pipeline = joblib.load(logistic_model_path)
    metadata = getattr(logistic_pipeline, "model_metadata_", None)
    if not isinstance(metadata, dict):
        raise RandomForestTrainingError(
            "Logistic Regression artifact has no model_metadata_; retrain Step 3 "
            "to produce split metadata."
        )
    if metadata.get("feature_columns") != list(FEATURE_COLUMNS):
        raise RandomForestTrainingError(
            "Logistic Regression feature order differs from the current feature schema."
        )
    if metadata.get("target_column") != TARGET_COLUMN:
        raise RandomForestTrainingError(
            "Logistic Regression target metadata does not match matching_label."
        )

    logistic_split = metadata.get("split")
    if not isinstance(logistic_split, dict):
        raise RandomForestTrainingError(
            "Logistic Regression metadata has no train/test split."
        )
    if (
        logistic_split.get("test_size") != 0.2
        or logistic_split.get("random_state") != 42
        or logistic_split.get("stratified") is not True
    ):
        raise RandomForestTrainingError(
            "Logistic Regression split configuration differs from the required "
            "test_size=0.20, random_state=42, stratify=y."
        )

    reproduced_train_ids = [record_ids[index] for index in train_indices]
    reproduced_test_ids = [record_ids[index] for index in test_indices]
    if logistic_split.get("training_record_ids") != reproduced_train_ids:
        raise RandomForestTrainingError(
            "Reproduced training record IDs do not match Logistic Regression metadata."
        )
    if logistic_split.get("test_record_ids") != reproduced_test_ids:
        raise RandomForestTrainingError(
            "Reproduced test record IDs do not match Logistic Regression metadata."
        )

    return {
        "matches_logistic_regression_split": True,
        "test_size": 0.20,
        "random_state": 42,
        "stratified": True,
        "training_record_ids": reproduced_train_ids,
        "test_record_ids": reproduced_test_ids,
    }


def train_and_evaluate(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    logistic_model_path: Path = DEFAULT_LOGISTIC_MODEL_PATH,
) -> dict[str, Any]:
    record_ids, X, y, data_checks = load_training_data(dataset_path)
    train_indices, test_indices = split_records(record_ids, y)
    split_metadata = verify_logistic_split(
        record_ids,
        train_indices,
        test_indices,
        logistic_model_path,
    )

    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test).astype(int)
    probabilities = pipeline.predict_proba(X_test)
    classes = pipeline.named_steps["classifier"].classes_
    good_match_index = int(np.where(classes == 1)[0][0])
    positive_probabilities = probabilities[:, good_match_index]
    confusion = confusion_matrix(y_test, predictions, labels=[0, 1])
    test_class_counts = Counter(y_test.tolist())

    model_metadata = {
        "model_type": "sklearn.ensemble.RandomForestClassifier",
        "pipeline_steps": ["median_imputer", "random_forest_classifier"],
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "class_labels": {str(label): name for label, name in CLASS_NAMES.items()},
        "dataset_path": str(dataset_path),
        "training_record_count": int(len(train_indices)),
        "test_record_count": int(len(test_indices)),
        "split": split_metadata,
        "random_forest": dict(RANDOM_FOREST_CONFIG),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    pipeline.feature_columns_ = tuple(FEATURE_COLUMNS)
    pipeline.model_metadata_ = model_metadata
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    classifier = pipeline.named_steps["classifier"]
    feature_importances = [
        {
            "feature": feature,
            "importance": float(importance),
        }
        for feature, importance in zip(
            FEATURE_COLUMNS, classifier.feature_importances_
        )
    ]
    feature_importances.sort(key=lambda item: item["importance"], reverse=True)

    report = {
        "created_at_utc": model_metadata["created_at_utc"],
        "dataset_path": str(dataset_path),
        "model_path": str(model_path),
        "dataset_size": int(len(y)),
        "feature_column_order": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "data_checks": data_checks,
        "training_sample_count": int(len(train_indices)),
        "testing_sample_count": int(len(test_indices)),
        "training_class_distribution": {
            str(label): int(count)
            for label, count in sorted(Counter(y_train.tolist()).items())
        },
        "testing_class_distribution": {
            str(label): int(count)
            for label, count in sorted(test_class_counts.items())
        },
        "split": split_metadata,
        "model_configuration": dict(RANDOM_FOREST_CONFIG),
        "evaluation": {
            "test_sample_count": int(len(y_test)),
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
            "roc_auc": None,
            "roc_auc_not_calculated_reason": (
                "Not calculated: the held-out test set contains only two rows "
                "(one from each class), which is too small for a meaningful ROC-AUC."
            ),
        },
        "held_out_predictions": [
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
        "confusion_matrix": {
            "labels": ["Poor Match (0)", "Good Match (1)"],
            "rows_actual_columns_predicted": confusion.tolist(),
            "true_negative": int(confusion[0, 0]),
            "false_positive": int(confusion[0, 1]),
            "false_negative": int(confusion[1, 0]),
            "true_positive": int(confusion[1, 1]),
        },
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[CLASS_NAMES[0], CLASS_NAMES[1]],
            zero_division=0,
            output_dict=True,
        ),
        "feature_importances": feature_importances,
        "feature_importance_note": (
            "Impurity-based tree feature importance describes how this fitted "
            "forest used features for its split decisions. It does not establish "
            "causation or real-world hiring importance."
        ),
        "limitations": [
            "The dataset has only 8 synthetic records and does not represent real candidates, jobs, or hiring outcomes.",
            "The held-out test set contains only 2 records (one per class); metrics are highly unstable and cannot establish generalization.",
            "Feature importances from this tiny sample are unreliable, sensitive to individual rows, and should not be interpreted as real-world hiring priorities.",
            "The model was not tuned; the test set was used only for the stated final evaluation.",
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
        description="Train and evaluate the Step 4 Random Forest pipeline."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--logistic-model",
        type=Path,
        default=DEFAULT_LOGISTIC_MODEL_PATH,
        help="Step 3 artifact used to verify identical train/test record IDs.",
    )
    args = parser.parse_args()

    try:
        report = train_and_evaluate(
            args.dataset,
            args.model,
            args.report,
            args.logistic_model,
        )
    except (TrainingDataError, RandomForestTrainingError) as exc:
        parser.error(str(exc))

    print("Dataset records: {}".format(report["dataset_size"]))
    print(
        "Train/test records: {}/{}".format(
            report["training_sample_count"], report["testing_sample_count"]
        )
    )
    print("Split matches Logistic Regression: {}".format(
        report["split"]["matches_logistic_regression_split"]
    ))
    for metric, value in report["evaluation"].items():
        if metric not in {"roc_auc_not_calculated_reason"}:
            print("{}: {}".format(metric, value))
    print("ROC-AUC: {}".format(
        report["evaluation"]["roc_auc_not_calculated_reason"]
    ))
    print("Confusion matrix [actual rows 0,1; predicted columns 0,1]:")
    for row in report["confusion_matrix"]["rows_actual_columns_predicted"]:
        print(row)
    print("Feature importances:")
    for item in report["feature_importances"]:
        print("  {}: {:.6f}".format(item["feature"], item["importance"]))
    print("Saved pipeline: {}".format(args.model))
    print("Evaluation report: {}".format(args.report))
    print("WARNING: two test samples are insufficient to estimate real-world performance.")


if __name__ == "__main__":
    main()
