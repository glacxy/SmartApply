import argparse
import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from scripts.dataset.common import AI_ENGINE_ROOT
from scripts.model_training.train_logistic_regression import (
    CLASS_NAMES,
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TrainingDataError,
    load_training_data,
)


MODELS_DIR = AI_ENGINE_ROOT / "data" / "models"
DEFAULT_LOGISTIC_MODEL_PATH = MODELS_DIR / "logistic_regression_pipeline.joblib"
DEFAULT_RANDOM_FOREST_MODEL_PATH = MODELS_DIR / "random_forest_pipeline.joblib"
DEFAULT_LOGISTIC_REPORT_PATH = MODELS_DIR / "logistic_regression_evaluation.json"
DEFAULT_RANDOM_FOREST_REPORT_PATH = MODELS_DIR / "random_forest_evaluation.json"
DEFAULT_OUTPUT_PATH = MODELS_DIR / "model_comparison.json"

MODEL_SPECS = {
    "Logistic Regression": {
        "metric_key": "metrics",
        "prediction_key": "held_out_record_predictions",
        "feature_report_key": "data_checks",
    },
    "Random Forest": {
        "metric_key": "evaluation",
        "prediction_key": "held_out_predictions",
        "feature_report_key": "data_checks",
    },
}
COMPARISON_METRICS = (
    ("accuracy", "accuracy"),
    ("precision_good_match", "precision_good_match"),
    ("recall_good_match", "recall_good_match"),
    ("f1_good_match", "f1_good_match"),
)


class ModelComparisonError(ValueError):
    pass


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ModelComparisonError("{} not found: {}.".format(label, path))
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelComparisonError(
            "{} is not valid JSON: {}.".format(label, path)
        ) from exc
    if not isinstance(value, dict):
        raise ModelComparisonError("{} must contain a JSON object.".format(label))
    return value


def _load_pipeline(path: Path, label: str) -> Any:
    if not path.is_file():
        raise ModelComparisonError("{} pipeline not found: {}.".format(label, path))
    try:
        pipeline = joblib.load(path)
    except (OSError, EOFError, ValueError, ImportError) as exc:
        raise ModelComparisonError(
            "Could not load {} pipeline from {}: {}.".format(label, path, exc)
        ) from exc
    if not hasattr(pipeline, "named_steps") or not hasattr(
        pipeline, "model_metadata_"
    ):
        raise ModelComparisonError(
            "{} artifact is not a saved SmartApply sklearn Pipeline with metadata.".format(
                label
            )
        )
    return pipeline


def _normalized_path(value: str | Path) -> str:
    return os.path.normcase(str(Path(value).resolve()))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_same_features_and_target(
    model_name: str,
    pipeline: Any,
    report: dict[str, Any],
) -> None:
    metadata = pipeline.model_metadata_
    pipeline_features = list(getattr(pipeline, "feature_columns_", ()))
    metadata_features = metadata.get("feature_columns")
    if (
        pipeline_features != list(FEATURE_COLUMNS)
        or metadata_features != list(FEATURE_COLUMNS)
    ):
        raise ModelComparisonError(
            "{} feature columns/order do not match the current feature schema.".format(
                model_name
            )
        )
    if metadata.get("target_column") != TARGET_COLUMN:
        raise ModelComparisonError(
            "{} target metadata is not {!r}.".format(model_name, TARGET_COLUMN)
        )
    if model_name == "Logistic Regression":
        report_features = report.get("data_checks", {}).get("feature_columns")
        report_target = metadata.get("target_column")
        classifier = pipeline.named_steps.get("classifier")
        if not isinstance(classifier, LogisticRegression):
            raise ModelComparisonError(
                "The Logistic Regression artifact does not contain LogisticRegression."
            )
    else:
        report_features = report.get("feature_column_order")
        report_target = report.get("target_column")
        classifier = pipeline.named_steps.get("classifier")
        if not isinstance(classifier, RandomForestClassifier):
            raise ModelComparisonError(
                "The Random Forest artifact does not contain RandomForestClassifier."
            )
    if report_features != list(FEATURE_COLUMNS):
        raise ModelComparisonError(
            "{} evaluation report feature order is inconsistent.".format(model_name)
        )
    if report_target != TARGET_COLUMN:
        raise ModelComparisonError(
            "{} evaluation report target is inconsistent.".format(model_name)
        )
    if list(classifier.classes_) != [0, 1]:
        raise ModelComparisonError(
            "{} classifier does not contain the expected binary classes 0 and 1.".format(
                model_name
            )
        )
    if metadata.get("class_labels") != {
        str(label): name for label, name in CLASS_NAMES.items()
    }:
        raise ModelComparisonError(
            "{} class label mapping is inconsistent.".format(model_name)
        )


def _metrics_from_predictions(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision_good_match": float(
            precision_score(actual, predicted, pos_label=1, zero_division=0)
        ),
        "recall_good_match": float(
            recall_score(actual, predicted, pos_label=1, zero_division=0)
        ),
        "f1_good_match": float(
            f1_score(actual, predicted, pos_label=1, zero_division=0)
        ),
    }


def _verify_report_predictions(
    model_name: str,
    report: dict[str, Any],
    current_test_ids: list[str],
    current_test_labels: np.ndarray,
    predicted: np.ndarray,
    probabilities_good_match: np.ndarray,
) -> None:
    prediction_key = MODEL_SPECS[model_name]["prediction_key"]
    stored_predictions = report.get(prediction_key)
    if not isinstance(stored_predictions, list):
        raise ModelComparisonError(
            "{} report has no {!r} array.".format(model_name, prediction_key)
        )
    stored_ids = [item.get("record_id") for item in stored_predictions]
    if stored_ids != current_test_ids:
        raise ModelComparisonError(
            "{} report test record IDs do not match the reproduced split.".format(
                model_name
            )
        )
    for index, item in enumerate(stored_predictions):
        if item.get("actual_label") != int(current_test_labels[index]):
            raise ModelComparisonError(
                "{} report has a changed actual label for {}.".format(
                    model_name, current_test_ids[index]
                )
            )
        if item.get("predicted_label") != int(predicted[index]):
            raise ModelComparisonError(
                "{} saved pipeline prediction for {} differs from its report.".format(
                    model_name, current_test_ids[index]
                )
            )
        probability = item.get("probability_good_match")
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not math.isclose(
                float(probability),
                float(probabilities_good_match[index]),
                rel_tol=1e-10,
                abs_tol=1e-10,
            )
        ):
            raise ModelComparisonError(
                "{} saved probability for {} differs from its report.".format(
                    model_name, current_test_ids[index]
                )
            )

    metrics_key = MODEL_SPECS[model_name]["metric_key"]
    stored_metrics = report.get(metrics_key)
    if not isinstance(stored_metrics, dict):
        raise ModelComparisonError(
            "{} report has no metrics object {!r}.".format(model_name, metrics_key)
        )
    expected_metrics = _metrics_from_predictions(
        current_test_labels,
        predicted,
    )
    for name, value in expected_metrics.items():
        stored_value = stored_metrics.get(name)
        if (
            isinstance(stored_value, bool)
            or not isinstance(stored_value, (int, float))
            or not math.isclose(
                float(stored_value),
                value,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ):
            raise ModelComparisonError(
                "{} saved {} metric does not match the persisted model's "
                "predictions.".format(model_name, name)
            )

    confusion_key = "confusion_matrix"
    stored_confusion = report.get(confusion_key, {}).get(
        "rows_actual_columns_predicted"
    )
    reproduced_confusion = confusion_matrix(
        current_test_labels,
        predicted,
        labels=[0, 1],
    ).tolist()
    if stored_confusion != reproduced_confusion:
        raise ModelComparisonError(
            "{} saved confusion matrix does not match its pipeline predictions.".format(
                model_name
            )
        )


def compare_models(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    logistic_model_path: Path = DEFAULT_LOGISTIC_MODEL_PATH,
    random_forest_model_path: Path = DEFAULT_RANDOM_FOREST_MODEL_PATH,
    logistic_report_path: Path = DEFAULT_LOGISTIC_REPORT_PATH,
    random_forest_report_path: Path = DEFAULT_RANDOM_FOREST_REPORT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    try:
        record_ids, X, y, data_checks = load_training_data(dataset_path)
    except TrainingDataError as exc:
        raise ModelComparisonError(
            "Current feature dataset failed validation: {}.".format(exc)
        ) from exc

    logistic_pipeline = _load_pipeline(logistic_model_path, "Logistic Regression")
    forest_pipeline = _load_pipeline(random_forest_model_path, "Random Forest")
    logistic_report = _read_json(logistic_report_path, "Logistic Regression report")
    forest_report = _read_json(random_forest_report_path, "Random Forest report")

    pipelines = {
        "Logistic Regression": logistic_pipeline,
        "Random Forest": forest_pipeline,
    }
    reports = {
        "Logistic Regression": logistic_report,
        "Random Forest": forest_report,
    }
    for model_name in pipelines:
        _assert_same_features_and_target(
            model_name, pipelines[model_name], reports[model_name]
        )

    current_dataset_path = _normalized_path(dataset_path)
    dataset_paths_match = True
    model_paths = {
        "Logistic Regression": logistic_model_path,
        "Random Forest": random_forest_model_path,
    }
    for model_name in pipelines:
        pipeline_dataset = pipelines[model_name].model_metadata_.get("dataset_path")
        report_dataset = reports[model_name].get("dataset_path")
        if (
            not isinstance(pipeline_dataset, str)
            or not isinstance(report_dataset, str)
            or _normalized_path(pipeline_dataset) != current_dataset_path
            or _normalized_path(report_dataset) != current_dataset_path
        ):
            dataset_paths_match = False
            raise ModelComparisonError(
                "{} artifact/report dataset path does not match the supplied "
                "feature dataset.".format(model_name)
            )
        report_model_path = reports[model_name].get("model_path")
        if (
            not isinstance(report_model_path, str)
            or _normalized_path(report_model_path)
            != _normalized_path(model_paths[model_name])
        ):
            raise ModelComparisonError(
                "{} evaluation report does not refer to the supplied model artifact.".format(
                    model_name
                )
            )

    logistic_hash = logistic_pipeline.model_metadata_.get("dataset_sha256")
    current_hash = _sha256_file(dataset_path)
    logistic_hash_matches = logistic_hash == current_hash
    if not logistic_hash_matches:
        raise ModelComparisonError(
            "Current feature dataset SHA-256 does not match the Logistic Regression "
            "artifact metadata."
        )
    forest_hash = forest_pipeline.model_metadata_.get("dataset_sha256")
    forest_hash_available = isinstance(forest_hash, str) and bool(forest_hash)
    forest_hash_matches = forest_hash == current_hash if forest_hash_available else None
    if forest_hash_available and not forest_hash_matches:
        raise ModelComparisonError(
            "Current feature dataset SHA-256 does not match the Random Forest "
            "artifact metadata."
        )

    logistic_split = logistic_pipeline.model_metadata_.get("split")
    forest_split = forest_pipeline.model_metadata_.get("split")
    if not isinstance(logistic_split, dict) or not isinstance(forest_split, dict):
        raise ModelComparisonError("A saved model is missing split metadata.")
    if (
        logistic_split.get("test_size") != 0.2
        or logistic_split.get("random_state") != 42
        or logistic_split.get("stratified") is not True
    ):
        raise ModelComparisonError(
            "Logistic Regression split configuration differs from the expected split."
        )
    if (
        forest_split.get("test_size") != 0.2
        or forest_split.get("random_state") != 42
        or forest_split.get("stratified") is not True
        or forest_split.get("matches_logistic_regression_split") is not True
    ):
        raise ModelComparisonError(
            "Random Forest split configuration differs from the expected split."
        )
    if (
        logistic_split.get("training_record_ids")
        != forest_split.get("training_record_ids")
        or logistic_split.get("test_record_ids") != forest_split.get("test_record_ids")
    ):
        raise ModelComparisonError(
            "Saved models do not have identical train/test record IDs."
        )
    forest_report_split = forest_report.get("split")
    if not isinstance(forest_report_split, dict):
        raise ModelComparisonError(
            "Random Forest evaluation report is missing split metadata."
        )
    if (
        forest_report_split.get("training_record_ids")
        != forest_split.get("training_record_ids")
        or forest_report_split.get("test_record_ids") != forest_split.get("test_record_ids")
    ):
        raise ModelComparisonError(
            "Random Forest evaluation report split IDs do not match its saved pipeline."
        )

    indices = np.arange(len(y))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    reproduced_train_ids = [record_ids[index] for index in train_indices]
    reproduced_test_ids = [record_ids[index] for index in test_indices]
    if (
        logistic_split.get("training_record_ids") != reproduced_train_ids
        or logistic_split.get("test_record_ids") != reproduced_test_ids
    ):
        raise ModelComparisonError(
            "Saved split record IDs differ from the split reproduced from the "
            "current dataset."
        )

    expected_class_distribution = data_checks["class_distribution"]
    for model_name, report in reports.items():
        report_counts = report.get("data_checks", {}).get("class_distribution")
        if report_counts != expected_class_distribution:
            raise ModelComparisonError(
                "{} report class distribution differs from the current dataset.".format(
                    model_name
                )
            )
        metadata = pipelines[model_name].model_metadata_
        if (
            metadata.get("training_record_count") != len(reproduced_train_ids)
            or metadata.get("test_record_count") != len(reproduced_test_ids)
        ):
            raise ModelComparisonError(
                "{} pipeline train/test counts differ from the reproduced split.".format(
                    model_name
                )
            )
        if model_name == "Logistic Regression":
            report_train_count = report.get("training_record_count")
            report_test_count = report.get("test_record_count")
        else:
            report_train_count = report.get("training_sample_count")
            report_test_count = report.get("testing_sample_count")
        if (
            report_train_count != len(reproduced_train_ids)
            or report_test_count != len(reproduced_test_ids)
        ):
            raise ModelComparisonError(
                "{} evaluation report train/test counts differ from the reproduced split.".format(
                    model_name
                )
            )
        if report.get("dataset_size") != len(record_ids):
            raise ModelComparisonError(
                "{} report dataset size differs from the current dataset.".format(
                    model_name
                )
            )

    current_test_labels = y[test_indices]
    current_test_X = X[test_indices]
    expected_training_distribution = {
        str(label): int(count)
        for label, count in sorted(Counter(y[train_indices].tolist()).items())
    }
    expected_test_distribution = {
        str(label): int(count)
        for label, count in sorted(Counter(current_test_labels.tolist()).items())
    }
    for model_name, report in reports.items():
        if report.get("training_class_distribution") != expected_training_distribution:
            raise ModelComparisonError(
                "{} report training class distribution differs from the current split.".format(
                    model_name
                )
            )
        test_distribution_key = (
            "test_class_distribution"
            if model_name == "Logistic Regression"
            else "testing_class_distribution"
        )
        if report.get(test_distribution_key) != expected_test_distribution:
            raise ModelComparisonError(
                "{} report test class distribution differs from the current split.".format(
                    model_name
                )
            )

    model_outputs = {}
    for model_name, pipeline in pipelines.items():
        prediction = pipeline.predict(current_test_X).astype(int)
        probabilities = pipeline.predict_proba(current_test_X)
        classes = pipeline.named_steps["classifier"].classes_
        positive_index = int(np.where(classes == 1)[0][0])
        positive_probabilities = probabilities[:, positive_index]
        _verify_report_predictions(
            model_name,
            reports[model_name],
            reproduced_test_ids,
            current_test_labels,
            prediction,
            positive_probabilities,
        )
        model_outputs[model_name] = {
            "predictions": prediction,
            "probabilities_good_match": positive_probabilities,
            "metrics": _metrics_from_predictions(current_test_labels, prediction),
            "confusion_matrix": confusion_matrix(
                current_test_labels, prediction, labels=[0, 1]
            ).tolist(),
        }

    comparison_table = []
    for metric_label, metric_key in COMPARISON_METRICS:
        logistic_value = model_outputs["Logistic Regression"]["metrics"][metric_key]
        forest_value = model_outputs["Random Forest"]["metrics"][metric_key]
        comparison_table.append(
            {
                "metric": metric_label,
                "test_sample_count": int(len(test_indices)),
                "logistic_regression": logistic_value,
                "random_forest": forest_value,
                "random_forest_minus_logistic_regression": (
                    forest_value - logistic_value
                ),
            }
        )

    prediction_comparison = []
    for index, record_id in enumerate(reproduced_test_ids):
        logistic_prediction = int(
            model_outputs["Logistic Regression"]["predictions"][index]
        )
        forest_prediction = int(model_outputs["Random Forest"]["predictions"][index])
        logistic_probability = float(
            model_outputs["Logistic Regression"]["probabilities_good_match"][index]
        )
        forest_probability = float(
            model_outputs["Random Forest"]["probabilities_good_match"][index]
        )
        prediction_comparison.append(
            {
                "record_id": record_id,
                "actual_label": int(current_test_labels[index]),
                "actual_name": CLASS_NAMES[int(current_test_labels[index])],
                "logistic_regression_prediction": logistic_prediction,
                "logistic_regression_probability_good_match": logistic_probability,
                "random_forest_prediction": forest_prediction,
                "random_forest_probability_good_match": forest_probability,
                "same_predicted_class": logistic_prediction == forest_prediction,
                "random_forest_minus_logistic_probability": (
                    forest_probability - logistic_probability
                ),
            }
        )

    logistic_pipeline_classifier = logistic_pipeline.named_steps["classifier"]
    logistic_coefficients = [
        {
            "feature": feature,
            "coefficient": float(coefficient),
        }
        for feature, coefficient in zip(
            FEATURE_COLUMNS,
            logistic_pipeline_classifier.coef_[0],
        )
    ]
    forest_importances = forest_report.get("feature_importances")
    if not isinstance(forest_importances, list) or {
        item.get("feature") for item in forest_importances if isinstance(item, dict)
    } != set(FEATURE_COLUMNS):
        raise ModelComparisonError(
            "Random Forest report feature importances do not cover the expected features."
        )

    current_class_distribution = {
        str(label): int(count) for label, count in sorted(Counter(y.tolist()).items())
    }
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(dataset_path),
            "record_count": len(record_ids),
            "class_distribution": current_class_distribution,
            "sha256": current_hash,
            "synthetic_data_warning": (
                "The dataset has only 8 synthetic records and is not representative "
                "of real candidates, jobs, or hiring outcomes."
            ),
        },
        "verification": {
            "artifacts_and_reports_loaded": True,
            "feature_columns_match": True,
            "target_column_matches": True,
            "binary_label_mapping_matches": True,
            "model_dataset_paths_match_current_dataset": dataset_paths_match,
            "logistic_regression_dataset_sha256_matches": logistic_hash_matches,
            "random_forest_dataset_sha256_available": forest_hash_available,
            "random_forest_dataset_sha256_matches": forest_hash_matches,
            "same_train_test_record_ids": True,
            "train_test_ids_match_reproduced_split": True,
            "current_target_distributions_match_reports": True,
            "saved_predictions_and_metrics_reproduced": True,
        },
        "split": {
            "test_size": 0.20,
            "random_state": 42,
            "stratified": True,
            "training_sample_count": len(train_indices),
            "testing_sample_count": len(test_indices),
            "training_record_ids": reproduced_train_ids,
            "test_record_ids": reproduced_test_ids,
            "training_class_distribution": {
                str(label): int(count)
                for label, count in sorted(
                    Counter(y[train_indices].tolist()).items()
                )
            },
            "test_class_distribution": {
                str(label): int(count)
                for label, count in sorted(
                    Counter(current_test_labels.tolist()).items()
                )
            },
        },
        "comparison_table": comparison_table,
        "confusion_matrices": {
            "axis_order": "rows=actual [0,1], columns=predicted [0,1]",
            "labels": ["Poor Match (0)", "Good Match (1)"],
            "logistic_regression": model_outputs["Logistic Regression"][
                "confusion_matrix"
            ],
            "random_forest": model_outputs["Random Forest"]["confusion_matrix"],
        },
        "prediction_comparison": {
            "records": prediction_comparison,
            "predicted_class_disagreement_count": sum(
                not item["same_predicted_class"] for item in prediction_comparison
            ),
            "explanation": (
                "For this split, both models predict the same class for both test "
                "records: both correctly predict the Good Match and both classify "
                "the Poor Match as Good Match. Their predicted probabilities differ."
            ),
        },
        "model_interpretations": {
            "logistic_regression_coefficients": logistic_coefficients,
            "random_forest_feature_importances": forest_importances,
            "interpretation_note": (
                "Logistic Regression coefficients are signed changes in log-odds "
                "per standardized feature unit. Random Forest impurity-based "
                "importances are non-negative split-contribution summaries. They "
                "are different quantities and must not be compared as equivalent "
                "magnitudes or causal effects."
            ),
        },
        "conclusion": (
            "No reliable real-world winning model can be declared from these results. "
            "The 2-row test set makes every metric unstable; this is a descriptive "
            "comparison of saved experimental artifacts only."
        ),
        "limitations": [
            "Only 8 records are available, and every record is synthetic.",
            "The held-out test set contains only 2 records (one per class), so metric differences are not reliable.",
            "The Random Forest artifact does not store a dataset SHA-256; its saved dataset path, class counts, feature schema, exact split IDs, and predictions were checked against the current dataset, but byte-for-byte training-data identity cannot be independently proven from that artifact.",
            "Logistic Regression and Random Forest interpretation values have different definitions and are not directly comparable.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the existing saved Logistic Regression and Random Forest artifacts."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--logistic-model", type=Path, default=DEFAULT_LOGISTIC_MODEL_PATH)
    parser.add_argument(
        "--random-forest-model",
        type=Path,
        default=DEFAULT_RANDOM_FOREST_MODEL_PATH,
    )
    parser.add_argument(
        "--logistic-report", type=Path, default=DEFAULT_LOGISTIC_REPORT_PATH
    )
    parser.add_argument(
        "--random-forest-report",
        type=Path,
        default=DEFAULT_RANDOM_FOREST_REPORT_PATH,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    try:
        report = compare_models(
            args.dataset,
            args.logistic_model,
            args.random_forest_model,
            args.logistic_report,
            args.random_forest_report,
            args.output,
        )
    except ModelComparisonError as exc:
        parser.error(str(exc))

    print("Compared saved artifacts; neither model was retrained.")
    print(
        "Dataset: {} records; test set: {} records.".format(
            report["dataset"]["record_count"],
            report["split"]["testing_sample_count"],
        )
    )
    for row in report["comparison_table"]:
        print(
            "{} (n={}): LR={:.3f}, RF={:.3f}".format(
                row["metric"],
                row["test_sample_count"],
                row["logistic_regression"],
                row["random_forest"],
            )
        )
    print(
        "Test predictions disagree on {} record(s).".format(
            report["prediction_comparison"]["predicted_class_disagreement_count"]
        )
    )
    print("Comparison report: {}".format(args.output))
    print("WARNING: the test set has only two synthetic records; results are unstable.")


if __name__ == "__main__":
    main()
