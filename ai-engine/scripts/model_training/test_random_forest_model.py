import argparse
import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from scripts.model_training.train_logistic_regression import (
    CLASS_NAMES,
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    ID_COLUMN,
    TARGET_COLUMN,
    TrainingDataError,
)
from scripts.model_training.train_random_forest import (
    DEFAULT_MODEL_PATH,
    RandomForestTrainingError,
)


def read_feature_sample(
    dataset_path: Path,
    feature_columns: tuple[str, ...],
    record_id: str | None,
) -> tuple[str, np.ndarray]:
    with dataset_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise TrainingDataError("Feature dataset has no CSV header.")
        expected = {ID_COLUMN, TARGET_COLUMN, *feature_columns}
        missing_columns = sorted(expected - set(reader.fieldnames))
        if missing_columns:
            raise TrainingDataError(
                "Feature dataset is missing required columns: {}.".format(
                    ", ".join(missing_columns)
                )
            )
        rows = list(reader)

    if not rows:
        raise TrainingDataError("Feature dataset has no sample records.")
    if record_id is None:
        row = rows[0]
    else:
        row = next((item for item in rows if item.get(ID_COLUMN) == record_id), None)
        if row is None:
            raise TrainingDataError(
                "record_id {!r} was not found in {}.".format(record_id, dataset_path)
            )

    values = []
    for feature in feature_columns:
        raw_value = (row.get(feature) or "").strip()
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise TrainingDataError(
                "Record {!r} has invalid feature {!r}: {!r}.".format(
                    row.get(ID_COLUMN), feature, raw_value
                )
            ) from exc
        if not np.isfinite(value):
            raise TrainingDataError(
                "Record {!r} has a non-finite value for {!r}.".format(
                    row.get(ID_COLUMN), feature
                )
            )
        values.append(value)
    return row[ID_COLUMN], np.asarray([values], dtype=np.float64)


def predict_sample(
    model_path: Path = DEFAULT_MODEL_PATH,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    record_id: str | None = None,
) -> dict[str, Any]:
    if not model_path.is_file():
        raise RandomForestTrainingError(
            "Random Forest artifact is missing: {}. Run train_random_forest first.".format(
                model_path
            )
        )
    pipeline = joblib.load(model_path)
    feature_columns = tuple(getattr(pipeline, "feature_columns_", ()))
    metadata = getattr(pipeline, "model_metadata_", None)
    if feature_columns != FEATURE_COLUMNS:
        raise RandomForestTrainingError(
            "Saved model feature order {} does not match expected {}.".format(
                feature_columns, FEATURE_COLUMNS
            )
        )
    if not isinstance(metadata, dict) or metadata.get("target_column") != TARGET_COLUMN:
        raise RandomForestTrainingError(
            "Saved model is missing expected target metadata."
        )

    sample_id, sample = read_feature_sample(
        dataset_path,
        feature_columns,
        record_id,
    )
    prediction = int(pipeline.predict(sample)[0])
    probabilities = pipeline.predict_proba(sample)[0]
    classes = pipeline.named_steps["classifier"].classes_
    class_probability = {
        int(label): float(probabilities[index])
        for index, label in enumerate(classes)
    }
    return {
        "record_id": sample_id,
        "feature_order": list(feature_columns),
        "prediction": prediction,
        "prediction_label": CLASS_NAMES[prediction],
        "probability_good_match": class_probability[1],
        "probability_poor_match": class_probability[0],
        "disclaimer": (
            "Predicted probability is an experimental model score from a tiny "
            "synthetic dataset, not a guarantee of job selection or candidate suitability."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smoke-test the saved Random Forest using an actual feature row."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument(
        "--record-id",
        help="Record to test; defaults to the first actual feature row.",
    )
    args = parser.parse_args()

    try:
        result = predict_sample(args.model, args.dataset, args.record_id)
    except (TrainingDataError, RandomForestTrainingError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
