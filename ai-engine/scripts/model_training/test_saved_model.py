import argparse
import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from scripts.model_training.train_logistic_regression import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TrainingDataError,
)


def load_sample(
    dataset_path: Path,
    record_id: str | None,
    feature_columns: tuple[str, ...],
) -> tuple[str, np.ndarray]:
    with dataset_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise TrainingDataError("Feature dataset has no CSV header.")
        required = {"record_id", TARGET_COLUMN, *feature_columns}
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise TrainingDataError(
                "Feature dataset is missing required column(s): {}.".format(
                    ", ".join(missing)
                )
            )
        rows = list(reader)

    if not rows:
        raise TrainingDataError("Feature dataset contains no sample rows.")
    selected = None
    if record_id is None:
        selected = rows[0]
    else:
        selected = next(
            (row for row in rows if row.get("record_id") == record_id),
            None,
        )
        if selected is None:
            raise TrainingDataError(
                "record_id {!r} was not found in {}.".format(record_id, dataset_path)
            )
    values = []
    for column in feature_columns:
        raw = (selected.get(column) or "").strip()
        try:
            value = float(raw)
        except ValueError as exc:
            raise TrainingDataError(
                "Sample {!r} has invalid feature {!r}: {!r}.".format(
                    selected.get("record_id"), column, raw
                )
            ) from exc
        if not np.isfinite(value):
            raise TrainingDataError(
                "Sample {!r} has non-finite feature {!r}.".format(
                    selected.get("record_id"), column
                )
            )
        values.append(value)
    return selected["record_id"], np.asarray([values], dtype=np.float64)


def predict_sample(
    model_path: Path = DEFAULT_MODEL_PATH,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    record_id: str | None = None,
) -> dict[str, Any]:
    if not model_path.is_file():
        raise TrainingDataError(
            "Saved model does not exist: {}. Run train_logistic_regression first.".format(
                model_path
            )
        )
    pipeline = joblib.load(model_path)
    feature_columns = tuple(getattr(pipeline, "feature_columns_", ()))
    if feature_columns != FEATURE_COLUMNS:
        raise TrainingDataError(
            "Saved model feature order {} does not match expected {}.".format(
                feature_columns, FEATURE_COLUMNS
            )
        )
    sample_id, sample = load_sample(dataset_path, record_id, feature_columns)
    prediction = int(pipeline.predict(sample)[0])
    probabilities = pipeline.predict_proba(sample)[0]
    classes = pipeline.named_steps["classifier"].classes_
    good_match_index = int(np.where(classes == 1)[0][0])

    result = {
        "record_id": sample_id,
        "feature_order": list(feature_columns),
        "prediction": prediction,
        "prediction_label": "Good Match" if prediction == 1 else "Poor Match",
        "probability_good_match": float(probabilities[good_match_index]),
        "probability_poor_match": float(
            probabilities[int(np.where(classes == 0)[0][0])]
        ),
        "disclaimer": (
            "Predicted probability is a model score from a tiny synthetic dataset, "
            "not a guarantee of job selection or actual candidate suitability."
        ),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smoke-test the saved pipeline using an actual feature CSV row."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument(
        "--record-id",
        help="Feature record to test (defaults to the first actual feature row).",
    )
    args = parser.parse_args()
    try:
        result = predict_sample(args.model, args.dataset, args.record_id)
    except TrainingDataError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
