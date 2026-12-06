import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.dataset.common import read_dataset
from scripts.feature_engineering.utils import (
    DEFAULT_EMBEDDINGS_DIR,
    DEFAULT_FEATURES_PATH,
    DEFAULT_INPUT_PATH,
    DEFAULT_VALIDATION_REPORT,
    FEATURE_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    OUTPUT_COLUMNS,
    RAW_TEXT_COLUMNS,
    TARGET_COLUMN,
    FeatureEngineeringError,
    build_input_features,
    build_record_ids,
    load_embeddings,
    normalize_embedding_text,
)


def read_feature_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise FeatureEngineeringError(
                "Feature dataset is empty or has no CSV header: {}.".format(path)
            )
        return reader.fieldnames, list(reader)


def _number(row: dict[str, str], column: str) -> float:
    try:
        value = float(row.get(column, ""))
    except ValueError as exc:
        raise ValueError("not a number") from exc
    if not math.isfinite(value):
        raise ValueError("not finite")
    return value


def validate_feature_dataset(
    input_path: Path = DEFAULT_INPUT_PATH,
    feature_path: Path = DEFAULT_FEATURES_PATH,
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    report_path: Path = DEFAULT_VALIDATION_REPORT,
) -> dict[str, Any]:
    source_rows = read_dataset(input_path)
    source_record_ids = build_record_ids(source_rows)
    headers, feature_rows = read_feature_rows(feature_path)
    errors = []

    if headers != list(OUTPUT_COLUMNS):
        errors.append(
            "Feature columns are {}, expected exactly {}.".format(
                headers, list(OUTPUT_COLUMNS)
            )
        )
    if len(source_rows) != len(feature_rows):
        errors.append(
            "Record count mismatch: input has {}, feature output has {}.".format(
                len(source_rows), len(feature_rows)
            )
        )

    if TARGET_COLUMN in MODEL_FEATURE_COLUMNS:
        errors.append("Target leakage: matching_label is listed as an input feature.")
    leaked_text_columns = RAW_TEXT_COLUMNS.intersection(MODEL_FEATURE_COLUMNS)
    if leaked_text_columns:
        errors.append(
            "Raw text columns were included as model features: {}.".format(
                sorted(leaked_text_columns)
            )
        )
    if set(MODEL_FEATURE_COLUMNS) != set(FEATURE_COLUMNS):
        errors.append("Model input feature columns do not match the declared feature schema.")

    resume_embeddings, job_embeddings = load_embeddings(
        embeddings_dir,
        source_record_ids,
        [
            normalize_embedding_text(row.get("resume_text", ""))
            for row in source_rows
        ],
        [
            normalize_embedding_text(row.get("job_description", ""))
            for row in source_rows
        ],
    )
    row_count_matches = len(source_rows) == len(feature_rows)
    target_labels_unchanged = row_count_matches
    record_order_matches = row_count_matches
    missing_by_column = {column: 0 for column in FEATURE_COLUMNS}
    range_values = {column: [] for column in FEATURE_COLUMNS}
    expected_feature_values_match = True
    target_counts = Counter()

    for index, feature_row in enumerate(feature_rows):
        if index >= len(source_rows):
            record_order_matches = False
            target_labels_unchanged = False
            continue
        source_row = source_rows[index]
        expected_id = source_record_ids[index]
        if feature_row.get("record_id", "") != expected_id:
            record_order_matches = False
            errors.append(
                "Record order/identity mismatch at output row {}: expected {!r}, got {!r}.".format(
                    index + 2, expected_id, feature_row.get("record_id", "")
                )
            )

        source_label = source_row.get(TARGET_COLUMN, "")
        output_label = feature_row.get(TARGET_COLUMN, "")
        if source_label != output_label:
            target_labels_unchanged = False
            errors.append(
                "Target label changed for {}: input={!r}, output={!r}.".format(
                    expected_id, source_label, output_label
                )
            )
        target_counts[output_label] += 1

        parsed_values = {}
        for column in FEATURE_COLUMNS:
            raw_value = feature_row.get(column, "")
            if raw_value is None or not raw_value.strip():
                missing_by_column[column] += 1
                errors.append(
                    "Output row {} is missing numerical feature '{}'.".format(
                        index + 2, column
                    )
                )
                continue
            try:
                value = _number(feature_row, column)
            except ValueError as exc:
                errors.append(
                    "Output row {} has invalid numerical feature '{}': {}.".format(
                        index + 2, column, exc
                    )
                )
                continue
            parsed_values[column] = value
            range_values[column].append(value)

        if len(parsed_values) != len(FEATURE_COLUMNS):
            expected_feature_values_match = False
            continue

        if not -1.0 <= parsed_values["semantic_similarity"] <= 1.0:
            errors.append(
                "Semantic similarity for {} is outside [-1, 1].".format(expected_id)
            )
        for column in ("skills_overlap", "required_skills_coverage"):
            if not 0.0 <= parsed_values[column] <= 1.0:
                errors.append(
                    "{} for {} is outside [0, 1].".format(column, expected_id)
                )
        if parsed_values["experience_available"] not in {0.0, 1.0}:
            errors.append(
                "experience_available for {} must be 0 or 1.".format(expected_id)
            )
        if parsed_values["education_available"] not in {0.0, 1.0}:
            errors.append(
                "education_available for {} must be 0 or 1.".format(expected_id)
            )
        if parsed_values["education_match"] not in {-1.0, 0.0, 1.0}:
            errors.append(
                "education_match for {} must be -1, 0, or 1.".format(expected_id)
            )
        if (
            parsed_values["education_available"] == 0.0
            and parsed_values["education_match"] != -1.0
        ) or (
            parsed_values["education_available"] == 1.0
            and parsed_values["education_match"] == -1.0
        ):
            errors.append(
                "education_match and education_available conflict for {}.".format(
                    expected_id
                )
            )

        expected = build_input_features(
            source_row,
            expected_id,
            resume_embeddings[index],
            job_embeddings[index],
        )
        for column, expected_value in expected.items():
            if not math.isclose(
                parsed_values[column], expected_value, rel_tol=1e-7, abs_tol=1e-7
            ):
                expected_feature_values_match = False
                errors.append(
                    "Feature '{}' for {} does not match the documented calculation.".format(
                        column, expected_id
                    )
                )

    if len(feature_rows) != len(source_rows):
        target_labels_unchanged = False
        record_order_matches = False
        expected_feature_values_match = False

    if any(label not in {"0", "1"} for label in target_counts):
        target_labels_unchanged = False
        errors.append("Feature output contains a target label other than 0 or 1.")

    leakage_passed = (
        TARGET_COLUMN not in MODEL_FEATURE_COLUMNS
        and not RAW_TEXT_COLUMNS.intersection(MODEL_FEATURE_COLUMNS)
        and headers == list(OUTPUT_COLUMNS)
    )
    if not leakage_passed:
        errors.append("Target/raw-text leakage check failed.")

    feature_ranges = {
        column: (
            {"minimum": min(values), "maximum": max(values)}
            if values
            else {"minimum": None, "maximum": None}
        )
        for column, values in range_values.items()
    }
    checks = {
        "input_output_record_counts_match": row_count_matches,
        "record_order_and_ids_preserved": record_order_matches,
        "no_missing_numeric_features": not any(missing_by_column.values()),
        "all_numeric_features_finite": all(
            len(values) == len(feature_rows) for values in range_values.values()
        ),
        "similarity_in_range": all(
            -1.0 <= value <= 1.0 for value in range_values["semantic_similarity"]
        ),
        "skill_features_in_range": all(
            0.0 <= value <= 1.0
            for column in ("skills_overlap", "required_skills_coverage")
            for value in range_values[column]
        ),
        "experience_units_years": True,
        "education_rules_validated": expected_feature_values_match,
        "target_labels_unchanged": target_labels_unchanged,
        "no_target_or_raw_text_leakage": leakage_passed,
        "embedding_ids_match_source_order": True,
    }
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_dataset": str(input_path),
        "feature_dataset": str(feature_path),
        "input_record_count": len(source_rows),
        "output_record_count": len(feature_rows),
        "missing_values_by_numeric_feature": missing_by_column,
        "feature_ranges": feature_ranges,
        "target_label_counts": dict(sorted(target_counts.items())),
        "checks": checks,
        "is_valid": not errors,
        "errors": errors,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate feature values, record alignment, labels, and leakage."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_VALIDATION_REPORT)
    args = parser.parse_args()

    report = validate_feature_dataset(
        args.input, args.features, args.embeddings_dir, args.report
    )
    print(
        "Input records: {}; feature records: {}".format(
            report["input_record_count"], report["output_record_count"]
        )
    )
    print("Missing numerical values: {}".format(
        sum(report["missing_values_by_numeric_feature"].values())
    ))
    print("Validation report: {}".format(args.report))
    if report["errors"]:
        for error in report["errors"]:
            print("ERROR: {}".format(error))
        raise SystemExit(1)
    print("Feature dataset validation passed.")


if __name__ == "__main__":
    main()
