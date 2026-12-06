import argparse
import math
from pathlib import Path

from scripts.dataset.common import (
    DATASET_COLUMNS,
    DEFAULT_DATASET_PATH,
    DEFAULT_REPORT_PATH,
    DatasetValidationError,
    clean_text,
    create_report,
    duplicate_summary,
    label_distribution,
    read_dataset,
    write_report,
)


REQUIRED_NONEMPTY_COLUMNS = tuple(
    column
    for column in DATASET_COLUMNS
    if column not in {"experience", "required_experience", "matching_label"}
)


def validate_rows(rows: list[dict[str, str]]) -> list[str]:
    errors = []
    if not rows:
        errors.append("Dataset must contain at least one record.")

    for row_number, row in enumerate(rows, start=2):
        for column in REQUIRED_NONEMPTY_COLUMNS:
            if not clean_text(row.get(column, "")):
                errors.append(
                    "Row {} has a missing required value in '{}'.".format(
                        row_number, column
                    )
                )

        for column in ("experience", "required_experience"):
            value = clean_text(row.get(column, ""))
            try:
                years = float(value)
                if not math.isfinite(years) or years < 0:
                    raise ValueError
            except ValueError:
                errors.append(
                    "Row {} has invalid non-negative numeric '{}'.".format(
                        row_number, column
                    )
                )

        if clean_text(row.get("matching_label", "")) not in {"0", "1"}:
            errors.append("Row {} has a matching_label other than 0 or 1.".format(row_number))

        if clean_text(row.get("is_synthetic", "")).casefold() not in {"true", "false"}:
            errors.append(
                "Row {} has an is_synthetic value other than true or false.".format(
                    row_number
                )
            )

        if not clean_text(row.get("candidate_skills", "")):
            errors.append("Row {} must contain at least one candidate skill.".format(row_number))
        if not clean_text(row.get("required_skills", "")):
            errors.append("Row {} must contain at least one required skill.".format(row_number))

    duplicates = duplicate_summary(rows)
    if duplicates["exact_duplicate_records"]:
        errors.append(
            "Found {} exact duplicate record(s).".format(
                duplicates["exact_duplicate_records"]
            )
        )
    if duplicates["duplicate_candidate_job_pairs"]:
        errors.append(
            "Found {} duplicate candidate/job pair(s).".format(
                duplicates["duplicate_candidate_job_pairs"]
            )
        )

    distribution = label_distribution(rows)
    if not distribution["0"] or not distribution["1"]:
        errors.append("Dataset must contain at least one record for each label (0 and 1).")

    return errors


def validate_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, object]:
    rows = read_dataset(dataset_path)
    errors = validate_rows(rows)
    report = create_report(rows, dataset_path, errors)
    write_report(report_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the resume/job dataset and write its quality report."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Dataset CSV (default: ai-engine/data/ml/resume_job_matches.csv)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="JSON report output (default: ai-engine/data/ml/dataset_report.json)",
    )
    args = parser.parse_args()

    try:
        report = validate_dataset(args.input, args.report)
    except DatasetValidationError as exc:
        parser.error(str(exc))

    print("Validated {} records; report: {}".format(report["total_records"], args.report))
    print("Good Match: {}".format(report["good_match_count"]))
    print("Poor Match: {}".format(report["poor_match_count"]))
    print("Missing values: {}".format(report["missing_values"]["total_missing_values"]))
    print("Exact duplicate records: {}".format(
        report["duplicate_records"]["exact_duplicate_records"]
    ))
    if report["validation_errors"]:
        for error in report["validation_errors"]:
            print("ERROR: {}".format(error))
        raise SystemExit(1)
    print("Dataset validation passed.")


if __name__ == "__main__":
    main()
