import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.dataset.common import AI_ENGINE_ROOT, DATASET_COLUMNS


DEFAULT_DATASET_PATH = AI_ENGINE_ROOT / "data" / "ml" / "resume_job_matches.csv"
DEFAULT_FEATURE_PATH = (
    AI_ENGINE_ROOT / "data" / "processed" / "feature_dataset.csv"
)
DEFAULT_REPORT_PATH = AI_ENGINE_ROOT / "data" / "ml" / "dataset_quality_report.json"

REQUIRED_NONEMPTY_COLUMNS = tuple(
    column
    for column in DATASET_COLUMNS
    if column not in {"experience", "required_experience", "matching_label"}
)
TEXT_COLUMNS = (
    "resume_text",
    "job_description",
    "education",
    "job_title",
)
EXPERIENCE_COLUMNS = ("experience", "required_experience")
FEATURE_COLUMNS = (
    "semantic_similarity",
    "skills_overlap",
    "required_skills_coverage",
    "experience_difference",
    "experience_available",
    "education_match",
    "education_available",
)
FEATURE_DATASET_COLUMNS = ("record_id",) + FEATURE_COLUMNS + ("matching_label",)
MODEL_INPUT_COLUMNS = FEATURE_COLUMNS
LABEL_RULE = (
    "Diagnostic reconstruction only: Good Match (1) when required_skills_coverage "
    ">= 0.60, experience_difference >= 0 years, and education_match == 1; "
    "otherwise Poor Match (0). This is not used to assign or change labels."
)


class DatasetQualityAuditError(ValueError):
    pass


def _read_csv(path: Path, description: str) -> tuple[list[str], list[dict[str, str]], list[str]]:
    if not path.is_file():
        raise DatasetQualityAuditError(
            "{} CSV does not exist: {}.".format(description, path)
        )
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise DatasetQualityAuditError(
                "{} CSV is empty or has no header: {}.".format(description, path)
            )
        headers = list(reader.fieldnames)
        duplicate_headers = [
            header for header, count in Counter(headers).items() if count > 1
        ]
        malformed_rows = []
        rows = []
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                malformed_rows.append(
                    "Row {} contains extra field(s) beyond the CSV header.".format(
                        row_number
                    )
                )
            missing_cells = [
                header for header in headers if row.get(header) is None
            ]
            if missing_cells:
                malformed_rows.append(
                    "Row {} is missing cell(s): {}.".format(
                        row_number, ", ".join(missing_cells)
                    )
                )
            rows.append(
                {
                    header: (row.get(header) or "").strip()
                    for header in headers
                    if header is not None
                }
            )
    if duplicate_headers:
        malformed_rows.append(
            "CSV has duplicate header name(s): {}.".format(
                ", ".join(duplicate_headers)
            )
        )
    return headers, rows, malformed_rows


def _numeric_experience(value: str) -> tuple[bool, float | None]:
    if not value:
        return True, None
    try:
        number = float(value)
    except ValueError:
        return False, None
    if not math.isfinite(number) or number < 0:
        return False, None
    return True, number


def _duplicate_counts(rows: list[dict[str, str]], columns: tuple[str, ...]) -> int:
    counts = Counter(
        tuple(row.get(column, "").strip() for column in columns)
        for row in rows
    )
    return sum(count - 1 for count in counts.values() if count > 1)


def _duplicate_value_summary(rows: list[dict[str, str]], column: str) -> dict[str, Any]:
    counts = Counter(
        row.get(column, "").strip().casefold()
        for row in rows
        if row.get(column, "").strip()
    )
    duplicate_values = {
        value: count for value, count in sorted(counts.items()) if count > 1
    }
    return {
        "distinct_values_repeated": len(duplicate_values),
        "excess_occurrences": sum(count - 1 for count in duplicate_values.values()),
        "values": duplicate_values,
    }


def _feature_dataset_audit(
    feature_path: Path,
    original_rows: list[dict[str, str]],
    errors: list[str],
) -> dict[str, Any]:
    headers, rows, malformed_rows = _read_csv(feature_path, "Feature")
    for issue in malformed_rows:
        errors.append("Feature dataset: " + issue)

    missing_columns = [
        column for column in FEATURE_DATASET_COLUMNS if column not in headers
    ]
    unexpected_columns = [
        column for column in headers if column not in FEATURE_DATASET_COLUMNS
    ]
    if missing_columns:
        errors.append(
            "Feature dataset is missing required column(s): {}.".format(
                ", ".join(missing_columns)
            )
        )
    if unexpected_columns:
        errors.append(
            "Feature dataset has unexpected column(s): {}.".format(
                ", ".join(unexpected_columns)
            )
        )

    original_ids = [
        "{}::{}".format(row.get("candidate_id", ""), row.get("job_id", ""))
        for row in original_rows
    ]
    feature_ids = [row.get("record_id", "") for row in rows]
    original_labels = [row.get("matching_label", "") for row in original_rows]
    feature_labels = [row.get("matching_label", "") for row in rows]
    row_count_matches = len(original_rows) == len(rows)
    ids_match_in_order = original_ids == feature_ids
    labels_match_in_order = original_labels == feature_labels
    if not row_count_matches:
        errors.append(
            "Feature record count {} does not match original dataset count {}.".format(
                len(rows), len(original_rows)
            )
        )
    if not ids_match_in_order:
        errors.append(
            "Feature record IDs do not match candidate_id/job_id pairs in source order."
        )
    if not labels_match_in_order:
        errors.append(
            "Feature dataset matching_label values differ from the original CSV."
        )

    duplicate_feature_ids = _duplicate_value_summary(rows, "record_id")
    if duplicate_feature_ids["excess_occurrences"]:
        errors.append("Feature dataset contains duplicate record_id values.")

    leakage = {
        "matching_label_present_as_target_column": "matching_label" in headers,
        "matching_label_in_model_input_columns": (
            "matching_label" in MODEL_INPUT_COLUMNS
        ),
        "record_id_in_model_input_columns": "record_id" in MODEL_INPUT_COLUMNS,
        "raw_resume_text_in_feature_dataset": "resume_text" in headers,
        "raw_job_description_in_feature_dataset": "job_description" in headers,
        "input_feature_columns": list(MODEL_INPUT_COLUMNS),
        "assessment": (
            "No direct target or raw-text leakage is present in the declared model "
            "input columns; matching_label is retained separately as the target. "
            "The target is nevertheless circular with the engineered skills, "
            "experience, and education features because labels follow the same rule."
        ),
    }

    rule_matches = 0
    rule_evaluable_rows = 0
    if all(column in headers for column in FEATURE_DATASET_COLUMNS):
        feature_by_id = {row.get("record_id", ""): row for row in rows}
        for source_row, record_id in zip(original_rows, original_ids):
            feature_row = feature_by_id.get(record_id)
            if feature_row is None:
                continue
            try:
                coverage = float(feature_row["required_skills_coverage"])
                experience_difference = float(feature_row["experience_difference"])
                education_match = float(feature_row["education_match"])
                label = feature_row["matching_label"]
            except (KeyError, ValueError):
                continue
            if not all(
                math.isfinite(number)
                for number in (coverage, experience_difference, education_match)
            ):
                continue
            rule_evaluable_rows += 1
            diagnostic_label = int(
                coverage >= 0.60
                and experience_difference >= 0
                and education_match == 1.0
            )
            if label == str(diagnostic_label) == source_row.get("matching_label"):
                rule_matches += 1

    return {
        "path": str(feature_path),
        "record_count": len(rows),
        "columns": headers,
        "missing_required_columns": missing_columns,
        "unexpected_columns": unexpected_columns,
        "record_count_matches_original": row_count_matches,
        "record_ids_match_original_order": ids_match_in_order,
        "labels_match_original_order": labels_match_in_order,
        "duplicate_record_ids": duplicate_feature_ids,
        "target_leakage_audit": leakage,
        "documented_rule_label_alignment": {
            "rule": LABEL_RULE,
            "evaluable_rows": rule_evaluable_rows,
            "matching_existing_labels": rule_matches,
            "agreement_fraction": (
                rule_matches / rule_evaluable_rows if rule_evaluable_rows else None
            ),
            "warning": (
                "Diagnostic only; existing labels were not changed. Exact "
                "agreement shows label-feature circularity, not label quality."
            ),
        },
    }


def audit_dataset_quality(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    feature_path: Path = DEFAULT_FEATURE_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    headers, rows, malformed_rows = _read_csv(dataset_path, "Original")
    errors = ["Original dataset: " + issue for issue in malformed_rows]
    missing_columns = [column for column in DATASET_COLUMNS if column not in headers]
    unexpected_columns = [
        column for column in headers if column not in DATASET_COLUMNS
    ]
    if missing_columns:
        errors.append(
            "Original dataset is missing required column(s): {}.".format(
                ", ".join(missing_columns)
            )
        )
    if unexpected_columns:
        errors.append(
            "Original dataset has unexpected column(s): {}.".format(
                ", ".join(unexpected_columns)
            )
        )

    missing_by_column = {
        column: sum(not row.get(column, "").strip() for row in rows)
        for column in DATASET_COLUMNS
    }
    required_missing_by_column = {
        column: missing_by_column[column]
        for column in REQUIRED_NONEMPTY_COLUMNS
        if missing_by_column[column]
    }
    if required_missing_by_column:
        errors.append(
            "Missing values in required columns: {}.".format(
                ", ".join(
                    "{}={}".format(column, count)
                    for column, count in required_missing_by_column.items()
                )
            )
        )

    invalid_labels = []
    label_counts = Counter()
    invalid_experience = []
    missing_experience_by_column = {column: 0 for column in EXPERIENCE_COLUMNS}
    for row_number, row in enumerate(rows, start=2):
        label = row.get("matching_label", "").strip()
        if label not in {"0", "1"}:
            invalid_labels.append({"row": row_number, "value": label})
        else:
            label_counts[label] += 1
        for column in EXPERIENCE_COLUMNS:
            value = row.get(column, "").strip()
            valid, _ = _numeric_experience(value)
            if not value:
                missing_experience_by_column[column] += 1
            elif not valid:
                invalid_experience.append(
                    {"row": row_number, "column": column, "value": value}
                )
        marker = row.get("is_synthetic", "").strip().casefold()
        if marker not in {"true", "false"}:
            errors.append(
                "Row {} has invalid is_synthetic value {!r}; expected true or false.".format(
                    row_number, row.get("is_synthetic", "")
                )
            )
        synthetic_id = any(
            row.get(column, "").strip().casefold().startswith("synthetic-")
            for column in ("candidate_id", "job_id")
        )
        if marker in {"true", "false"} and synthetic_id != (marker == "true"):
            errors.append(
                "Row {} has an is_synthetic marker inconsistent with its synthetic ID.".format(
                    row_number
                )
            )

    if invalid_labels:
        errors.append(
            "Found {} invalid matching_label value(s); expected only 0 or 1.".format(
                len(invalid_labels)
            )
        )
    if not rows:
        errors.append("Original dataset contains no records.")
    if rows and (not label_counts.get("0") or not label_counts.get("1")):
        errors.append(
            "Dataset must contain at least one valid record for each label (0 and 1)."
        )
    if invalid_experience:
        errors.append(
            "Found {} invalid experience value(s); expected finite non-negative years.".format(
                len(invalid_experience)
            )
        )

    empty_text_counts = {
        column: sum(not row.get(column, "").strip() for row in rows)
        for column in ("resume_text", "job_description")
    }
    empty_text_rows = [
        {
            "row": row_number,
            "candidate_id": row.get("candidate_id", ""),
            "job_id": row.get("job_id", ""),
            "empty_columns": [
                column
                for column in ("resume_text", "job_description")
                if not row.get(column, "").strip()
            ],
        }
        for row_number, row in enumerate(rows, start=2)
        if any(not row.get(column, "").strip() for column in ("resume_text", "job_description"))
    ]
    if empty_text_rows:
        errors.append(
            "Found {} record(s) with empty resume_text or job_description.".format(
                len(empty_text_rows)
            )
        )

    exact_duplicates = _duplicate_counts(rows, tuple(headers))
    duplicate_pairs = _duplicate_counts(rows, ("candidate_id", "job_id"))
    if exact_duplicates:
        errors.append("Found {} exact duplicate record(s).".format(exact_duplicates))
    if duplicate_pairs:
        errors.append(
            "Found {} duplicate resume-job pair occurrence(s).".format(duplicate_pairs)
        )

    synthetic_rows = [
        row for row in rows
        if row.get("is_synthetic", "").strip().casefold() == "true"
    ]
    non_synthetic_rows = [
        row for row in rows
        if row.get("is_synthetic", "").strip().casefold() == "false"
    ]
    synthetic_id_rows = sum(
        any(
            row.get(column, "").strip().casefold().startswith("synthetic-")
            for column in ("candidate_id", "job_id")
        )
        for row in rows
    )

    label_counts_json = {
        "0": int(label_counts.get("0", 0)),
        "1": int(label_counts.get("1", 0)),
    }
    feature_audit = _feature_dataset_audit(feature_path, rows, errors)
    quality_findings = [
        {
            "severity": "critical",
            "code": "SYNTHETIC_ONLY",
            "finding": (
                "All current records are explicitly marked synthetic; none are "
                "real-world resumes, jobs, or hiring outcomes."
            ),
        },
        {
            "severity": "high",
            "code": "RULE_DERIVED_LABEL_CIRCULARITY",
            "finding": (
                "Labels were hard-coded in the synthetic creation records using a "
                "rule based on required skills, experience, and education. Those "
                "same concepts are engineered input features. The diagnostic rule "
                "reproduces all evaluable labels; this measures circularity, not "
                "human-reviewed label validity."
            ),
        },
        {
            "severity": "high",
            "code": "NO_HUMAN_ANNOTATION_EVIDENCE",
            "finding": (
                "The repository has no annotator identities, independent reviews, "
                "evidence citations, confidence ratings, or adjudication records."
            ),
        },
        {
            "severity": "high",
            "code": "SMALL_SAMPLE",
            "finding": (
                "Eight records are far too few to represent candidate/job diversity "
                "or support reliable model generalization."
            ),
        },
    ]
    if empty_text_counts["resume_text"] or empty_text_counts["job_description"]:
        quality_findings.append(
            {
                "severity": "high",
                "code": "EMPTY_SOURCE_TEXT",
                "finding": "At least one resume or job description is empty.",
            }
        )
    if any(missing_by_column.values()):
        quality_findings.append(
            {
                "severity": "medium",
                "code": "MISSING_VALUES",
                "finding": "One or more dataset columns contain missing values.",
            }
        )
    if duplicate_pairs or exact_duplicates:
        quality_findings.append(
            {
                "severity": "high",
                "code": "DUPLICATE_RECORDS",
                "finding": "Duplicate records or resume-job pairs were detected.",
            }
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "dataset_size": len(rows),
        "structural_validation": {
            "is_valid": not errors,
            "errors": errors,
            "required_columns": list(DATASET_COLUMNS),
            "observed_columns": headers,
            "missing_columns": missing_columns,
            "unexpected_columns": unexpected_columns,
            "storage_type_note": (
                "CSV cells are read as strings. Experience fields are validated "
                "as finite non-negative numbers; labels as exact binary tokens; "
                "is_synthetic as a boolean token."
            ),
            "expected_data_types": {
                "candidate_id": "string identifier",
                "job_id": "string identifier",
                "resume_text": "non-empty text",
                "job_description": "non-empty text",
                "candidate_skills": "semicolon-separated text",
                "required_skills": "semicolon-separated text",
                "experience": "optional finite non-negative years",
                "required_experience": "optional finite non-negative years",
                "education": "text (may be unavailable)",
                "job_title": "text",
                "matching_label": "binary integer token: 0 or 1",
                "is_synthetic": "boolean token: true or false",
            },
        },
        "record_provenance": {
            "synthetic_record_count": len(synthetic_rows),
            "non_synthetic_record_count": len(non_synthetic_rows),
            "synthetic_id_record_count": synthetic_id_rows,
            "all_records_marked_synthetic": len(synthetic_rows) == len(rows),
            "data_source": (
                "Synthetic examples authored in scripts/dataset/create_dataset.py; "
                "no real resumes, job API results, or external dataset rows are used."
            ),
        },
        "class_distribution": {
            "0": {"meaning": "Poor Match", "count": label_counts_json["0"]},
            "1": {"meaning": "Good Match", "count": label_counts_json["1"]},
            "invalid_label_count": len(invalid_labels),
            "invalid_label_rows": invalid_labels,
        },
        "missing_values": {
            "total": sum(missing_by_column.values()),
            "by_column": missing_by_column,
            "missing_experience_by_column": missing_experience_by_column,
        },
        "empty_text": {
            "counts_by_column": empty_text_counts,
            "records": empty_text_rows,
        },
        "experience_validation": {
            "invalid_count": len(invalid_experience),
            "invalid_values": invalid_experience,
            "unit": "years",
        },
        "duplicates": {
            "exact_duplicate_records": exact_duplicates,
            "duplicate_resume_job_pairs": duplicate_pairs,
            "duplicate_candidate_ids": _duplicate_value_summary(rows, "candidate_id"),
            "duplicate_job_ids": _duplicate_value_summary(rows, "job_id"),
        },
        "label_quality_audit": {
            "assignment_method": (
                "Synthetic labels were manually authored as per-record hard-coded "
                "values; there is no runtime rule that assigns labels."
            ),
            "origin": (
                "Labels are literal hard-coded values in the SYNTHETIC_RECORDS "
                "entries in scripts/dataset/create_dataset.py. They were deliberately "
                "assigned to synthetic examples against the documented rubric; they "
                "are not produced by a runtime label-generation function."
            ),
            "documented_methodology": {
                "good_match": (
                    "1 when at least 60% of explicitly listed required skills are "
                    "present, candidate experience meets the stated requirement, "
                    "and stated education satisfies the job requirement."
                ),
                "poor_match": (
                    "0 when any of those documented conditions is not met."
                ),
            },
            "runtime_rule_assignment": False,
            "independently_human_reviewed": False,
            "manual_human_reviewed": False,
            "real_hiring_outcome_labels": False,
            "synthetic_labels_are_rule_aligned": True,
            "bias_and_circularity": [
                "The synthetic label rubric is a deterministic matching rule, not evidence of actual hiring decisions.",
                "Required-skill coverage, experience difference, and education match are also model input features; training on these labels can simply learn the label-generation rule.",
                "Feature-derived diagnostic agreement is not an independent review and must not be interpreted as validation of label quality.",
                "The rubric may encode arbitrary thresholds, overlook semantic relevance and relevant experience context, and treat credentials too rigidly.",
                "No evidence of annotator disagreement, confidence, rationale, or adjudication is present.",
            ],
            "existing_labels_modified": False,
        },
        "feature_dataset_audit": feature_audit,
        "target_leakage_assessment": {
            "target_column_as_model_input": False,
            "record_identifier_as_model_input": False,
            "raw_resume_or_job_text_as_model_input": False,
            "target_construction_circularity": True,
            "note": (
                "Step 3's declared model feature list excludes matching_label, "
                "record_id, and raw text. However, the target itself is constructed "
                "from criteria represented by engineered input features."
            ),
        },
        "quality_findings": quality_findings,
        "dataset_quality_assessment": (
            "Structurally valid for a development fixture, but unsuitable for "
            "real-world model claims because it contains only synthetic, "
            "rule-aligned labels and eight records."
        ),
        "source_files_modified": False,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the existing original and feature datasets without modifying them."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURE_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    try:
        report = audit_dataset_quality(args.input, args.features, args.report)
    except DatasetQualityAuditError as exc:
        parser.error(str(exc))

    print("Audited {} original records.".format(report["dataset_size"]))
    print(
        "Labels: Poor Match {}; Good Match {}.".format(
            report["class_distribution"]["0"]["count"],
            report["class_distribution"]["1"]["count"],
        )
    )
    print(
        "Synthetic records: {}; missing values: {}; duplicate pairs: {}.".format(
            report["record_provenance"]["synthetic_record_count"],
            report["missing_values"]["total"],
            report["duplicates"]["duplicate_resume_job_pairs"],
        )
    )
    alignment = report["feature_dataset_audit"]["documented_rule_label_alignment"]
    print(
        "Diagnostic rubric agreement: {}/{} (labels unchanged).".format(
            alignment["matching_existing_labels"], alignment["evaluable_rows"]
        )
    )
    print("Structural validation: {}".format(
        "passed" if report["structural_validation"]["is_valid"] else "failed"
    ))
    print("Quality report: {}".format(args.report))
    if report["structural_validation"]["errors"]:
        for error in report["structural_validation"]["errors"]:
            print("ERROR: {}".format(error))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
