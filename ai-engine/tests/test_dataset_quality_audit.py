import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.dataset.audit_dataset_quality import (
    DEFAULT_DATASET_PATH,
    DEFAULT_FEATURE_PATH,
    audit_dataset_quality,
)


def copy_csv(source: Path, destination: Path) -> tuple[list[str], list[dict[str, str]]]:
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        headers = list(reader.fieldnames or [])
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    return headers, rows


class DatasetQualityAuditTests(unittest.TestCase):
    def test_existing_data_audit_reports_synthetic_provenance_and_clean_structure(self):
        original_bytes = DEFAULT_DATASET_PATH.read_bytes()
        feature_bytes = DEFAULT_FEATURE_PATH.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "dataset_quality_report.json"
            report = audit_dataset_quality(
                DEFAULT_DATASET_PATH,
                DEFAULT_FEATURE_PATH,
                report_path,
            )

            self.assertTrue(report_path.is_file())
            persisted = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(persisted["structural_validation"]["is_valid"])
            self.assertEqual(persisted["dataset_size"], 8)
            self.assertEqual(persisted["class_distribution"]["0"]["count"], 3)
            self.assertEqual(persisted["class_distribution"]["1"]["count"], 5)
            self.assertEqual(persisted["record_provenance"]["synthetic_record_count"], 8)
            self.assertEqual(persisted["missing_values"]["total"], 0)
            self.assertEqual(persisted["duplicates"]["duplicate_resume_job_pairs"], 0)
            self.assertEqual(
                persisted["feature_dataset_audit"][
                    "documented_rule_label_alignment"
                ]["matching_existing_labels"],
                8,
            )
            self.assertFalse(
                persisted["target_leakage_assessment"]["target_column_as_model_input"]
            )
            self.assertTrue(
                persisted["target_leakage_assessment"][
                    "target_construction_circularity"
                ]
            )
            self.assertFalse(
                persisted["label_quality_audit"]["independently_human_reviewed"]
            )
            self.assertFalse(
                persisted["label_quality_audit"]["runtime_rule_assignment"]
            )
        self.assertEqual(DEFAULT_DATASET_PATH.read_bytes(), original_bytes)
        self.assertEqual(DEFAULT_FEATURE_PATH.read_bytes(), feature_bytes)

    def test_missing_values_invalid_labels_and_experience_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original.csv"
            _, rows = copy_csv(DEFAULT_DATASET_PATH, original)
            rows[0]["resume_text"] = ""
            rows[1]["matching_label"] = "2"
            rows[2]["experience"] = "-1"
            with original.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

            report = audit_dataset_quality(
                original,
                DEFAULT_FEATURE_PATH,
                root / "report.json",
            )

        self.assertFalse(report["structural_validation"]["is_valid"])
        self.assertEqual(report["empty_text"]["counts_by_column"]["resume_text"], 1)
        self.assertEqual(report["class_distribution"]["invalid_label_count"], 1)
        self.assertEqual(report["experience_validation"]["invalid_count"], 1)

    def test_duplicate_resume_job_pairs_are_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original.csv"
            headers, rows = copy_csv(DEFAULT_DATASET_PATH, original)
            duplicate = dict(rows[0])
            rows.append(duplicate)
            with original.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=headers)
                writer.writeheader()
                writer.writerows(rows)

            report = audit_dataset_quality(
                original,
                DEFAULT_FEATURE_PATH,
                root / "report.json",
            )

        self.assertEqual(report["duplicates"]["duplicate_resume_job_pairs"], 1)
        self.assertFalse(report["structural_validation"]["is_valid"])

    def test_feature_label_or_record_alignment_changes_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_path = root / "features.csv"
            headers, rows = copy_csv(DEFAULT_FEATURE_PATH, feature_path)
            rows[0]["matching_label"] = "0"
            with feature_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=headers)
                writer.writeheader()
                writer.writerows(rows)

            report = audit_dataset_quality(
                DEFAULT_DATASET_PATH,
                feature_path,
                root / "report.json",
            )

        self.assertFalse(report["structural_validation"]["is_valid"])
        self.assertFalse(
            report["feature_dataset_audit"]["labels_match_original_order"]
        )

    def test_missing_required_column_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original.csv"
            headers, rows = copy_csv(DEFAULT_DATASET_PATH, original)
            headers.remove("job_description")
            for row in rows:
                row.pop("job_description")
            with original.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=headers)
                writer.writeheader()
                writer.writerows(rows)

            report = audit_dataset_quality(
                original,
                DEFAULT_FEATURE_PATH,
                root / "report.json",
            )

        self.assertFalse(report["structural_validation"]["is_valid"])
        self.assertIn(
            "job_description",
            report["structural_validation"]["missing_columns"],
        )


if __name__ == "__main__":
    unittest.main()
