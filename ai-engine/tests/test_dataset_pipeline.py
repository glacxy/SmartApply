import tempfile
import unittest
from pathlib import Path

from scripts.dataset.common import (
    DATASET_COLUMNS,
    clean_row,
    duplicate_summary,
    read_dataset,
    write_dataset,
)
from scripts.dataset.create_dataset import SYNTHETIC_RECORDS, create_dataset
from scripts.dataset.validate_dataset import validate_dataset, validate_rows


class DatasetPipelineTests(unittest.TestCase):
    def test_synthetic_dataset_has_expected_schema_and_balanced_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset_path = Path(directory) / "dataset.csv"
            count = create_dataset(dataset_path)
            rows = read_dataset(dataset_path)

        self.assertEqual(count, 8)
        self.assertEqual(len(rows), 8)
        self.assertEqual(set(rows[0]), set(DATASET_COLUMNS))
        self.assertTrue(all(row["is_synthetic"] == "true" for row in rows))
        self.assertEqual(
            {label: sum(row["matching_label"] == label for row in rows) for label in ("0", "1")},
            {"0": 3, "1": 5},
        )

    def test_preprocessing_normalizes_text_and_duplicate_detection(self):
        first = clean_row(SYNTHETIC_RECORDS[0])
        first["resume_text"] = "  Backend\t developer\n"
        first["candidate_skills"] = "Python; python ; FastAPI"
        second = dict(first)
        rows = [clean_row(first), clean_row(second)]

        self.assertEqual(rows[0]["resume_text"], "Backend developer")
        self.assertEqual(rows[0]["candidate_skills"], "Python; FastAPI")
        self.assertEqual(duplicate_summary(rows)["exact_duplicate_records"], 1)
        self.assertEqual(duplicate_summary(rows)["duplicate_candidate_job_pairs"], 1)

    def test_validation_reports_missing_fields_and_bad_labels(self):
        row = dict(SYNTHETIC_RECORDS[0])
        row["job_title"] = ""
        row["matching_label"] = "2"
        errors = validate_rows([row])

        self.assertTrue(any("job_title" in error for error in errors))
        self.assertTrue(any("matching_label" in error for error in errors))

    def test_validator_writes_quality_report(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset_path = Path(directory) / "dataset.csv"
            report_path = Path(directory) / "report.json"
            write_dataset(dataset_path, SYNTHETIC_RECORDS)

            report = validate_dataset(dataset_path, report_path)

            self.assertTrue(report["is_valid"])
            self.assertTrue(report_path.is_file())
            self.assertEqual(report["total_records"], 8)
            self.assertEqual(report["missing_values"]["total_missing_values"], 0)
            self.assertEqual(report["duplicate_records"]["exact_duplicate_records"], 0)


if __name__ == "__main__":
    unittest.main()
