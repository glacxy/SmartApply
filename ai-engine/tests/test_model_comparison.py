import json
import tempfile
import unittest
from pathlib import Path

import joblib

from scripts.model_training.compare_models import (
    DEFAULT_LOGISTIC_MODEL_PATH,
    DEFAULT_LOGISTIC_REPORT_PATH,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_RANDOM_FOREST_MODEL_PATH,
    DEFAULT_RANDOM_FOREST_REPORT_PATH,
    ModelComparisonError,
    compare_models,
)
from scripts.model_training.train_logistic_regression import DEFAULT_DATASET_PATH


class SavedModelComparisonTests(unittest.TestCase):
    def test_artifacts_load_and_comparison_matches_saved_results(self):
        logistic_pipeline = joblib.load(DEFAULT_LOGISTIC_MODEL_PATH)
        forest_pipeline = joblib.load(DEFAULT_RANDOM_FOREST_MODEL_PATH)
        self.assertIn("classifier", logistic_pipeline.named_steps)
        self.assertIn("classifier", forest_pipeline.named_steps)

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "comparison.json"
            report = compare_models(
                DEFAULT_DATASET_PATH,
                DEFAULT_LOGISTIC_MODEL_PATH,
                DEFAULT_RANDOM_FOREST_MODEL_PATH,
                DEFAULT_LOGISTIC_REPORT_PATH,
                DEFAULT_RANDOM_FOREST_REPORT_PATH,
                output_path,
            )

            self.assertTrue(output_path.is_file())
            self.assertTrue(report["verification"]["same_train_test_record_ids"])
            self.assertTrue(report["verification"]["feature_columns_match"])
            self.assertTrue(report["verification"]["target_column_matches"])
            self.assertEqual(report["dataset"]["record_count"], 8)
            self.assertEqual(report["split"]["testing_sample_count"], 2)
            self.assertEqual(len(report["comparison_table"]), 4)
            self.assertEqual(
                report["prediction_comparison"][
                    "predicted_class_disagreement_count"
                ],
                0,
            )

    def test_evaluation_report_split_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            modified_report = Path(directory) / "forest_report.json"
            report = json.loads(
                DEFAULT_RANDOM_FOREST_REPORT_PATH.read_text(encoding="utf-8")
            )
            report["split"]["test_record_ids"][0] = "unexpected-record"
            modified_report.write_text(json.dumps(report), encoding="utf-8")

            with self.assertRaisesRegex(
                ModelComparisonError, "evaluation report split IDs"
            ):
                compare_models(
                    DEFAULT_DATASET_PATH,
                    DEFAULT_LOGISTIC_MODEL_PATH,
                    DEFAULT_RANDOM_FOREST_MODEL_PATH,
                    DEFAULT_LOGISTIC_REPORT_PATH,
                    modified_report,
                    DEFAULT_OUTPUT_PATH,
                )

    def test_feature_order_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            modified_report = Path(directory) / "forest_report.json"
            report = json.loads(
                DEFAULT_RANDOM_FOREST_REPORT_PATH.read_text(encoding="utf-8")
            )
            report["feature_column_order"][0], report["feature_column_order"][1] = (
                report["feature_column_order"][1],
                report["feature_column_order"][0],
            )
            modified_report.write_text(json.dumps(report), encoding="utf-8")

            with self.assertRaisesRegex(
                ModelComparisonError, "feature order is inconsistent"
            ):
                compare_models(
                    DEFAULT_DATASET_PATH,
                    DEFAULT_LOGISTIC_MODEL_PATH,
                    DEFAULT_RANDOM_FOREST_MODEL_PATH,
                    DEFAULT_LOGISTIC_REPORT_PATH,
                    modified_report,
                    DEFAULT_OUTPUT_PATH,
                )

    def test_comparison_metrics_match_both_saved_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            report = compare_models(
                DEFAULT_DATASET_PATH,
                DEFAULT_LOGISTIC_MODEL_PATH,
                DEFAULT_RANDOM_FOREST_MODEL_PATH,
                DEFAULT_LOGISTIC_REPORT_PATH,
                DEFAULT_RANDOM_FOREST_REPORT_PATH,
                Path(directory) / "comparison.json",
            )
        by_metric = {row["metric"]: row for row in report["comparison_table"]}
        self.assertEqual(by_metric["accuracy"]["logistic_regression"], 0.5)
        self.assertEqual(by_metric["accuracy"]["random_forest"], 0.5)
        self.assertEqual(by_metric["f1_good_match"]["logistic_regression"], 2 / 3)
        self.assertEqual(by_metric["f1_good_match"]["random_forest"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
