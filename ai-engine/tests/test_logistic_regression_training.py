import csv
import tempfile
import unittest
from pathlib import Path

from scripts.model_training.test_saved_model import predict_sample
from scripts.model_training.train_logistic_regression import (
    DEFAULT_DATASET_PATH,
    TrainingDataError,
    load_training_data,
    train_and_evaluate,
)


class LogisticRegressionTrainingTests(unittest.TestCase):
    def test_feature_dataset_loads_only_numeric_features_and_binary_target(self):
        record_ids, X, y, checks = load_training_data(DEFAULT_DATASET_PATH)

        self.assertEqual(len(record_ids), 8)
        self.assertEqual(X.shape, (8, 7))
        self.assertEqual(y.tolist().count(0), 3)
        self.assertEqual(y.tolist().count(1), 5)
        self.assertTrue(checks["id_excluded_from_features"])
        self.assertTrue(checks["target_excluded_from_features"])
        self.assertEqual(checks["numeric_feature_dtype"], "float64")

    def test_training_saves_pipeline_and_evaluates_stratified_holdout(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.joblib"
            report_path = Path(directory) / "evaluation.json"
            report = train_and_evaluate(
                DEFAULT_DATASET_PATH,
                model_path,
                report_path,
            )

            self.assertTrue(model_path.is_file())
            self.assertTrue(report_path.is_file())
            self.assertEqual(report["training_record_count"], 6)
            self.assertEqual(report["test_record_count"], 2)
            self.assertEqual(report["test_class_distribution"], {"0": 1, "1": 1})
            self.assertIsNone(report["metrics"]["roc_auc"])
            self.assertEqual(
                sum(map(sum, report["confusion_matrix"]["rows_actual_columns_predicted"])),
                2,
            )

            prediction = predict_sample(model_path, DEFAULT_DATASET_PATH)
            self.assertIn(prediction["prediction"], {0, 1})
            self.assertGreaterEqual(prediction["probability_good_match"], 0.0)
            self.assertLessEqual(prediction["probability_good_match"], 1.0)

    def test_target_leakage_or_unexpected_columns_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            bad_dataset = Path(directory) / "leaky.csv"
            with DEFAULT_DATASET_PATH.open(
                "r", encoding="utf-8-sig", newline=""
            ) as source:
                reader = csv.DictReader(source)
                rows = list(reader)
                fieldnames = list(reader.fieldnames or []) + ["duplicate_target"]
            with bad_dataset.open("w", encoding="utf-8", newline="") as destination:
                writer = csv.DictWriter(destination, fieldnames=fieldnames)
                writer.writeheader()
                for row in rows:
                    row["duplicate_target"] = row["matching_label"]
                    writer.writerow(row)

            with self.assertRaisesRegex(TrainingDataError, "Unexpected columns"):
                load_training_data(bad_dataset)


if __name__ == "__main__":
    unittest.main()
