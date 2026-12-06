import csv
import tempfile
import unittest
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

from scripts.model_training.train_logistic_regression import (
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    TrainingDataError,
    load_training_data,
)
from scripts.model_training.train_random_forest import (
    DEFAULT_LOGISTIC_MODEL_PATH,
    RandomForestTrainingError,
    build_pipeline,
    split_records,
    train_and_evaluate,
    verify_logistic_split,
)
from scripts.model_training.test_random_forest_model import predict_sample


class RandomForestTrainingTests(unittest.TestCase):
    def test_dataset_validation_and_feature_selection(self):
        record_ids, features, labels, checks = load_training_data(DEFAULT_DATASET_PATH)

        self.assertEqual(len(record_ids), 8)
        self.assertEqual(features.shape, (8, 7))
        self.assertEqual(tuple(checks["feature_columns"]), FEATURE_COLUMNS)
        self.assertTrue(checks["id_excluded_from_features"])
        self.assertTrue(checks["target_excluded_from_features"])
        self.assertEqual(labels.tolist().count(0), 3)
        self.assertEqual(labels.tolist().count(1), 5)

    def test_invalid_binary_targets_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            invalid_path = Path(directory) / "invalid_target.csv"
            with DEFAULT_DATASET_PATH.open(
                "r", encoding="utf-8-sig", newline=""
            ) as source:
                reader = csv.DictReader(source)
                rows = list(reader)
                columns = list(reader.fieldnames or [])
            rows[0]["matching_label"] = "2"
            with invalid_path.open("w", encoding="utf-8", newline="") as destination:
                writer = csv.DictWriter(destination, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)

            with self.assertRaisesRegex(TrainingDataError, "expected 0 or 1"):
                load_training_data(invalid_path)

    def test_split_is_identical_to_logistic_regression_metadata(self):
        record_ids, _, labels, _ = load_training_data(DEFAULT_DATASET_PATH)
        train_indices, test_indices = split_records(record_ids, labels)

        metadata = verify_logistic_split(
            record_ids,
            train_indices,
            test_indices,
            DEFAULT_LOGISTIC_MODEL_PATH,
        )

        self.assertTrue(metadata["matches_logistic_regression_split"])
        self.assertEqual(metadata["test_record_ids"], [
            "synthetic-candidate-008::synthetic-job-008",
            "synthetic-candidate-007::synthetic-job-007",
        ])

    def test_pipeline_uses_imputer_and_forest_without_scaling(self):
        pipeline = build_pipeline()

        self.assertEqual(list(pipeline.named_steps), ["imputer", "classifier"])
        self.assertIsInstance(pipeline.named_steps["imputer"], SimpleImputer)
        self.assertIsInstance(
            pipeline.named_steps["classifier"], RandomForestClassifier
        )
        self.assertEqual(pipeline.named_steps["classifier"].n_estimators, 100)

    def test_training_saves_artifact_metrics_and_importances(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "forest.joblib"
            report_path = Path(directory) / "forest_report.json"
            report = train_and_evaluate(
                DEFAULT_DATASET_PATH,
                model_path,
                report_path,
                DEFAULT_LOGISTIC_MODEL_PATH,
            )

            self.assertTrue(model_path.is_file())
            self.assertTrue(report_path.is_file())
            self.assertEqual(report["training_sample_count"], 6)
            self.assertEqual(report["testing_sample_count"], 2)
            self.assertTrue(report["split"]["matches_logistic_regression_split"])
            self.assertIsNone(report["evaluation"]["roc_auc"])
            self.assertEqual(
                sum(
                    map(
                        sum,
                        report["confusion_matrix"][
                            "rows_actual_columns_predicted"
                        ],
                    )
                ),
                2,
            )

            pipeline = joblib.load(model_path)
            self.assertEqual(tuple(pipeline.feature_columns_), FEATURE_COLUMNS)
            self.assertEqual(list(pipeline.named_steps), ["imputer", "classifier"])
            self.assertAlmostEqual(
                sum(item["importance"] for item in report["feature_importances"]),
                1.0,
            )

            prediction = predict_sample(model_path, DEFAULT_DATASET_PATH)
            self.assertIn(prediction["prediction"], {0, 1})
            self.assertIn(prediction["prediction_label"], {"Poor Match", "Good Match"})
            self.assertAlmostEqual(
                prediction["probability_good_match"]
                + prediction["probability_poor_match"],
                1.0,
            )
            self.assertEqual(prediction["feature_order"], list(FEATURE_COLUMNS))

    def test_missing_logistic_artifact_fails_split_verification(self):
        record_ids, _, labels, _ = load_training_data(DEFAULT_DATASET_PATH)
        train_indices, test_indices = split_records(record_ids, labels)
        with tempfile.TemporaryDirectory() as directory:
            absent_model = Path(directory) / "missing.joblib"
            with self.assertRaisesRegex(RandomForestTrainingError, "required"):
                verify_logistic_split(
                    record_ids,
                    train_indices,
                    test_indices,
                    absent_model,
                )


if __name__ == "__main__":
    unittest.main()
