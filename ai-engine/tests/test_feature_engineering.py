import unittest

import numpy as np

from scripts.feature_engineering.utils import (
    UNKNOWN_EXPERIENCE_SENTINEL,
    FeatureEngineeringError,
    cosine_similarity,
    education_features,
    experience_features,
    normalize_skill_set,
    skill_features,
)


class FeatureEngineeringTests(unittest.TestCase):
    def test_skill_aliases_deduplicate_before_overlap_calculation(self):
        candidate = " JS ; JavaScript ; React.js ; react ; scikit learn ; sklearn "
        required = "javascript; React; scikit-learn"

        self.assertEqual(
            normalize_skill_set(candidate),
            {"javascript", "react", "scikit-learn"},
        )
        self.assertEqual(
            skill_features(candidate, required),
            {"skills_overlap": 1.0, "required_skills_coverage": 1.0},
        )

    def test_empty_skill_sets_return_zero_safely(self):
        self.assertEqual(
            skill_features("", ""),
            {"skills_overlap": 0.0, "required_skills_coverage": 0.0},
        )
        self.assertEqual(
            skill_features("Python", ""),
            {"skills_overlap": 0.0, "required_skills_coverage": 0.0},
        )

    def test_missing_and_invalid_experience_are_distinguished(self):
        missing = experience_features(
            {"experience": "", "required_experience": "2"},
            "candidate::job",
        )
        self.assertEqual(missing["experience_difference"], UNKNOWN_EXPERIENCE_SENTINEL)
        self.assertEqual(missing["experience_available"], 0.0)

        with self.assertRaisesRegex(FeatureEngineeringError, "invalid experience"):
            experience_features(
                {"experience": "several", "required_experience": "2"},
                "candidate::job",
            )

    def test_education_codes_match_mismatch_unavailable_and_no_requirement(self):
        description = "Requires a bachelor's degree or related field."
        self.assertEqual(
            education_features("Master's degree in Data Science", description),
            {"education_match": 1.0, "education_available": 1.0},
        )
        self.assertEqual(
            education_features("Associate degree in IT", description),
            {"education_match": 0.0, "education_available": 1.0},
        )
        self.assertEqual(
            education_features("", description),
            {"education_match": -1.0, "education_available": 0.0},
        )
        self.assertEqual(
            education_features("", "Build and maintain backend APIs."),
            {"education_match": 1.0, "education_available": 1.0},
        )

    def test_cosine_similarity_handles_zero_vectors_and_orthogonal_vectors(self):
        self.assertEqual(
            cosine_similarity(np.zeros(3), np.array([1.0, 0.0, 0.0])),
            0.0,
        )
        self.assertEqual(
            cosine_similarity(
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
            ),
            0.0,
        )
        self.assertAlmostEqual(
            cosine_similarity(np.array([1.0, 1.0]), np.array([1.0, 1.0])),
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
