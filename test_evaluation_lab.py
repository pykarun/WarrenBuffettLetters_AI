import unittest

from evaluation_lab import EVALUATION_SCENARIOS, METRIC_GUIDE


class EvaluationLabCatalogTests(unittest.TestCase):
    def test_metric_catalog_covers_rag_quality_dimensions(self):
        self.assertEqual(
            [item["name"] for item in METRIC_GUIDE],
            [
                "Faithfulness",
                "Answer Relevancy",
                "Contextual Precision",
                "Contextual Recall",
                "Hallucination",
            ],
        )

    def test_scenarios_are_unique_and_define_expected_outcomes(self):
        names = [scenario["name"] for scenario in EVALUATION_SCENARIOS]
        self.assertEqual(len(names), len(set(names)))
        self.assertGreaterEqual(len(EVALUATION_SCENARIOS), 5)
        for scenario in EVALUATION_SCENARIOS:
            self.assertTrue(scenario["question"].strip())
            self.assertTrue(scenario["expected_output"].strip())
            self.assertTrue(scenario["checks"].strip())


if __name__ == "__main__":
    unittest.main()
