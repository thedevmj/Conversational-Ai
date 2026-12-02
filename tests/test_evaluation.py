import unittest

from src.datasets import DEFAULT_DATASETS, load_intents
from src.evaluation import evaluate, stratified_split


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.intents = load_intents(DEFAULT_DATASETS)

    def test_split_is_deterministic(self):
        first = stratified_split(self.intents, seed=7)
        second = stratified_split(self.intents, seed=7)
        self.assertEqual(
            [[i["patterns"] for i in split] for split in first[:2]],
            [[i["patterns"] for i in split] for split in second[:2]],
        )

    def test_fallback_stays_in_training(self):
        train, _, _, _ = stratified_split(self.intents)
        self.assertIn("fallback", {intent["tag"] for intent in train})

    def test_ambiguous_patterns_never_reach_test(self):
        _, test, ambiguous, _ = stratified_split(self.intents)
        test_patterns = {p for intent in test for p in intent["patterns"]}
        self.assertGreaterEqual(ambiguous, 0)
        for pattern in test_patterns:
            tags = {
                intent["tag"]
                for intent in self.intents
                if pattern in intent["patterns"]
            }
            self.assertEqual(len(tags), 1)

    def test_report_has_valid_metrics(self):
        report = evaluate(self.intents, test_size=0.2)
        self.assertGreater(report.total, 0)
        self.assertGreaterEqual(report.accuracy, 0.0)
        self.assertLessEqual(report.accuracy, 1.0)
        _, test, _, _ = stratified_split(self.intents)
        expected_tags = {intent["tag"] for intent in test}
        self.assertEqual(len(report.per_intent), len(expected_tags))


if __name__ == "__main__":
    unittest.main()
