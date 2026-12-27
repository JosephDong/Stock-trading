import json
import unittest

from scripts.v9_metrics import evaluate


def pair(truth, predicted, probability=1.0):
    return {"truth": truth, "predicted": predicted, "probability": probability}


class TestV9Metrics(unittest.TestCase):
    def test_counts_weights_and_bounds(self):
        rows = [
            pair("yes", True, 0.5),
            pair("no", True, 0.25),
            pair("yes", False, 0.2),
            pair("no", False),
            pair("no", False, 0.5),
            pair("uncertain", True, 0.1),
            pair("uncertain", False, 0.125),
        ]
        result = evaluate(iter(rows))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        for key, raw, weighted in [
            ("total", 7, 32),
            ("predicted_positive", 3, 16),
            ("tp", 1, 2),
            ("fp", 1, 4),
            ("fn", 1, 5),
            ("tn", 2, 3),
            ("uncertain_positive", 1, 10),
            ("uncertain_negative", 1, 8),
        ]:
            self.assertEqual(result[key], raw)
            self.assertEqual(result["weighted_" + key], weighted)
        self.assertAlmostEqual(result["precision"], 2 / 6)
        self.assertAlmostEqual(result["recall"], 2 / 7)
        self.assertAlmostEqual(result["precision_lower"], 2 / 16)
        self.assertAlmostEqual(result["precision_upper"], 12 / 16)
        self.assertAlmostEqual(result["recall_lower"], 2 / 15)
        self.assertAlmostEqual(result["recall_upper"], 12 / 17)

    def test_no_uncertainty_collapses_bounds(self):
        result = evaluate([pair("yes", True), pair("no", True), pair("yes", False)])
        for metric in ("precision", "recall"):
            for suffix in ("", "_lower", "_upper"):
                self.assertEqual(result[metric + suffix], 0.5)

    def test_zero_denominators(self):
        empty = evaluate([])
        self.assertEqual(empty["total"], 0)
        self.assertEqual(empty["weighted_total"], 0)
        for metric in ("precision", "recall"):
            for suffix in ("", "_lower", "_upper"):
                self.assertIsNone(empty[metric + suffix])
        missed = evaluate([pair("yes", False)])
        self.assertEqual(missed["recall"], 0)
        self.assertIsNone(missed["precision"])
        selected = evaluate([pair("no", True)])
        self.assertEqual(selected["precision"], 0)
        self.assertIsNone(selected["recall"])

    def test_only_uncertain(self):
        result = evaluate([pair("uncertain", True), pair("uncertain", False)])
        for metric in ("precision", "recall"):
            self.assertIsNone(result[metric])
            self.assertEqual(result[metric + "_lower"], 0)
            self.assertEqual(result[metric + "_upper"], 1)
        self.assertIsNone(evaluate([pair("uncertain", True)])["recall_lower"])
        self.assertIsNone(evaluate([pair("uncertain", False)])["recall_upper"])

    def test_reject_invalid_inputs(self):
        for probability in (0, -1, 1.01, float("nan"), float("inf"), True, "0.5", None):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                evaluate([pair("yes", True, probability)])
        for row in (pair("unknown", True), pair("no", "False"), pair("yes", 1)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                evaluate([row])
