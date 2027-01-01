import unittest

from scripts.score_attempts import DEMO_RECORDS, score_attempts


class PairedMetricsTests(unittest.TestCase):
    def test_balanced_demo(self):
        result = score_attempts(DEMO_RECORDS)
        self.assertEqual(result["examples"], 4)
        self.assertEqual(result["accuracy_first"], 0.5)
        self.assertEqual(result["accuracy_second"], 0.5)
        self.assertEqual(result["accuracy_delta"], 0.0)
        self.assertEqual(result["incorrect_to_correct_count"], 1)
        self.assertEqual(result["correct_to_incorrect_count"], 1)
        self.assertEqual(result["correction_rate_given_first_incorrect"], 0.5)
        self.assertEqual(result["regression_rate_given_first_correct"], 0.5)

    def test_zero_denominators(self):
        result = score_attempts([{"first_correct": True, "second_correct": True}])
        self.assertIsNone(result["correction_rate_given_first_incorrect"])
        self.assertEqual(result["regression_rate_given_first_correct"], 0.0)
        result = score_attempts([{"first_correct": False, "second_correct": True}])
        self.assertIsNone(result["regression_rate_given_first_correct"])
        self.assertEqual(result["accuracy_delta"], 1.0)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            score_attempts([])
        with self.assertRaises(ValueError):
            score_attempts([{"first_correct": 1, "second_correct": True}])


if __name__ == "__main__":
    unittest.main()
