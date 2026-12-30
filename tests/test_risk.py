"""Small deterministic tests; these do not substitute for real-data validation."""
import unittest
import numpy as np
import pandas as pd
from real_data_risk import review_table, split_by_time


class RiskTests(unittest.TestCase):
    def test_review_budget_and_counts(self):
        frame = pd.DataFrame({"Amount": [10, 20, 30, 40], "Class": [0, 1, 0, 1]})
        scores = np.array([0.2, 0.9, 0.1, 0.8])
        result = review_table(frame, scores, capacities=(0.25, 0.5))
        self.assertEqual(result.alerts.tolist(), [1, 2])
        self.assertEqual(result.fraud_found.tolist(), [1, 2])
        self.assertEqual(result.false_alarms.tolist(), [0, 0])
        self.assertEqual(result.fraud_amount_flagged.tolist(), [20, 60])

    def test_time_ordered_split(self):
        frame = pd.DataFrame({"Time": range(20), "Class": [0, 1] * 10})
        train, valid, test = split_by_time(frame)
        self.assertEqual((len(train), len(valid), len(test)), (12, 4, 4))
        self.assertLess(train.Time.max(), valid.Time.min())
        self.assertLess(valid.Time.max(), test.Time.min())


if __name__ == "__main__":
    unittest.main()
