"""Small deterministic tests; these do not substitute for real-data validation."""
import unittest
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from real_data_risk import review_table, split_by_time, compare_review_policies, scenario_costs
from risk_dashboard import build_report


class RiskTests(unittest.TestCase):
    def test_review_budget_and_counts(self):
        frame = pd.DataFrame({"Amount": [10, 20, 30, 40], "Class": [0, 1, 0, 1]})
        scores = np.array([0.2, 0.9, 0.1, 0.8])
        result = review_table(frame, scores, capacities=(0.25, 0.5))
        self.assertEqual(result.alerts.tolist(), [1, 2])
        self.assertEqual(result.fraud_found.tolist(), [1, 2])
        self.assertEqual(result.false_alarms.tolist(), [0, 0])
        self.assertEqual(result.fraud_amount_flagged.tolist(), [20, 60])

    def test_policy_baselines_and_cost_scenario(self):
        frame = pd.DataFrame({"Amount": [100, 20, 30, 40], "Class": [0, 1, 0, 1]})
        scores = np.array([0.1, 0.9, 0.2, 0.8])
        table = compare_review_policies(frame, scores, capacities=(0.5,))
        self.assertEqual(set(table.policy), {"model", "amount_only", "first_come"})
        model = table.loc[table.policy == "model"].iloc[0]
        amount = table.loc[table.policy == "amount_only"].iloc[0]
        self.assertEqual(model.fraud_found, 2)
        self.assertEqual(amount.fraud_found, 1)
        scenario = scenario_costs(table, total_fraud=2, review_cost=5,
                                  missed_fraud_cost=200, false_alarm_cost=10)
        self.assertEqual(scenario.loc[scenario.policy == "model", "hypothetical_cost"].iloc[0], 10)
        self.assertEqual(scenario.loc[scenario.policy == "amount_only", "hypothetical_cost"].iloc[0], 220)

    def test_dashboard_from_saved_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "metrics.json").write_text(json.dumps({
                "test_rows": 4, "test_fraud": 2, "selected_model": "logistic",
                "test_average_precision": 0.8, "test_roc_auc": 0.9,
                "test_fraud_rate": 0.5,
            }))
            frame = pd.DataFrame({"Amount": [100, 20, 30, 40], "Class": [0, 1, 0, 1]})
            table = compare_review_policies(frame, np.array([0.1, 0.9, 0.2, 0.8]), (0.5,))
            table.to_csv(folder / "review_capacity.csv", index=False)
            scenario_costs(table, 2, 5, 200, 10).to_csv(
                folder / "hypothetical_cost_scenario.csv", index=False)
            output = build_report(folder)
            self.assertIn("Fraud Review Capacity", output.read_text())
            self.assertIn("Not measured savings", output.read_text())

    def test_time_ordered_split(self):
        frame = pd.DataFrame({"Time": range(20), "Class": [0, 1] * 10})
        train, valid, test = split_by_time(frame)
        self.assertEqual((len(train), len(valid), len(test)), (12, 4, 4))
        self.assertLess(train.Time.max(), valid.Time.min())
        self.assertLess(valid.Time.max(), test.Time.min())


if __name__ == "__main__":
    unittest.main()
