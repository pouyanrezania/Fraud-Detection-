"""Check that published real-data reports agree with each other.

These checks validate committed outputs; they do not rerun the private-sized
dataset. For full reproduction, download the original ULB CSV separately.
"""
import csv
import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads((ROOT / path).read_text())


class PublishedResultsTests(unittest.TestCase):
    def test_dataset_splits_and_fraud_counts(self):
        metrics = read_json("real_results/metrics.json")
        self.assertEqual(metrics["dataset_rows"], 284807)
        self.assertEqual(
            metrics["train_rows"] + metrics["validation_rows"] + metrics["test_rows"],
            metrics["dataset_rows"],
        )
        self.assertEqual(
            metrics["train_fraud"] + metrics["validation_fraud"] + metrics["test_fraud"],
            metrics["dataset_fraud"],
        )

    def test_calibration_and_audit_use_same_test_period(self):
        base = read_json("real_results/metrics.json")
        cal = read_json("calibration_comparison.json")
        audit = read_json("error_results/error_audit.json")
        self.assertEqual([row["method"] for row in cal], ["raw", "platt_validation"])
        for row in cal:
            self.assertEqual(row["test_rows"], base["test_rows"])
            self.assertEqual(row["fraud"], base["test_fraud"])
            self.assertEqual(row["top_0_5pct_fraud"], audit["true_positives"])
        self.assertAlmostEqual(cal[0]["average_precision"], base["test_average_precision"], places=5)
        self.assertAlmostEqual(cal[0]["roc_auc"], base["test_roc_auc"], places=5)
        self.assertLess(cal[1]["brier"], cal[0]["brier"])
        self.assertEqual(audit["alerts"], math.ceil(base["test_rows"] * 0.005))
        self.assertEqual(audit["true_positives"] + audit["false_positives"], audit["alerts"])
        self.assertEqual(audit["true_positives"] + audit["false_negatives"], base["test_fraud"])
        self.assertAlmostEqual(audit["recall"], audit["true_positives"] / base["test_fraud"])
        self.assertAlmostEqual(audit["precision"], audit["true_positives"] / audit["alerts"])

    def test_deduplication_accounting(self):
        metrics = read_json("sensitivity_metrics.json")
        self.assertEqual(
            metrics["original"]["rows"] - metrics["deduplicated"]["rows"],
            metrics["duplicate_rows_removed"],
        )
        self.assertEqual(metrics["duplicate_rows_removed"], 1081)

    def test_time_windows_cover_test_rows(self):
        base = read_json("real_results/metrics.json")
        with (ROOT / "time_results/time_windows.csv").open(newline="") as handle:
            windows = list(csv.DictReader(handle))
        self.assertEqual(len(windows), 4)
        self.assertEqual(sum(int(r["transactions"]) for r in windows), base["test_rows"])
        self.assertEqual(sum(int(r["fraud"]) for r in windows), base["test_fraud"])
        for row in windows:
            k = int(row["alerts_at_0_5pct"])
            hits = int(row["fraud_found_at_0_5pct"])
            fraud = int(row["fraud"])
            self.assertEqual(k, math.ceil(int(row["transactions"]) * 0.005))
            self.assertEqual(k, hits + int(row["false_alarms"]))
            self.assertAlmostEqual(float(row["precision_at_0_5pct"]), hits / k)
            if fraud:
                self.assertAlmostEqual(float(row["recall_at_0_5pct"]), hits / fraud)

    def test_review_capacity_accounting(self):
        base = read_json("real_results/metrics.json")
        with (ROOT / "real_results/review_capacity.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertGreaterEqual(len(rows), 4)
        for row in rows:
            alerts = int(row["alerts"])
            hits = int(row["fraud_found"])
            self.assertEqual(alerts, hits + int(row["false_alarms"]))
            self.assertAlmostEqual(float(row["precision"]), hits / alerts)
            self.assertAlmostEqual(float(row["recall"]), hits / base["test_fraud"])


if __name__ == "__main__":
    unittest.main()
