"""Calibrate fraud scores using validation labels, never test labels.

Run: python calibration.py /path/to/creditcard.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]


def run(csv, output):
    data = pd.read_csv(csv).sort_values("Time", kind="stable").reset_index(drop=True)
    if not set(FEATURES + ["Class"]).issubset(data.columns):
        raise ValueError("Missing required ULB columns")
    if data[FEATURES + ["Class"]].isna().any().any():
        raise ValueError("Missing values in required columns")
    a, b = int(len(data) * 0.6), int(len(data) * 0.8)
    train, valid, test = data.iloc[:a], data.iloc[a:b], data.iloc[b:]
    model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced")
    )
    model.fit(train[FEATURES], train.Class)
    valid_scores = model.predict_proba(valid[FEATURES])[:, 1]
    raw = model.predict_proba(test[FEATURES])[:, 1]
    # Fit the calibration mapping on validation data only.
    calibrator = LogisticRegression(max_iter=1000, random_state=42)
    valid_logits = logit(np.clip(valid_scores, 1e-12, 1 - 1e-12))
    calibrator.fit(valid_logits.reshape(-1, 1), valid.Class)
    test_logits = logit(np.clip(raw, 1e-12, 1 - 1e-12))
    calibrated = calibrator.predict_proba(test_logits.reshape(-1, 1))[:, 1]

    results = []
    for name, scores in [("raw", raw), ("platt_validation", calibrated)]:
        review_count = int(np.ceil(len(test) * 0.005))
        selected = np.argsort(-scores, kind="stable")[:review_count]
        results.append({
            "method": name,
            "test_rows": len(test),
            "fraud": int(test.Class.sum()),
            "average_precision": float(average_precision_score(test.Class, scores)),
            "roc_auc": float(roc_auc_score(test.Class, scores)),
            "brier": float(brier_score_loss(test.Class, scores)),
            "log_loss": float(log_loss(test.Class, scores)),
            "mean_score": float(scores.mean()),
            "actual_rate": float(test.Class.mean()),
            "top_0_5pct_fraud": int(test.iloc[selected].Class.sum()),
        })
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "calibration_comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("calibration_results"))
    args = parser.parse_args()
    run(args.csv, args.output)
