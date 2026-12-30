"""Evaluate fraud detection and review workload on the public ULB dataset.

Usage: python real_data_risk.py path/to/creditcard.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]


def read_data(path):
    data = pd.read_csv(path)
    missing = set(FEATURES + ["Class"]) - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if data[FEATURES + ["Class"]].isna().any().any():
        raise ValueError("Missing values need investigation before training")
    if not data.Class.isin([0, 1]).all():
        raise ValueError("Class must contain only 0 and 1")
    if not np.isfinite(data[FEATURES].to_numpy()).all():
        raise ValueError("Feature values must be finite")
    if (data.Amount < 0).any():
        raise ValueError("Transaction amounts must be nonnegative")
    return data.sort_values("Time", kind="stable").reset_index(drop=True)


def split_by_time(data):
    """Keep the newest 20% untouched for testing."""
    n = len(data)
    a, b = int(n * 0.6), int(n * 0.8)
    train, valid, test = data.iloc[:a], data.iloc[a:b], data.iloc[b:]
    for name, part in [("train", train), ("validation", valid), ("test", test)]:
        if part.Class.nunique() != 2:
            raise ValueError(f"{name} needs both fraud and genuine examples")
    return train, valid, test


def review_table(frame, scores, capacities=(0.001, 0.005, 0.01, 0.02)):
    """Rank alerts by score and evaluate a fixed review budget."""
    ranked = frame[["Amount", "Class"]].copy()
    ranked["score"] = scores
    ranked = ranked.sort_values("score", ascending=False, kind="stable")
    fraud_count = int(ranked.Class.sum())
    rows = []
    for share in capacities:
        count = max(1, int(np.ceil(len(ranked) * share)))
        chosen = ranked.head(count)
        caught = int(chosen.Class.sum())
        rows.append({
            "review_share": share,
            "alerts": count,
            "fraud_found": caught,
            "false_alarms": count - caught,
            "precision": caught / count,
            "recall": caught / fraud_count,
            "fraud_amount_flagged": round(float(chosen.loc[chosen.Class == 1, "Amount"].sum()), 2),
        })
    return pd.DataFrame(rows)


def compare_review_policies(frame, scores, capacities=(0.001, 0.005, 0.01, 0.02)):
    """Compare model alerts with amount-only and first-come review queues."""
    policies = {
        "model": np.asarray(scores),
        "amount_only": frame.Amount.to_numpy(),
        "first_come": -np.arange(len(frame)),
    }
    tables = []
    for name, ranking in policies.items():
        table = review_table(frame, ranking, capacities)
        table.insert(0, "policy", name)
        tables.append(table)
    result = pd.concat(tables, ignore_index=True)
    result["precision_lift"] = (result.precision / frame.Class.mean()).round(2)
    return result


def scenario_costs(table, total_fraud, review_cost, missed_fraud_cost, false_alarm_cost):
    """Hypothetical costs only, not measured losses or savings."""
    result = table.copy()
    result["missed_fraud"] = total_fraud - result.fraud_found
    result["hypothetical_cost"] = (
        result.alerts * review_cost
        + result.missed_fraud * missed_fraud_cost
        + result.false_alarms * false_alarm_cost
    ).round(2)
    return result


def evaluate(data, output):
    train, valid, test = split_by_time(data)
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced")),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, l2_regularization=1, random_state=42),
    }
    # Select a model using validation data only. Never select on the test set.
    scored = []
    for name, model in models.items():
        model.fit(train[FEATURES], train.Class)
        probability = model.predict_proba(valid[FEATURES])[:, 1]
        scored.append((average_precision_score(valid.Class, probability), name, model))
    _, winner, model = max(scored, key=lambda row: row[0])
    scores = model.predict_proba(test[FEATURES])[:, 1]
    results = {
        "dataset_rows": len(data),
        "dataset_fraud": int(data.Class.sum()),
        "train_rows": len(train),
        "validation_rows": len(valid),
        "test_rows": len(test),
        "test_fraud": int(test.Class.sum()),
        "selected_model": winner,
        "validation_average_precision": round(max(row[0] for row in scored), 6),
        "test_average_precision": round(float(average_precision_score(test.Class, scores)), 6),
        "test_roc_auc": round(float(roc_auc_score(test.Class, scores)), 6),
        "test_brier_score": round(float(brier_score_loss(test.Class, scores)), 6),
        "test_fraud_rate": round(float(test.Class.mean()), 6),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    policies = compare_review_policies(test, scores)
    policies.to_csv(output / "review_capacity.csv", index=False)
    scenario = scenario_costs(
        policies, int(test.Class.sum()),
        review_cost=5, missed_fraud_cost=200, false_alarm_cost=10,
    )
    scenario.to_csv(output / "hypothetical_cost_scenario.csv", index=False)
    print(json.dumps(results, indent=2))
    print(policies.to_string(index=False))
    print("Financial cost figures use hypothetical assumptions only.")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path, help="Original creditcard.csv from ULB / Worldline")
    parser.add_argument("--output", type=Path, default=Path("real_results"))
    args = parser.parse_args()
    evaluate(read_data(args.csv), args.output)


if __name__ == "__main__":
    main()
