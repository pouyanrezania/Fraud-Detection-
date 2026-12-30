"""Evaluate alert errors and bootstrap uncertainty on held-out ULB data."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]


def audit(csv, output, bootstraps=400):
    data = pd.read_csv(csv).sort_values("Time", kind="stable").reset_index(drop=True)
    if not set(FEATURES + ["Class"]).issubset(data.columns):
        raise ValueError("Missing ULB dataset columns")
    if data[FEATURES + ["Class"]].isna().any().any():
        raise ValueError("Missing data")
    a, b = int(len(data) * .6), int(len(data) * .8)
    train, valid, test = data.iloc[:a], data.iloc[a:b], data.iloc[b:]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced"))
    model.fit(train[FEATURES], train.Class)
    validation_scores = model.predict_proba(valid[FEATURES])[:, 1]
    test_scores = model.predict_proba(test[FEATURES])[:, 1]
    calibrator = LogisticRegression(max_iter=1000, random_state=42)
    calibrator.fit(logit(np.clip(validation_scores, 1e-12, 1-1e-12)).reshape(-1, 1), valid.Class)
    scores = calibrator.predict_proba(logit(np.clip(test_scores, 1e-12, 1-1e-12)).reshape(-1, 1))[:, 1]
    labels = test.Class.to_numpy(dtype=int)
    n = len(labels)
    k = int(np.ceil(n * .005))
    selected = np.zeros(n, dtype=bool)
    selected[np.argsort(-scores, kind="stable")[:k]] = True
    hits = int(labels[selected].sum())
    amount = test.Amount.to_numpy()
    frame = pd.DataFrame({
        "amount_band": pd.cut(amount, bins=np.unique(np.quantile(amount, [0, .25, .5, .75, 1])), include_lowest=True).astype(str),
        "fraud": labels, "alert": selected
    })
    groups = frame.groupby("amount_band", sort=True).agg(
        transactions=("fraud", "size"), fraud=("fraud", "sum"), alerts=("alert", "sum")
    )
    groups["fraud_in_alerts"] = frame[frame.alert].groupby("amount_band").fraud.sum().reindex(groups.index, fill_value=0)
    groups["fraud_missed"] = groups.fraud - groups.fraud_in_alerts
    rng = np.random.default_rng(2026)
    recalls, precisions, aps = [], [], []
    for _ in range(bootstraps):
        idx = rng.integers(0, n, n)
        y, s = labels[idx], scores[idx]
        if not y.sum():
            continue
        top = np.argsort(-s, kind="stable")[:k]
        found = int(y[top].sum())
        recalls.append(found / int(y.sum()))
        precisions.append(found / k)
        aps.append(float(average_precision_score(y, s)))
    bounds = lambda x: [round(float(v), 6) for v in np.quantile(x, [.025, .5, .975])]
    result = {
        "test_rows": n, "test_fraud": int(labels.sum()), "review_share": .005,
        "alerts": k, "true_positives": hits, "false_positives": k-hits,
        "false_negatives": int(labels.sum())-hits, "precision": hits/k,
        "recall": hits/int(labels.sum()),
        "missed_fraud_amount_sum": round(float(amount[(~selected)&(labels==1)].sum()), 2),
        "flagged_fraud_amount_sum": round(float(amount[selected&(labels==1)].sum()), 2),
        "bootstrap_method": "iid transaction bootstrap, not time-clustered",
        "bootstrap_replicates": len(recalls),
        "bootstrap_recall_95pct": bounds(recalls),
        "bootstrap_precision_95pct": bounds(precisions),
        "bootstrap_average_precision_95pct": bounds(aps)
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "error_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    groups.reset_index().to_csv(output / "amount_band_audit.csv", index=False)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("error_results"))
    args = parser.parse_args()
    audit(args.csv, args.output)
