# Step by Step

This guide follows the actual project workflow and source code. Each numbered row points to the corresponding source line; multi-line expressions should be read as a unit.

## Project overview

I sorted transactions chronologically, selected a model using validation average precision, and measured fraud caught at fixed review budgets against simpler policies.

## Main technical decision

I kept the latest 20% untouched for testing and focused on analyst workload and false alarms rather than claiming that model scores equal financial savings.

## Project workflow

1. Read the public ULB/Worldline transactions and sort stably by `Time`.
2. Split records chronologically into 60% training, 20% validation and 20% held-out testing.
3. Compare class-weighted logistic regression and histogram gradient boosting using validation average precision.
4. Use the chosen model to rank test transactions and create fixed review-capacity queues.
5. Compare fraud found and false alarms with amount-only and first-come review baselines.
6. Run calibration, error audits, duplicate sensitivity and time-window checks as separate retrospective analyses.

## Key code decisions

- `sort_values("Time"`: Sorting by elapsed time gives an ordered evaluation rather than randomly mixing earlier and later transactions.
- `average_precision_score`: Average precision focuses on ranking rare fraud labels, which is more informative here than overall accuracy.
- `class_weight="balanced"`: Adjusts the logistic model's training loss for the severe imbalance between fraud and nonfraud labels.
- `HistGradientBoostingClassifier`: Provides a nonlinear alternative to compare with the simpler linear model.
- `np.ceil(`: Rounds review capacity up to a whole number of transactions, because a partial alert cannot be reviewed.
- `roc_auc_score`: Measures ranking across thresholds, while review-budget metrics show the actual analyst workload.
- `Brier`: A probability error metric; raw ranking scores should not automatically be treated as calibrated risk.

## Main source file: `real_data_risk.py`

The table follows the source file in order and keeps the original line numbers. Empty lines and closing punctuation are omitted; read multiline expressions together.

| Line | Code | What it does and why I used it |
|---:|---|---|
| 1 | `"""Evaluate fraud detection and review workload on the public ULB dataset.` | States the purpose of this script or function for readers of the source. |
| 3 | `Usage: python real_data_risk.py path/to/creditcard.csv` | Shows the required command-line argument: the path to the original creditcard.csv file. |
| 4 | `"""` | States the purpose of this script or function for readers of the source. |
| 5 | `import argparse` | Makes argparse available from the installed Python package for the operations in this script. |
| 6 | `import json` | Makes json available from the installed Python package for the operations in this script. |
| 7 | `from pathlib import Path` | Makes Path available from pathlib for the operations in this script. |
| 9 | `import numpy as np` | Makes numpy as np available from the installed Python package for the operations in this script. |
| 10 | `import pandas as pd` | Makes pandas as pd available from the installed Python package for the operations in this script. |
| 11 | `from sklearn.ensemble import HistGradientBoostingClassifier` | Compares a nonlinear model with the simpler weighted logistic baseline. |
| 12 | `from sklearn.linear_model import LogisticRegression` | Makes LogisticRegression available from sklearn.linear_model for the operations in this script. |
| 13 | `from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss` | Selects the model by rare-event ranking quality on validation, not by test performance. |
| 14 | `from sklearn.pipeline import make_pipeline` | Makes make_pipeline available from sklearn.pipeline for the operations in this script. |
| 15 | `from sklearn.preprocessing import StandardScaler` | Makes StandardScaler available from sklearn.preprocessing for the operations in this script. |
| 17 | `FEATURES = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]` | The elapsed-time column determines ordering; it is not a full calendar timestamp. |
| 20 | `def read_data(path):` | Defines read_data as a reusable unit, keeping its inputs and output separate from the rest of the pipeline. |
| 21 | `    data = pd.read_csv(path)` | Reads the selected CSV columns into a pandas table, keeping source loading separate from transformations. |
| 22 | `    missing = set(FEATURES + ["Class"]) - set(data.columns)` | Stores set(FEATURES + ["Class"]) - set(data.columns) in missing; this value is used by the following analysis step. |
| 23 | `    if missing:` | Runs the following block only when missing is true. |
| 24 | `        raise ValueError(f"Missing columns: {sorted(missing)}")` | Stops the pipeline with ValueError(f"Missing columns: {sorted(missing)}") instead of publishing an inconsistent result. |
| 25 | `    if data[FEATURES + ["Class"]].isna().any().any():` | Runs the following block only when data[FEATURES + ["Class"]].isna().any().any() is true. |
| 26 | `        raise ValueError("Missing values need investigation before training")` | Stops the pipeline with ValueError("Missing values need investigation before training") instead of publishing an inconsistent result. |
| 27 | `    if not data.Class.isin([0, 1]).all():` | Runs the following block only when not data.Class.isin([0, 1]).all() is true. |
| 28 | `        raise ValueError("Class must contain only 0 and 1")` | Stops the pipeline with ValueError("Class must contain only 0 and 1") instead of publishing an inconsistent result. |
| 29 | `    if not np.isfinite(data[FEATURES].to_numpy()).all():` | Runs the following block only when not np.isfinite(data[FEATURES].to_numpy()).all() is true. |
| 30 | `        raise ValueError("Feature values must be finite")` | Stops the pipeline with ValueError("Feature values must be finite") instead of publishing an inconsistent result. |
| 31 | `    if (data.Amount &lt; 0).any():` | Runs the following block only when (data.Amount < 0).any() is true. |
| 32 | `        raise ValueError("Transaction amounts must be nonnegative")` | Stops the pipeline with ValueError("Transaction amounts must be nonnegative") instead of publishing an inconsistent result. |
| 33 | `    return data.sort_values("Time", kind="stable").reset_index(drop=True)` | Orders transactions by elapsed time before making chronological splits. |
| 36 | `def split_by_time(data):` | Defines split_by_time as a reusable unit, keeping its inputs and output separate from the rest of the pipeline. |
| 37 | `    """Keep the newest 20% untouched for testing."""` | States the purpose of this script or function for readers of the source. |
| 38 | `    n = len(data)` | Stores len(data) in n; this value is used by the following analysis step. |
| 39 | `    a, b = int(n * 0.6), int(n * 0.8)` | Calculates the 60% and 80% row boundaries for chronological training, validation and test partitions. |
| 40 | `    train, valid, test = data.iloc[:a], data.iloc[a:b], data.iloc[b:]` | Selects the specified rows or columns; for time series, the boundary determines which observations are visible. |
| 41 | `    for name, part in [("train", train), ("validation", valid), ("test", test)]:` | Repeats the following operation for each name, part taken from [("train", train), ("validation", valid), ("test", test)]. |
| 42 | `        if part.Class.nunique() != 2:` | Runs the following block only when part.Class.nunique() != 2 is true. |
| 43 | `            raise ValueError(f"{name} needs both fraud and genuine examples")` | Stops the pipeline with ValueError(f"{name} needs both fraud and genuine examples") instead of publishing an inconsistent result. |
| 44 | `    return train, valid, test` | Returns train, valid, test to the caller rather than storing it in a global variable. |
| 47 | `def review_table(frame, scores, capacities=(0.001, 0.005, 0.01, 0.02)):` | Defines review_table as a reusable unit, keeping its inputs and output separate from the rest of the pipeline. |
| 48 | `    """Rank alerts by score and evaluate a fixed review budget."""` | States the purpose of this script or function for readers of the source. |
| 49 | `    ranked = frame[["Amount", "Class"]].copy()` | Stores frame[["Amount", "Class"]].copy() in ranked; this value is used by the following analysis step. |
| 50 | `    ranked["score"] = scores` | Stores scores in ranked["score"]; this value is used by the following analysis step. |
| 51 | `    ranked = ranked.sort_values("score", ascending=False, kind="stable")` | Sorts records in the specified order before reporting or chronological evaluation. |
| 52 | `    fraud_count = int(ranked.Class.sum())` | Totals the specified observations after the current filter or grouping. |
| 53 | `    rows = []` | Stores [] in rows; this value is used by the following analysis step. |
| 54 | `    for share in capacities:` | Repeats the following operation for each share taken from capacities. |
| 55 | `        count = max(1, int(np.ceil(len(ranked) * share)))` | Converts a fractional review budget into a whole number of alerts. |
| 56 | `        chosen = ranked.head(count)` | Stores ranked.head(count) in chosen; this value is used by the following analysis step. |
| 57 | `        caught = int(chosen.Class.sum())` | Totals the specified observations after the current filter or grouping. |
| 58 | `        rows.append({` | Starts a result record for a review-capacity threshold, including alerts and detected fraud. |
| 59 | `            "review_share": share,` | Specifies "review_share": share as an input field, configuration value, or output label for the surrounding statement. |
| 60 | `            "alerts": count,` | Specifies "alerts": count as an input field, configuration value, or output label for the surrounding statement. |
| 61 | `            "fraud_found": caught,` | Specifies "fraud_found": caught as an input field, configuration value, or output label for the surrounding statement. |
| 62 | `            "false_alarms": count - caught,` | Specifies "false_alarms": count - caught as an input field, configuration value, or output label for the surrounding statement. |
| 63 | `            "precision": caught / count,` | Specifies "precision": caught / count as an input field, configuration value, or output label for the surrounding statement. |
| 64 | `            "recall": caught / fraud_count,` | Specifies "recall": caught / fraud_count as an input field, configuration value, or output label for the surrounding statement. |
| 65 | `            "fraud_amount_flagged": round(float(chosen.loc[chosen.Class == 1, "Amount"].sum()), 2),` | Rounds the stated measure at this step; the precision should match the reporting unit. |
| 67 | `    return pd.DataFrame(rows)` | Returns pd.DataFrame(rows) to the caller rather than storing it in a global variable. |
| 70 | `def compare_review_policies(frame, scores, capacities=(0.001, 0.005, 0.01, 0.02)):` | Defines compare_review_policies as a reusable unit, keeping its inputs and output separate from the rest of the pipeline. |
| 71 | `    """Compare model alerts with amount-only and first-come review queues."""` | States the purpose of this script or function for readers of the source. |
| 72 | `    policies = {` | Stores { in policies; this value is used by the following analysis step. |
| 73 | `        "model": np.asarray(scores),` | Specifies "model": np.asarray(scores) as an input field, configuration value, or output label for the surrounding statement. |
| 74 | `        "amount_only": frame.Amount.to_numpy(),` | Specifies "amount_only": frame.Amount.to_numpy() as an input field, configuration value, or output label for the surrounding statement. |
| 75 | `        "first_come": -np.arange(len(frame)),` | Specifies "first_come": -np.arange(len(frame)) as an input field, configuration value, or output label for the surrounding statement. |
| 77 | `    tables = []` | Stores [] in tables; this value is used by the following analysis step. |
| 78 | `    for name, ranking in policies.items():` | Repeats the following operation for each name, ranking taken from policies.items(). |
| 79 | `        table = review_table(frame, ranking, capacities)` | Stores review_table(frame, ranking, capacities) in table; this value is used by the following analysis step. |
| 80 | `        table.insert(0, "policy", name)` | Adds the policy name as the first column so baseline results can be compared side by side. |
| 81 | `        tables.append(table)` | Collects this policy's review-capacity results for the final combined table. |
| 82 | `    result = pd.concat(tables, ignore_index=True)` | Stores pd.concat(tables, ignore_index=True) in result; this value is used by the following analysis step. |
| 83 | `    result["precision_lift"] = (result.precision / frame.Class.mean()).round(2)` | Rounds the stated measure at this step; the precision should match the reporting unit. |
| 84 | `    return result` | Returns result to the caller rather than storing it in a global variable. |
| 87 | `def scenario_costs(table, total_fraud, review_cost, missed_fraud_cost, false_alarm_cost):` | Defines scenario_costs as a reusable unit, keeping its inputs and output separate from the rest of the pipeline. |
| 88 | `    """Hypothetical costs only, not measured losses or savings."""` | States the purpose of this script or function for readers of the source. |
| 89 | `    result = table.copy()` | Stores table.copy() in result; this value is used by the following analysis step. |
| 90 | `    result["missed_fraud"] = total_fraud - result.fraud_found` | Stores total_fraud - result.fraud_found in result["missed_fraud"]; this value is used by the following analysis step. |
| 91 | `    result["hypothetical_cost"] = (` | Stores ( in result["hypothetical_cost"]; this value is used by the following analysis step. |
| 92 | `        result.alerts * review_cost` | Uses result.alerts * review_cost as part of the surrounding calculation; the adjacent lines complete this statement. |
| 93 | `        + result.missed_fraud * missed_fraud_cost` | Concatenates this component into the date or text expression started above. |
| 94 | `        + result.false_alarms * false_alarm_cost` | Concatenates this component into the date or text expression started above. |
| 95 | `    ).round(2)` | Rounds the stated measure at this step; the precision should match the reporting unit. |
| 96 | `    return result` | Returns result to the caller rather than storing it in a global variable. |
| 99 | `def evaluate(data, output):` | Defines evaluate as a reusable unit, keeping its inputs and output separate from the rest of the pipeline. |
| 100 | `    train, valid, test = split_by_time(data)` | Uses train, valid, test = split_by_time(data) as part of the surrounding calculation; the adjacent lines complete this statement. |
| 101 | `    models = {` | Stores { in models; this value is used by the following analysis step. |
| 102 | `        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced")),` | Weights minority fraud examples more heavily in logistic regression training. |
| 103 | `        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, l2_regularization=1, random_state=42),` | Compares a nonlinear model with the simpler weighted logistic baseline. |
| 105 | `    # Select a model using validation data only. Never select on the test set.` | Select a model using validation data only. Never select on the test set. This documents the choice immediately below. |
| 106 | `    scored = []` | Stores [] in scored; this value is used by the following analysis step. |
| 107 | `    for name, model in models.items():` | Repeats the following operation for each name, model taken from models.items(). |
| 108 | `        model.fit(train[FEATURES], train.Class)` | Fits the model using the explicitly supplied training features and targets. |
| 109 | `        probability = model.predict_proba(valid[FEATURES])[:, 1]` | Produces scores used to rank transactions for a fixed-size review queue. |
| 110 | `        scored.append((average_precision_score(valid.Class, probability), name, model))` | Selects the model by rare-event ranking quality on validation, not by test performance. |
| 111 | `    _, winner, model = max(scored, key=lambda row: row[0])` | Uses _, winner, model = max(scored, key=lambda row: row[0]) as part of the surrounding calculation; the adjacent lines complete this statement. |
| 112 | `    scores = model.predict_proba(test[FEATURES])[:, 1]` | Produces scores used to rank transactions for a fixed-size review queue. |
| 113 | `    results = {` | Stores { in results; this value is used by the following analysis step. |
| 114 | `        "dataset_rows": len(data),` | Specifies "dataset_rows": len(data) as an input field, configuration value, or output label for the surrounding statement. |
| 115 | `        "dataset_fraud": int(data.Class.sum()),` | Totals the specified observations after the current filter or grouping. |
| 116 | `        "train_rows": len(train),` | Specifies "train_rows": len(train) as an input field, configuration value, or output label for the surrounding statement. |
| 117 | `        "validation_rows": len(valid),` | Specifies "validation_rows": len(valid) as an input field, configuration value, or output label for the surrounding statement. |
| 118 | `        "test_rows": len(test),` | Specifies "test_rows": len(test) as an input field, configuration value, or output label for the surrounding statement. |
| 119 | `        "test_fraud": int(test.Class.sum()),` | Totals the specified observations after the current filter or grouping. |
| 120 | `        "selected_model": winner,` | Specifies "selected_model": winner as an input field, configuration value, or output label for the surrounding statement. |
| 121 | `        "validation_average_precision": round(max(row[0] for row in scored), 6),` | Rounds the stated measure at this step; the precision should match the reporting unit. |
| 122 | `        "test_average_precision": round(float(average_precision_score(test.Class, scores)), 6),` | Selects the model by rare-event ranking quality on validation, not by test performance. |
| 123 | `        "test_roc_auc": round(float(roc_auc_score(test.Class, scores)), 6),` | Measures ranking across thresholds, alongside queue-based operational metrics. |
| 124 | `        "test_brier_score": round(float(brier_score_loss(test.Class, scores)), 6),` | Checks probability error; uncalibrated scores are not automatically usable as fraud probabilities. |
| 125 | `        "test_fraud_rate": round(float(test.Class.mean()), 6),` | Rounds the stated measure at this step; the precision should match the reporting unit. |
| 127 | `    output.mkdir(parents=True, exist_ok=True)` | Uses output.mkdir(parents=True, exist_ok=True) as part of the surrounding calculation; the adjacent lines complete this statement. |
| 128 | `    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")` | Writes the calculated result to a reproducible output file. |
| 129 | `    policies = compare_review_policies(test, scores)` | Stores compare_review_policies(test, scores) in policies; this value is used by the following analysis step. |
| 130 | `    policies.to_csv(output / "review_capacity.csv", index=False)` | Exports the resulting table as CSV so the calculation can be checked independently. |
| 131 | `    scenario = scenario_costs(` | Stores scenario_costs( in scenario; this value is used by the following analysis step. |
| 132 | `        policies, int(test.Class.sum()),` | Totals the specified observations after the current filter or grouping. |
| 133 | `        review_cost=5, missed_fraud_cost=200, false_alarm_cost=10,` | Stores 5, missed_fraud_cost=200, false_alarm_cost=10, in review_cost; this value is used by the following analysis step. |
| 135 | `    scenario.to_csv(output / "hypothetical_cost_scenario.csv", index=False)` | Exports the resulting table as CSV so the calculation can be checked independently. |
| 136 | `    print(json.dumps(results, indent=2))` | Prints the calculated result so the exported output can be checked. |
| 137 | `    print(policies.to_string(index=False))` | Prints the calculated result so the exported output can be checked. |
| 138 | `    print("Financial cost figures use hypothetical assumptions only.")` | Prints the calculated result so the exported output can be checked. |
| 139 | `    return results` | Returns results to the caller rather than storing it in a global variable. |
| 142 | `def main():` | Defines main as a reusable unit, keeping its inputs and output separate from the rest of the pipeline. |
| 143 | `    parser = argparse.ArgumentParser()` | Stores argparse.ArgumentParser() in parser; this value is used by the following analysis step. |
| 144 | `    parser.add_argument("csv", type=Path, help="Original creditcard.csv from ULB / Worldline")` | Uses parser.add_argument("csv", type=Path, help="Original creditcard.csv from ULB / Worldline") as part of the surrounding calculation; the adjacent lines complete this statement. |
| 145 | `    parser.add_argument("--output", type=Path, default=Path("real_results"))` | Uses parser.add_argument("--output", type=Path, default=Path("real_results")) as part of the surrounding calculation; the adjacent lines complete this statement. |
| 146 | `    args = parser.parse_args()` | Stores parser.parse_args() in args; this value is used by the following analysis step. |
| 147 | `    evaluate(read_data(args.csv), args.output)` | Uses evaluate(read_data(args.csv), args.output) as part of the surrounding calculation; the adjacent lines complete this statement. |
| 150 | `if __name__ == "__main__":` | Runs the following block only when __name__ == "__main__" is true. |
| 151 | `    main()` | Uses main() as part of the surrounding calculation; the adjacent lines complete this statement. |


## Interpretation

See [README](README.md) for the results, data sources, and limitations. Code execution alone does not establish generalization or business impact.
