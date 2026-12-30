# Project and Code Explain Step by Step

This document describes the project workflow and explains the source code line by line. For multiline statements, read adjacent lines together.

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

The table follows the actual file **line by line**, including imports, comments and lines that continue a longer expression. For multiline Python statements, read adjacent rows together. Explanations describe what the code does and why that operation belongs in the analysis.

| Line | Code | What it does and why I used it |
|---:|---|---|
| 1 | `"""Evaluate fraud detection and review workload on the public ULB dataset.` | Module or function description, included to explain the purpose of this code. |
| 2 | ` ` | Blank line separating logical steps for readability. |
| 3 | `Usage: python real_data_risk.py path/to/creditcard.csv` | This line contributes Usage: python real_data_risk.py path/to/creditcard.csv to the surrounding operation; I would explain it together with the preceding and following lines. |
| 4 | `"""` | Module or function description, included to explain the purpose of this code. |
| 5 | `import argparse` | Imports argparse for the data-processing or program operations used below. |
| 6 | `import json` | Imports json for the data-processing or program operations used below. |
| 7 | `from pathlib import Path` | Imports Path from pathlib so this script can use those functions or models. |
| 8 | ` ` | Blank line separating logical steps for readability. |
| 9 | `import numpy as np` | Imports numpy as np for the data-processing or program operations used below. |
| 10 | `import pandas as pd` | Imports pandas as pd for the data-processing or program operations used below. |
| 11 | `from sklearn.ensemble import HistGradientBoostingClassifier` | Provides a nonlinear alternative to compare with the simpler linear model. |
| 12 | `from sklearn.linear_model import LogisticRegression` | Imports LogisticRegression from sklearn.linear_model so this script can use those functions or models. |
| 13 | `from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss` | Average precision focuses on ranking rare fraud labels, which is more informative here than overall accuracy. |
| 14 | `from sklearn.pipeline import make_pipeline` | Imports make_pipeline from sklearn.pipeline so this script can use those functions or models. |
| 15 | `from sklearn.preprocessing import StandardScaler` | Imports StandardScaler from sklearn.preprocessing so this script can use those functions or models. |
| 16 | ` ` | Blank line separating logical steps for readability. |
| 17 | `FEATURES = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]` | Assigns the expression ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)] to FEATURES; this prepares a value used by the next analysis step. |
| 18 | ` ` | Blank line separating logical steps for readability. |
| 19 | ` ` | Blank line separating logical steps for readability. |
| 20 | `def read_data(path):` | Starts the read_data helper function; its following indented lines implement this step. |
| 21 | `    data = pd.read_csv(path)` | Reads the specified CSV into data for analysis. |
| 22 | `    missing = set(FEATURES + ["Class"]) - set(data.columns)` | Assigns the expression set(FEATURES + ["Class"]) - set(data.columns) to missing; this prepares a value used by the next analysis step. |
| 23 | `    if missing:` | Checks missing; the following indented lines run only when the condition is true. |
| 24 | `        raise ValueError(f"Missing columns: {sorted(missing)}")` | Stops the analysis with ValueError(f"Missing columns: {sorted(missing)}") rather than continuing with invalid input. |
| 25 | `    if data[FEATURES + ["Class"]].isna().any().any():` | Checks data[FEATURES + ["Class"]].isna().any().any(); the following indented lines run only when the condition is true. |
| 26 | `        raise ValueError("Missing values need investigation before training")` | Stops the analysis with ValueError("Missing values need investigation before training") rather than continuing with invalid input. |
| 27 | `    if not data.Class.isin([0, 1]).all():` | Checks not data.Class.isin([0, 1]).all(); the following indented lines run only when the condition is true. |
| 28 | `        raise ValueError("Class must contain only 0 and 1")` | Stops the analysis with ValueError("Class must contain only 0 and 1") rather than continuing with invalid input. |
| 29 | `    if not np.isfinite(data[FEATURES].to_numpy()).all():` | Checks not np.isfinite(data[FEATURES].to_numpy()).all(); the following indented lines run only when the condition is true. |
| 30 | `        raise ValueError("Feature values must be finite")` | Stops the analysis with ValueError("Feature values must be finite") rather than continuing with invalid input. |
| 31 | `    if (data.Amount &lt; 0).any():` | Checks (data.Amount < 0).any(); the following indented lines run only when the condition is true. |
| 32 | `        raise ValueError("Transaction amounts must be nonnegative")` | Stops the analysis with ValueError("Transaction amounts must be nonnegative") rather than continuing with invalid input. |
| 33 | `    return data.sort_values("Time", kind="stable").reset_index(drop=True)` | Sorting by elapsed time gives an ordered evaluation rather than randomly mixing earlier and later transactions. |
| 34 | ` ` | Blank line separating logical steps for readability. |
| 35 | ` ` | Blank line separating logical steps for readability. |
| 36 | `def split_by_time(data):` | Starts the split_by_time helper function; its following indented lines implement this step. |
| 37 | `    """Keep the newest 20% untouched for testing."""` | Module or function description, included to explain the purpose of this code. |
| 38 | `    n = len(data)` | Assigns the expression len(data) to n; this prepares a value used by the next analysis step. |
| 39 | `    a, b = int(n * 0.6), int(n * 0.8)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 40 | `    train, valid, test = data.iloc[:a], data.iloc[a:b], data.iloc[b:]` | This line contributes train, valid, test = data.iloc[:a], data.iloc[a:b], data.iloc[b:] to the surrounding operation; I would explain it together with the preceding and following lines. |
| 41 | `    for name, part in [("train", train), ("validation", valid), ("test", test)]:` | Loops over [("train", train), ("validation", valid), ("test", test)], assigning each item to name, part so the same operation runs for every item. |
| 42 | `        if part.Class.nunique() != 2:` | Checks part.Class.nunique() != 2; the following indented lines run only when the condition is true. |
| 43 | `            raise ValueError(f"{name} needs both fraud and genuine examples")` | Stops the analysis with ValueError(f"{name} needs both fraud and genuine examples") rather than continuing with invalid input. |
| 44 | `    return train, valid, test` | Returns train, valid, test to the caller as the result of this helper. |
| 45 | ` ` | Blank line separating logical steps for readability. |
| 46 | ` ` | Blank line separating logical steps for readability. |
| 47 | `def review_table(frame, scores, capacities=(0.001, 0.005, 0.01, 0.02)):` | Starts the review_table helper function; its following indented lines implement this step. |
| 48 | `    """Rank alerts by score and evaluate a fixed review budget."""` | Module or function description, included to explain the purpose of this code. |
| 49 | `    ranked = frame[["Amount", "Class"]].copy()` | Assigns the expression frame[["Amount", "Class"]].copy() to ranked; this prepares a value used by the next analysis step. |
| 50 | `    ranked["score"] = scores` | Creates or updates column "score" in ranked using scores. |
| 51 | `    ranked = ranked.sort_values("score", ascending=False, kind="stable")` | Assigns the expression ranked.sort_values("score", ascending=False, kind="stable") to ranked; this prepares a value used by the next analysis step. |
| 52 | `    fraud_count = int(ranked.Class.sum())` | Assigns the expression int(ranked.Class.sum()) to fraud_count; this prepares a value used by the next analysis step. |
| 53 | `    rows = []` | Assigns the expression [] to rows; this prepares a value used by the next analysis step. |
| 54 | `    for share in capacities:` | Loops over capacities, assigning each item to share so the same operation runs for every item. |
| 55 | `        count = max(1, int(np.ceil(len(ranked) * share)))` | Rounds review capacity up to a whole number of transactions, because a partial alert cannot be reviewed. |
| 56 | `        chosen = ranked.head(count)` | Assigns the expression ranked.head(count) to chosen; this prepares a value used by the next analysis step. |
| 57 | `        caught = int(chosen.Class.sum())` | Assigns the expression int(chosen.Class.sum()) to caught; this prepares a value used by the next analysis step. |
| 58 | `        rows.append({` | Begins a multiline expression; the following lines supply its arguments or values. |
| 59 | `            "review_share": share,` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 60 | `            "alerts": count,` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 61 | `            "fraud_found": caught,` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 62 | `            "false_alarms": count - caught,` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 63 | `            "precision": caught / count,` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 64 | `            "recall": caught / fraud_count,` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 65 | `            "fraud_amount_flagged": round(float(chosen.loc[chosen.Class == 1, "Amount"].sum()), 2),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 66 | `        })` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 67 | `    return pd.DataFrame(rows)` | Returns pd.DataFrame(rows) to the caller as the result of this helper. |
| 68 | ` ` | Blank line separating logical steps for readability. |
| 69 | ` ` | Blank line separating logical steps for readability. |
| 70 | `def compare_review_policies(frame, scores, capacities=(0.001, 0.005, 0.01, 0.02)):` | Starts the compare_review_policies helper function; its following indented lines implement this step. |
| 71 | `    """Compare model alerts with amount-only and first-come review queues."""` | Module or function description, included to explain the purpose of this code. |
| 72 | `    policies = {` | Assigns the expression { to policies; this prepares a value used by the next analysis step. |
| 73 | `        "model": np.asarray(scores),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 74 | `        "amount_only": frame.Amount.to_numpy(),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 75 | `        "first_come": -np.arange(len(frame)),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 76 | `    }` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 77 | `    tables = []` | Assigns the expression [] to tables; this prepares a value used by the next analysis step. |
| 78 | `    for name, ranking in policies.items():` | Loops over policies.items(), assigning each item to name, ranking so the same operation runs for every item. |
| 79 | `        table = review_table(frame, ranking, capacities)` | Assigns the expression review_table(frame, ranking, capacities) to table; this prepares a value used by the next analysis step. |
| 80 | `        table.insert(0, "policy", name)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 81 | `        tables.append(table)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 82 | `    result = pd.concat(tables, ignore_index=True)` | Assigns the expression pd.concat(tables, ignore_index=True) to result; this prepares a value used by the next analysis step. |
| 83 | `    result["precision_lift"] = (result.precision / frame.Class.mean()).round(2)` | Creates or updates column "precision_lift" in result using (result.precision / frame.Class.mean()).round(2). |
| 84 | `    return result` | Returns result to the caller as the result of this helper. |
| 85 | ` ` | Blank line separating logical steps for readability. |
| 86 | ` ` | Blank line separating logical steps for readability. |
| 87 | `def scenario_costs(table, total_fraud, review_cost, missed_fraud_cost, false_alarm_cost):` | Starts the scenario_costs helper function; its following indented lines implement this step. |
| 88 | `    """Hypothetical costs only, not measured losses or savings."""` | Module or function description, included to explain the purpose of this code. |
| 89 | `    result = table.copy()` | Assigns the expression table.copy() to result; this prepares a value used by the next analysis step. |
| 90 | `    result["missed_fraud"] = total_fraud - result.fraud_found` | Creates or updates column "missed_fraud" in result using total_fraud - result.fraud_found. |
| 91 | `    result["hypothetical_cost"] = (` | Creates or updates column "hypothetical_cost" in result using (. |
| 92 | `        result.alerts * review_cost` | This line contributes result.alerts * review_cost to the surrounding operation; I would explain it together with the preceding and following lines. |
| 93 | `        + result.missed_fraud * missed_fraud_cost` | This line contributes + result.missed_fraud * missed_fraud_cost to the surrounding operation; I would explain it together with the preceding and following lines. |
| 94 | `        + result.false_alarms * false_alarm_cost` | This line contributes + result.false_alarms * false_alarm_cost to the surrounding operation; I would explain it together with the preceding and following lines. |
| 95 | `    ).round(2)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 96 | `    return result` | Returns result to the caller as the result of this helper. |
| 97 | ` ` | Blank line separating logical steps for readability. |
| 98 | ` ` | Blank line separating logical steps for readability. |
| 99 | `def evaluate(data, output):` | Starts the evaluate helper function; its following indented lines implement this step. |
| 100 | `    train, valid, test = split_by_time(data)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 101 | `    models = {` | Assigns the expression { to models; this prepares a value used by the next analysis step. |
| 102 | `        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced")),` | Adjusts the logistic model's training loss for the severe imbalance between fraud and nonfraud labels. |
| 103 | `        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, l2_regularization=1, random_state=42),` | Provides a nonlinear alternative to compare with the simpler linear model. |
| 104 | `    }` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 105 | `    # Select a model using validation data only. Never select on the test set.` | Documents the reason for the next operation:  |
| 106 | `    scored = []` | Assigns the expression [] to scored; this prepares a value used by the next analysis step. |
| 107 | `    for name, model in models.items():` | Loops over models.items(), assigning each item to name, model so the same operation runs for every item. |
| 108 | `        model.fit(train[FEATURES], train.Class)` | Fits model on the specified training inputs and labels; this is the learning step. |
| 109 | `        probability = model.predict_proba(valid[FEATURES])[:, 1]` | Computes predicted class probabilities and stores them in probability for ranking or evaluation. |
| 110 | `        scored.append((average_precision_score(valid.Class, probability), name, model))` | Average precision focuses on ranking rare fraud labels, which is more informative here than overall accuracy. |
| 111 | `    _, winner, model = max(scored, key=lambda row: row[0])` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 112 | `    scores = model.predict_proba(test[FEATURES])[:, 1]` | Computes predicted class probabilities and stores them in scores for ranking or evaluation. |
| 113 | `    results = {` | Assigns the expression { to results; this prepares a value used by the next analysis step. |
| 114 | `        "dataset_rows": len(data),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 115 | `        "dataset_fraud": int(data.Class.sum()),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 116 | `        "train_rows": len(train),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 117 | `        "validation_rows": len(valid),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 118 | `        "test_rows": len(test),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 119 | `        "test_fraud": int(test.Class.sum()),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 120 | `        "selected_model": winner,` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 121 | `        "validation_average_precision": round(max(row[0] for row in scored), 6),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 122 | `        "test_average_precision": round(float(average_precision_score(test.Class, scores)), 6),` | Average precision focuses on ranking rare fraud labels, which is more informative here than overall accuracy. |
| 123 | `        "test_roc_auc": round(float(roc_auc_score(test.Class, scores)), 6),` | Measures ranking across thresholds, while review-budget metrics show the actual analyst workload. |
| 124 | `        "test_brier_score": round(float(brier_score_loss(test.Class, scores)), 6),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 125 | `        "test_fraud_rate": round(float(test.Class.mean()), 6),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 126 | `    }` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 127 | `    output.mkdir(parents=True, exist_ok=True)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 128 | `    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 129 | `    policies = compare_review_policies(test, scores)` | Assigns the expression compare_review_policies(test, scores) to policies; this prepares a value used by the next analysis step. |
| 130 | `    policies.to_csv(output / "review_capacity.csv", index=False)` | Exports the policies results to CSV so they can be reviewed independently of the code. |
| 131 | `    scenario = scenario_costs(` | Assigns the expression scenario_costs( to scenario; this prepares a value used by the next analysis step. |
| 132 | `        policies, int(test.Class.sum()),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 133 | `        review_cost=5, missed_fraud_cost=200, false_alarm_cost=10,` | Assigns the expression 5, missed_fraud_cost=200, false_alarm_cost=10, to review_cost; this prepares a value used by the next analysis step. |
| 134 | `    )` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 135 | `    scenario.to_csv(output / "hypothetical_cost_scenario.csv", index=False)` | Exports the scenario results to CSV so they can be reviewed independently of the code. |
| 136 | `    print(json.dumps(results, indent=2))` | Prints a check or result so I can inspect what the run produced. |
| 137 | `    print(policies.to_string(index=False))` | Prints a check or result so I can inspect what the run produced. |
| 138 | `    print("Financial cost figures use hypothetical assumptions only.")` | Prints a check or result so I can inspect what the run produced. |
| 139 | `    return results` | Returns results to the caller as the result of this helper. |
| 140 | ` ` | Blank line separating logical steps for readability. |
| 141 | ` ` | Blank line separating logical steps for readability. |
| 142 | `def main():` | Starts the main helper function; its following indented lines implement this step. |
| 143 | `    parser = argparse.ArgumentParser()` | Assigns the expression argparse.ArgumentParser() to parser; this prepares a value used by the next analysis step. |
| 144 | `    parser.add_argument("csv", type=Path, help="Original creditcard.csv from ULB / Worldline")` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 145 | `    parser.add_argument("--output", type=Path, default=Path("real_results"))` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 146 | `    args = parser.parse_args()` | Assigns the expression parser.parse_args() to args; this prepares a value used by the next analysis step. |
| 147 | `    evaluate(read_data(args.csv), args.output)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 148 | ` ` | Blank line separating logical steps for readability. |
| 149 | ` ` | Blank line separating logical steps for readability. |
| 150 | `if __name__ == "__main__":` | Checks __name__ == "__main__"; the following indented lines run only when the condition is true. |
| 151 | `    main()` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 152 | ` ` | Blank line separating logical steps for readability. |


## Interpretation

See [README](README.md) for the results, data sources, and limitations. Code execution alone does not establish generalization or business impact.
