# Fraud Detection and Financial Risk Analysis

I am expanding this project from a small synthetic fraud-alert exercise into a reproducible study using anonymized transactions collected by Worldline and ULB. My goal is to connect fraud predictions to the practical decisions made by a financial risk team: how many transactions to review, how many frauds may be found, and how many legitimate customers may be flagged.

## Reproduce the full analysis with one command

Download the original [ULB / Worldline CSV](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), install dependencies, and run:

```bash
python -m pip install -r requirements.txt
python run_all.py /path/to/creditcard.csv --output analysis_output
```

This generates the model comparison, review-budget table, offline HTML dashboard, calibration audit, error analysis with bootstrap intervals, time-window stability, and duplicate-row sensitivity results. The `run_manifest.json` file lists the generated outputs and the program checks key counts for consistency. The original CSV is **not committed** to GitHub.

The automated GitHub Actions smoke test uses a **synthetic fixture** to verify that the scripts work together. The published measured results in this repository come from the separately executed historical public dataset, not the fixture.

## Model transparency and safe use

The [model card](MODEL_CARD.md) explains the dataset, features, chronological splits, performance, uncertainty, limitations, and why this model must **not** be used to automatically decline payments. The [risk decision memo](RISK_DECISION_MEMO.md) translates the evidence into a human-review proposal.

## For hiring managers and risk teams

**[Read the one-page risk decision memo](RISK_DECISION_MEMO.md)** for the business question, measured review workload, failure modes, and proposed monitoring plan. This project evaluates **human review prioritization**, not automated transaction blocking or claimed financial savings.

## Real transaction analysis

**Source:** [Worldline / ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). The published dataset has 284,807 transactions, including 492 labeled frauds. These are source statistics, not results from my model.

I added a separate [real-data experiment and reproducibility guide](REAL_DATA.md), [Python evaluation code](real_data_risk.py), and [small unit tests](tests/test_risk.py). The new experiment uses chronological train, validation and test periods, compares a baseline with gradient boosting, and reports precision and recall at different review capacities.

**Real-data results are now available.** I ran the original 284,807-row CSV with a chronological train/validation/test split. The held-out test contained 56,962 transactions and 75 fraud labels. The selected logistic regression achieved **0.7436 average precision** and **0.9820 ROC-AUC**. Reviewing the highest-risk 0.5% (285 alerts) included **64 of 75 labeled frauds** and **221 false alarms**. These are retrospective findings, not proven financial savings.

See [verified results, baselines and limitations](VERIFIED_RESULTS.md), [measured metrics](real_results/metrics.json) and [review-capacity results](real_results/review_capacity.csv).


## Robustness and calibration audit

I reran the original ULB data after removing **1,081 exact duplicate rows**. Held-out average precision changed from **0.7436 to 0.7475**, while recall in the top 0.5% review queue stayed near **85%**. This suggests the ranking result is not driven solely by exact duplicate rows, although the two test sets are not identical.

The calibration audit also exposed a serious limitation: the original model's mean test score was **7.07%** against a measured fraud rate of **0.132%**. Its scores should **not** be interpreted as reliable fraud probabilities. See the [measured sensitivity and calibration report](SENSITIVITY_REPORT.md), [results JSON](sensitivity_metrics.json), and [calibration bins](calibration_deciles.csv).

## Calibrating risk probabilities

I tested validation-only Platt calibration on the original real dataset. The held-out Brier score improved from **0.02273** to **0.000457**, while the model still placed **64 of 75 fraud cases** in the top 0.5% review queue. This is evidence of better historical probability estimates, not proof of deployment readiness. The small number of fraud cases and possible changes in fraud prevalence remain important limits. See [calibration experiment and caveats](CALIBRATION_REPORT.md), [reproducible code](calibration.py), and [measured metrics](calibration_comparison.json).

## Error analysis and uncertainty

At a 0.5% review budget on the real held-out data, the calibrated model ranked **64 of 75 fraud cases** in **285 alerts**, leaving **11 missed frauds** and **221 false alarms**. A 400-resample bootstrap gave a **77.5%–92.9%** percentile interval for recall, subject to iid-resampling limitations. I also audited missed frauds by transaction-amount band. See [error analysis and operational interpretation](ERROR_AUDIT.md), [reproducible script](error_audit.py), and [measured outputs](error_results/error_audit.json).

## Stability over time

I evaluated the same calibrated model in four sequential held-out windows. **Average precision fell from 0.8848 in the first window to 0.3880 in the fourth**, and top-0.5%-queue recall fell from **95.7% to 63.6%**. These results are a reason to investigate monitoring and drift, not proof of drift: the public dataset covers roughly two days and the windows contain few frauds. See [the time-window audit](TIME_STABILITY_REPORT.md), [reproducible code](time_stability.py), and [measured window metrics](time_results/time_windows.csv).

## Earlier synthetic proof of concept

# Payment Fraud Detection | Which Alerts Are Worth Reviewing?

I wanted to know what a reviewer would actually see if I changed the alert threshold. I used 2,500 synthetic payments and kept 625 for testing. Only 32 of those test payments had a fraud label.

| Cutoff | Alerts | Fraud cases found | False alarms | Missed cases |
|---|---:|---:|---:|---:|
| 0.50 | 1 | 1 | 0 | 31 |
| 0.20 | 16 | 7 | 9 | 25 |

The lower cutoff caught six more cases at the cost of nine additional false alarms. Even then I missed most of the positive cases. These are results from a practice dataset. I wouldn't use either cutoff for real payments without further testing.

## How I ran the comparison

1. In [fraud_model.py](fraud_model.py), I left the transaction ID out of the features. I used a stratified split to keep the fraud share similar in both groups.
2. I put StandardScaler and logistic regression in a pipeline. That way the scaler learned from training rows only.
3. I used predict_proba to score each payment once. Changing the cutoff changes the alerts without retraining the model.
4. I checked both thresholds with a confusion matrix. ROC-AUC was 0.7243 and average precision was 0.2519. The table above helps me understand the workload behind the scores.

![Test results at the 0.50 cutoff](confusion_matrix.png)

## Try it

Run in the repository folder with Python 3.12.

~~~bash
python3 -m pip install -r requirements.txt
python3 fraud_model.py
~~~

[Prediction rows](fraud_prediction_results.csv) use 0.50 for Predicted_Class. Compare Actual_Class with Fraud_Probability to try another cutoff. I also included [a Power BI exercise](dashboard_layout.md). To choose a cutoff for deployment, I'd use a validation set and leave a new test set untouched.

## What this means for a payment review team

If I were presenting these results to a payment operations manager, I would start with the alerts rather than the model score. At the 0.50 cutoff, the model sent only one payment for review, but missed 31 fraud-labeled payments. Lowering the cutoff to 0.20 found seven of the 32 cases, while sending 16 payments to reviewers. Nine of those alerts were false alarms.

I would not describe the lower cutoff as automatically better. A review team needs to consider how many alerts it can handle, the cost of a missed fraud case, and the effect of investigating legitimate payments. Those costs are not included in this dataset, so I cannot calculate a reliable business savings figure.

My next step would be to compare thresholds on a separate validation set, estimate review capacity, and then test the chosen rule on untouched data. I would also check whether the results stay similar across different payment groups before recommending any real-world use.

## How I would explain my work in an interview

I built a baseline fraud classifier and focused on the decision that comes after prediction: which payments should be flagged. I kept the test set separate, scaled features inside a training pipeline, and compared two probability thresholds. The main lesson was that a model metric alone does not show the workload created by fraud alerts. I used the confusion matrix to make that tradeoff visible. This is an educational experiment with synthetic data, not a production fraud detection system.
