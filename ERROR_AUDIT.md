# Fraud alert error audit and uncertainty

I evaluated the validation-calibrated logistic model on the **56,962-row chronological test split** of the public Worldline/ULB credit card dataset. At a fixed review capacity of 0.5%, the queue contains 285 transactions.

## Review outcomes

| Outcome | Count |
|---|---:|
| Labeled fraud in test period | 75 |
| Alerts reviewed | 285 |
| Fraud cases in queue | 64 |
| Legitimate transactions in queue | 221 |
| Fraud cases outside queue | 11 |
| Precision | 22.46% |
| Recall | 85.33% |

The total recorded amount of the 11 missed labeled fraud transactions is **2,367.28** in the dataset's amount units. This is not confirmed monetary loss. The total amount of fraud-labeled transactions in the review queue is **5,361.98**, which is not proven prevented loss.

## Uncertainty from 400 bootstrap resamples

The 2.5th and 97.5th percentiles of transaction-level bootstrap results are:

| Metric | Original test | Bootstrap 95% percentile interval |
|---|---:|---:|
| Recall at top 0.5% | 85.33% | 77.50%–92.86% |
| Precision at top 0.5% | 22.46% | 17.54%–28.77% |
| Average precision (calibrated scores) | 0.7636 | 0.6548–0.8519 |

Each resample draws test transactions with replacement and recalculates the top-0.5% queue. This is a **conditional, iid transaction bootstrap**; it does not account for temporal clustering, retraining uncertainty, shifts in fraud prevalence, or the model-selection process. It is not a guarantee for a new bank or future period.

## Which transaction amounts were missed?

| Amount band | Test transactions | Labeled fraud | Fraud found in queue | Fraud missed |
|---|---:|---:|---:|---:|
| 0–4.49 | 14,334 | 37 | 34 | 3 |
| 4.49–18.00 | 14,180 | 11 | 9 | 2 |
| 18.00–64.798 | 14,207 | 9 | 7 | 2 |
| 64.798–25,691.16 | 14,241 | 18 | 14 | 4 |

These are test-set amount quartiles, not customer groups. There are too few frauds to treat band-level differences as statistically robust.

## Recommendation for a review team

In this historical sample, a 0.5% review budget catches most labeled frauds while limiting the review queue. Increasing review capacity can catch additional cases, but it adds many false alarms. Before choosing an operational threshold, I would ask for review staffing, alert investigation time, customer friction, fraud confirmation delays, and actual cost data. I would also monitor calibration, alert volume and recall over future time periods.

**Important:** The model ranks transactions retrospectively. It does not prove a bank could have prevented these frauds, and the public anonymized dataset does not support explanations based on merchant, device, or customer identity.

## Reproduction

Download the original [ULB/Worldline CSV](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and run `python error_audit.py /path/to/creditcard.csv`. The script saves [error_audit.json](error_results/error_audit.json) and [amount_band_audit.csv](error_results/amount_band_audit.csv). The source CSV is intentionally excluded from the repository.
