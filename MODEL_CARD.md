# Model card — Credit-card fraud review prioritization

## Model purpose

This is a **portfolio research prototype** for ranking credit-card transactions for human fraud review. It is not a payment-blocking system and it is not approved for live banking decisions.

**Intended users:** fraud analysts, risk analytics teams, and technical reviewers evaluating an offline methodology.

**Intended use:** retrospective comparisons of alert-review capacity, ranking quality, calibration, error patterns, and time-window stability.

**Not intended for:** automatically declining transactions, determining customer wrongdoing, measuring actual losses prevented, assessing individual creditworthiness, or making decisions about people without human review.

## Data and labels

The [public Worldline / ULB credit-card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains **284,807 transactions** and **492 fraud labels**. The transactions were collected over roughly two days in September 2013. The dataset is highly imbalanced, historical, and anonymized.

The model uses `Time`, `Amount`, and `V1` through `V28`. The V-columns are anonymized principal-component features, not named merchant, customer, or device attributes. `Class=1` is the published fraud label. `Time` is elapsed seconds, not a real date or time-zone-aware timestamp.

The original data contains **1,081 exact duplicate rows**. A separate sensitivity analysis drops duplicates and recomputes the chronological splits. Those two test populations are therefore not identical.

## Training and evaluation

1. Stable sort by `Time`.
2. First 60%: training (**170,884 rows; 360 fraud**).
3. Next 20%: validation (**56,961 rows; 57 fraud**).
4. Final 20%: untouched test (**56,962 rows; 75 fraud**).

Class-weighted logistic regression and histogram gradient boosting are compared using **validation average precision**. Logistic regression wins on validation and is evaluated on the held-out test. Its scaling is fitted only on the training data.

A separate Platt calibration experiment fits a mapping from the selected model's validation scores to validation labels. It does not refit the base model on test labels.

## Held-out performance

| Measure | Result |
|---|---:|
| Logistic regression average precision (uncalibrated) | 0.7436 |
| ROC-AUC | 0.9820 |
| Brier score before calibration | 0.022732 |
| Brier score after validation-only calibration | 0.000457 |
| Top 0.5% review queue | 285 transactions |
| Fraud cases found in queue | 64 of 75 |
| Legitimate transactions in queue | 221 |
| Fraud cases missed by queue | 11 |
| Precision at 0.5% review capacity | 22.46% |
| Recall at 0.5% review capacity | 85.33% |

The calibrated model had an average precision of **0.7636**. The small difference from the uncalibrated value should not be interpreted as a material ranking improvement; the ranking is effectively unchanged and the top-0.5% fraud count is identical.

The mean raw score on the test data was **7.07%**, despite a **0.132%** observed fraud rate. Raw scores are not trustworthy as literal probabilities. After calibration, the mean score was **0.120%**, closer to the observed fraud rate, but future calibration is untested.

## Error analysis and uncertainty

A 400-replicate transaction-level bootstrap produced a **77.5%–92.9%** percentile interval for recall at the 0.5% review budget. This iid bootstrap does not account for time dependence, retraining, or deployment drift.

The 11 missed fraud-labeled transactions had a combined recorded Amount of **2,367.28**. This is **not confirmed loss**. Amounts in flagged transactions are **not proven savings**.

## Time-window stability

The four consecutive test windows had average precision values of **0.8848, 0.8028, 0.8788, and 0.3880**. In the final window, only **7 of 11 fraud cases** appeared in that window's top-0.5% queue. Each window has very few fraud cases, so this suggests further investigation rather than proving concept drift.

## Main risks and limitations

- **Historical data:** roughly two days of 2013 activity cannot establish performance on current banking traffic.
- **Small positive class:** the 75 fraud labels in the test split limit precision of performance estimates.
- **Unknown label process:** fraud confirmation delay and changes in labeling practices are not available.
- **Anonymization:** PCA features do not support meaningful explanations about merchants, customers, or devices.
- **Operational context absent:** review times, real investigation costs, chargebacks, false-positive customer harm, and actual loss data are missing.
- **No production security review:** no authentication, privacy assessment, monitoring infrastructure, or service-level guarantees are provided.
- **Selection and uncertainty:** bootstrap intervals are conditional on a fixed trained model; they do not incorporate model-selection or retraining variability.

## What should happen before any pilot?

Validate on a longer and more recent period; compare with the existing human-review process; measure review capacity, confirmation delays, and customer friction; define alert escalation and monitoring rules; and obtain relevant risk/compliance approvals. Start with a shadow evaluation rather than blocking transactions.

## Reproduce the analysis

```bash
python -m pip install -r requirements.txt
python run_all.py /path/to/creditcard.csv --output analysis_output
```

The command generates model metrics, capacity comparisons, a local HTML dashboard, calibration, error analysis, time-window analysis, and duplicate-row sensitivity. The raw dataset is not included in this repository.

## Supporting evidence

- [Verified baseline](VERIFIED_RESULTS.md)
- [Calibration report](CALIBRATION_REPORT.md)
- [Error audit](ERROR_AUDIT.md)
- [Time-window report](TIME_STABILITY_REPORT.md)
- [Risk decision memo](RISK_DECISION_MEMO.md)
- [Full pipeline](run_all.py)
