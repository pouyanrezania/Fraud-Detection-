# Verified real-data results | ULB / Worldline credit card fraud

## What was actually run

The uploaded original `creditcard.csv` was extracted and processed locally on December 29–30, 2026. It contains 284,807 rows, 31 columns, 492 labeled frauds, and no missing values. The data was sorted by `Time` and split chronologically into 60% training, 20% validation, and 20% held-out testing.

| Split | Transactions | Labeled fraud |
|---|---:|---:|
| Train | 170,884 | 360 |
| Validation | 56,961 | 57 |
| Test | 56,962 | 75 |

The selection rule was validation average precision. Logistic regression scored **0.771877** and histogram gradient boosting **0.621833** on validation, so logistic regression was selected before test evaluation.

## Held-out test performance

| Measure | Result |
|---|---:|
| Average precision (PR-AUC summary) | **0.743626** |
| ROC-AUC | **0.982026** |
| Brier score | 0.022732 |
| Fraud prevalence | 0.1317% |

These metrics come from the held-out test split, not the earlier synthetic sample.

## What an investigations manager can do with this

| Share of test payments reviewed | Alerts | Labeled fraud found | False alarms | Fraud recall | Alert precision |
|---|---:|---:|---:|---:|---:|
| 0.1% | 57 | 51 | 6 | 68.0% | 89.5% |
| 0.5% | 285 | 64 | 221 | 85.3% | 22.5% |
| 1.0% | 570 | 65 | 505 | 86.7% | 11.4% |
| 2.0% | 1,140 | 66 | 1,074 | 88.0% | 5.8% |

At a 0.5% review budget, the model ranked **64 of 75** labeled frauds within the top **285** transactions. An amount-only policy found **1**, and a first-come policy found **0**, at the same budget in this test split. These are retrospective ranking comparisons, not proven prevented losses.

## Important caveats

- **Historical dataset:** The public ULB/Worldline data covers approximately two days in September 2013. These results do not prove performance on current transactions or at another company.
- **Anonymization:** PCA-derived features `V1`–`V28` prevent meaningful claims about merchant, location, device or customer-level causes.
- **Potential duplicate observations:** The original file contains **1,081 exact duplicate rows**. They were retained to match the source dataset and the current pipeline. A stronger follow-up must quantify how deduplication and time-adjacent related transactions affect performance. No customer identifier is provided to test customer-level leakage.
- **Cost assumptions:** The cost-scenario file uses illustrative cost units only. It does not estimate real chargebacks, reimbursement, investigation expenses or savings.
- **Model calibration:** The Brier score alone does not establish calibrated fraud probabilities. A reliability plot and calibration checks are required before using the scores as literal probabilities.
- **Selection:** Model selection used validation only. Test data was not used to choose the winning model. Repeated future experiments should avoid tuning against this held-out test split.

## Reproduction

Download the original [ULB / Worldline dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and run:

```bash
python -m pip install -r requirements.txt
python real_data_risk.py /path/to/creditcard.csv
python risk_dashboard.py
```

The measured files are [metrics.json](real_results/metrics.json) and [review_capacity.csv](real_results/review_capacity.csv). The source dataset is not committed to GitHub. The existing GitHub Actions tests use synthetic fixtures and do not rerun the large public dataset.

**Bottom line:** This is a reproducible research and risk-operations portfolio analysis. It is not a deployed fraud prevention product, and the observed retrospective results should not be presented as guaranteed business outcomes.
