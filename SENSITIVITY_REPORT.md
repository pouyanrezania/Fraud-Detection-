# Deduplication sensitivity and calibration audit

The original ULB/Worldline dataset was evaluated with a chronological 60/20/20 split. The same class-weighted logistic regression settings were refitted on each dataset.

| Metric | Original | Exact duplicates removed |
|---|---:|---:|
| Transactions | 284,807 | 283,726 |
| Test rows | 56,962 | 56,746 |
| Test fraud labels | 75 | 74 |
| Test average precision | 0.743626 | 0.747459 |
| Test ROC-AUC | 0.982026 | 0.981814 |
| Test Brier score | 0.022732 | 0.023840 |
| Fraud found in top 0.5% | 64 / 75 | 63 / 74 |
| Recall at top 0.5% | 85.33% | 85.14% |

Removing 1,081 exact duplicates changed the test set because each dataset was split again. This is a sensitivity comparison, not a paired evaluation.

## Calibration warning

The original model's mean test score was 0.070717 while the observed fraud rate was 0.001317. The deduplicated model's mean score was 0.073009 against an observed rate of 0.001304. In the highest-score decile of the original test set, the average score was 0.4119 but the actual fraud rate was 0.0123.

**These raw scores are not reliable literal probabilities of fraud.** They are useful for ranking transactions, but calibrated probabilities and a contemporary out-of-time validation are needed before operational use.

## Reproduce

Run `python sensitivity.py path/to/creditcard.csv` after installing requirements. The script exports the measured sensitivity metrics and ten score-decile summaries for each experiment. See [sensitivity_metrics.json](sensitivity_metrics.json) and [calibration_deciles.csv](calibration_deciles.csv).

Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud. These results are historical retrospective experiments, not proven prevention or financial savings.
