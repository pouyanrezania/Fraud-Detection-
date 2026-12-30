# Time-window stability: held-out ULB transactions

I trained the class-weighted logistic regression on the earliest 60% of the data and fitted the Platt calibration mapping on the next 20%. I then evaluated the fixed model on four consecutive equal-sized windows of the newest 20%. No window was used for training, calibration or model selection.

| Test window | Transactions | Fraud labels | Fraud found in top 0.5% | Recall | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 14,241 | 23 | 22 | 95.65% | 0.8848 | 0.9995 |
| 2 | 14,241 | 30 | 25 | 83.33% | 0.8028 | 0.9754 |
| 3 | 14,240 | 11 | 10 | 90.91% | 0.8788 | 0.9983 |
| 4 | 14,240 | 11 | 7 | 63.64% | 0.3880 | 0.9485 |

The final window performs materially worse on both average precision and recall at a fixed review budget. This is a **warning sign**, not proof of drift. The dataset spans only around two days, each window has just 11–30 fraud labels, and the fraud rate differs across windows. Small changes in which fraud cases appear can move these metrics substantially.

The windows each have a separate 0.5% review queue (72 alerts), so the sum of window-level catches need not equal a single global top-0.5% queue across the entire test set.

## Practical response

I would monitor precision, recall, alert volume and calibration by time window. If deterioration persists in a larger contemporary sample, investigate data quality, delayed fraud labels, changing fraud patterns and whether a refreshed model is needed. Retraining should be validated out of time before any deployment.

## Reproduction

Download the original [Worldline/ULB dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and run:

```bash
python -m pip install -r requirements.txt
python time_stability.py /path/to/creditcard.csv
```

Results: [time_windows.csv](time_results/time_windows.csv) and [summary.json](time_results/summary.json).
