# Credit Card Fraud Detection | From Model Scores to Review Decisions

## How I would explain it in an interview

I started with the size of the review team. If I could send an analyst only one transaction out of every 200, which ones would I choose?

I sorted 284,807 transactions by time. The first 60% went into training. I used the next 20% to compare two models and saved the last 20% for one final check. I chose weighted logistic regression because its validation average precision was 0.772, ahead of gradient boosting at 0.622.

I then ranked the 56,962 test payments. I looked at the first 285 and counted the labels. I found 64 of the 75 fraud cases. That left 221 legitimate payments in the queue and 11 fraud cases outside it. Sorting by amount alone found one fraud case at the same capacity.

What if I doubled the review team’s capacity? Moving from 285 to 570 reviews added one labeled fraud and 284 legitimate transactions. The first 57 reviews had already picked up 51 fraud cases. I'd measure the time spent on the additional alerts before asking for a bigger queue.

Would I use the score as a probability? I checked that too. The raw scores ran high. Calibration improved the probability estimates but left the same number of fraud cases in the queue.

The last time window worried me most. The queue included only seven of eleven fraud cases there. I'd monitor that number over more days before recommending a rollout. The original data covers about two days, so this is a historical test.

[Check my numbers](VERIFIED_RESULTS.md) · [Inspect the missed cases](ERROR_AUDIT.md) · [Run the analysis](run_all.py)

## A closer look at the code

- `sort_values("Time"`: Sorting by elapsed time gives an ordered evaluation rather than randomly mixing earlier and later transactions.
- `average_precision_score`: Average precision focuses on ranking rare fraud labels, which is more informative here than overall accuracy.
- `class_weight="balanced"`: Adjusts the logistic model's training loss for the severe imbalance between fraud and nonfraud labels.
- `HistGradientBoostingClassifier`: Provides a nonlinear alternative to compare with the simpler linear model.
- `np.ceil(`: Rounds review capacity up to a whole number of transactions, because a partial alert cannot be reviewed.
- `roc_auc_score`: Measures ranking across thresholds, while review-budget metrics show the actual analyst workload.
- `Brier`: A probability error metric. Raw ranking scores should not automatically be treated as calibrated risk.

[Full line-by-line reference for the earlier version](https://github.com/pouyanrezania/Fraud-Detection-/blob/9e7416b2ddcf6efdc3a503a7b16a676244a7b043/step%20by%20step.md) · [Back to the project](README.md)
