# Probability calibration: measured experiment

I tested whether the original fraud scores could be interpreted as probabilities. They could not: the mean raw score was 7.07% although the held-out fraud rate was 0.132%.

I fitted a **Platt calibration mapping** (logistic regression on clipped score logits) using the chronological validation period only. The original fraud model was trained on the earlier training period. The newest 20% of transactions was untouched until final evaluation.

| Held-out metric | Raw | Validation-calibrated |
|---|---:|---:|
| Test transactions | 56,962 | 56,962 |
| Fraud labels | 75 | 75 |
| ROC-AUC | 0.982026 | 0.982028 |
| Average precision | 0.743626 | 0.763605 |
| Brier score (lower is better) | 0.022732 | 0.000457 |
| Log loss (lower is better) | 0.098093 | 0.002791 |
| Mean predicted score | 7.0717% | 0.1195% |
| Actual fraud rate | 0.1317% | 0.1317% |
| Frauds in top 0.5% review queue | 64 | 64 |

## Interpretation and limitations

The much lower Brier score and log loss suggest better probability estimates **on this historical test period**. The top-0.5% review queue still contains 64 of 75 labeled frauds. ROC-AUC is effectively unchanged.

Average precision differs slightly after monotonic calibration because extreme floating-point probabilities can tie or saturate; this should **not** be presented as evidence of a meaningful ranking improvement.

Calibration on a small validation period with only 57 fraud cases may not generalize to another time period, population or bank. Calibration quality should also be checked in risk bands with enough observations and under changing fraud prevalence. This experiment is not production certification.

## Reproduce

Download the original [ULB / Worldline dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and run:

```bash
python -m pip install -r requirements.txt
python calibration.py /path/to/creditcard.csv
```

Measured results: [calibration_comparison.json](calibration_comparison.json).
