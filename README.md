# Credit Card Fraud Detection | From Model Scores to Review Decisions

[My interview walkthrough](step%20by%20step.md) · [Portfolio](https://github.com/pouyanrezania)

I used 284,807 historical card transactions to test a fixed review limit.

Which payments should an analyst check first? I trained and compared fraud-ranking models, evaluated the workload at different review budgets, and checked where the results may be unreliable.

![Fraud detection dashboard comparing review capacity, recall and false alarms](real_results/review.svg)

[Dashboard file](real_results/risk_dashboard.html) · [Source data for the chart](real_results/review_capacity.csv) · [Rebuild the chart](real_results/make_preview.py)

## Results at a glance

| Held-out test measure | Result |
|---|---:|
| Transactions / labeled frauds | 56,962 / 75 |
| Selected model | Class-weighted logistic regression |
| Average precision | **0.7436** |
| ROC-AUC | **0.9820** |
| Review budget | **0.5%** of transactions |
| Transactions sent for review | **285** |
| Fraud cases in the queue | **64 of 75 (85.3% recall)** |
| Legitimate alerts | **221** |
| Precision of alerts | **22.5%** |

The numbers above come from the **real ULB/Worldline dataset**, not the separate synthetic coding exercise. They describe retrospective ranking, **not** actual fraud prevented or financial savings.

## What I learned

**Review capacity matters more than a single accuracy number.** At 0.5% review capacity, the model included 64 fraud-labeled transactions among 285 alerts. An amount-only ranking found just one fraud at the same budget; a first-come queue found none.

**Raw model scores needed calibration.** The uncalibrated model's mean score was 7.07%, while the observed fraud rate was 0.132%. Validation-only Platt scaling improved the held-out Brier score from 0.02273 to 0.000457. It did not change the number of fraud cases found in the top 0.5% queue.

**The model was less consistent across time.** In four consecutive test windows, average precision was 0.8848, 0.8028, 0.8788, and 0.3880. The final window's top-0.5% recall was 7 of 11 fraud cases (63.6%). Each window has few fraud labels, so this is a warning to investigate, not proof of drift.

**I checked failure cases and uncertainty.** The review queue missed 11 fraud-labeled transactions. A 400-resample iid bootstrap gave a 77.5%–92.9% percentile interval for recall at the 0.5% budget. This interval does not cover temporal dependence or future data shifts.

## Explore the project

| Start here | What you will find |
|---|---|
| [Risk decision memo](RISK_DECISION_MEMO.md) | Business recommendation, workload, monitoring and limitations |
| [Offline dashboard](real_results/risk_dashboard.html) | Review-capacity comparison on real held-out results |
| [Verified results](VERIFIED_RESULTS.md) | Main model metrics and baseline comparisons |
| [Model card](MODEL_CARD.md) | Intended use, data, evaluation and risks |
| [Calibration report](CALIBRATION_REPORT.md) | Why probability scores needed correction |
| [Error audit](ERROR_AUDIT.md) | Missed fraud, amount bands and bootstrap uncertainty |
| [Time stability report](TIME_STABILITY_REPORT.md) | Four consecutive test windows |
| [Deduplication sensitivity](SENSITIVITY_REPORT.md) | What changed after removing exact duplicate rows |

## Reproduce everything

Download the original [ULB / Worldline credit-card fraud CSV](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), then run in Python 3.12:

```bash
python -m pip install -r requirements.txt
python run_all.py /path/to/creditcard.csv --output analysis_output
```

The pipeline creates model comparisons, a local HTML dashboard, calibration metrics, an error audit, bootstrap intervals, time-window results, and duplicate-row sensitivity results. See [the pipeline code](run_all.py) and [real-data guide](REAL_DATA.md). The source CSV is not committed to this repository.

For validation, GitHub Actions runs unit tests, consistency checks for published results, and a full-pipeline smoke test using a **synthetic fixture**. Synthetic test outcomes are never presented as real-data model performance.

## Methods and limitations

The source has **284,807 transactions and 492 labeled frauds**, recorded over approximately two days in 2013. Transactions are sorted by `Time` and split chronologically: 60% training, 20% validation, and 20% untouched testing. Model selection uses validation average precision, not test scores. Inputs are `Time`, `Amount`, and anonymized `V1`–`V28` features.

The data is historical, has very few fraud labels, and does not contain meaningful merchant or customer identifiers. The study cannot establish real-world fraud prevention, individual-level explanations, or deployment readiness. See the [model card](MODEL_CARD.md) for the full limitations.

## Earlier learning exercise

I originally explored thresholds on **2,500 synthetic payments** before moving to the real ULB data. I kept that exercise and its outputs separate in [SYNTHETIC_DEMO.md](SYNTHETIC_DEMO.md), with the original [practice script](fraud_model.py). It is useful for learning, but its metrics should not be compared directly with the real-data results.
