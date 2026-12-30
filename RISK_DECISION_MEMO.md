# Fraud risk review | Decision memo

**Project:** Worldline / ULB credit-card fraud analysis  
**Audience:** Fraud operations manager, risk analytics hiring manager  
**Status:** Historical, retrospective portfolio study — not production deployment

## Executive decision

**Recommendation for this historical test:** Use a *capacity-based review queue* as the candidate operating policy for further validation, not an automatic block/decline rule. A 0.5% review budget would send 285 of 56,962 held-out transactions to analysts. Of these, 64 were labeled fraud and 221 were legitimate. Eleven labeled frauds remained outside the queue.

This is a **candidate policy**, not an approved production threshold. An organization must first supply staffing constraints, real investigation costs, customer impact, and current out-of-time data.

## Evidence behind the recommendation

| Measure | Observed test result | Why it matters |
|---|---:|---|
| Transactions | 56,962 | Held-out chronological evaluation |
| Labeled fraud | 75 | Rare-event problem; estimates are noisy |
| Review queue at 0.5% | 285 | Defines the team's workload |
| Fraud in queue | 64 | Recall: 85.3% |
| Legitimate alerts | 221 | Precision: 22.5%; operational friction |
| Fraud outside queue | 11 | Missed risk remains |
| Average precision, original model | 0.7436 | Overall ranking quality |
| ROC-AUC, original model | 0.9820 | Broad separation, not a staffing decision |
| Brier score after validation-only calibration | 0.000457 | Improved historical probability scoring |

The amount-only baseline found 1 fraud and the first-come baseline found 0 at the same 0.5% capacity in the held-out sample. This comparison illustrates the benefit of ranking in this dataset; it does not establish causal savings.

## What can go wrong?

1. **Time instability.** Four consecutive test windows showed average precision of 0.8848, 0.8028, 0.8788, and 0.3880. The last window's top-0.5% recall was only 63.6% (7/11). This warrants investigation, not a claim that drift has been proved.
2. **Limited labels.** The test set contains only 75 labeled frauds. A 400-resample iid bootstrap gave a 77.5%–92.9% percentile interval for top-0.5% recall; it does not cover time dependence or future population shifts.
3. **Probability reliability.** Raw class-weighted model scores were too high to read as literal fraud probabilities. Platt scaling fitted on validation data improved historical Brier score, but cannot guarantee future calibration.
4. **Data quality and age.** The source contains 1,081 exact duplicate rows and covers about two days in 2013. Removing duplicates produced similar ranking results, but the two resulting test samples were not identical.
5. **Missing business context.** Anonymized PCA features prevent merchant/customer/device-level diagnosis. Transaction Amount is not confirmed financial loss.

## Proposed human-review workflow

**Before any pilot:** Confirm whether analysts can process the proposed alert volume, define a fraud-confirmation process, and record the cost of reviewing legitimate transactions.

**During a controlled shadow evaluation:** Score transactions without blocking them. Record score, timestamp, model version, queue position, reviewer outcome, and label delay. Compare the model's fixed-capacity queue with the current review policy.

**Before a decision to deploy:** Assess performance over multiple weeks/months, review calibration and false-alarm burden, test alternative capacity budgets, and get risk/compliance sign-off. Escalate potential deterioration rather than automatically retraining on delayed or incomplete labels.

## Monitoring scorecard (proposed, not measured on new data)

| Measure | Reporting cadence | Suggested response |
|---|---|---|
| Alert count and review utilization | Daily | Check workload and capacity changes |
| Confirmed fraud in reviewed queue | Weekly, after labels mature | Check precision and investigation yield |
| Missed confirmed fraud | Weekly/monthly, after labels mature | Check recall and missed exposure |
| Average precision / PR curve | Monthly, when enough labels exist | Compare with a pre-registered reference |
| Probability calibration and Brier score | Monthly, when enough labels exist | Check whether scores still reflect observed rates |
| Fraud prevalence, missing fields, feature distributions | Daily/weekly | Investigate data quality and population changes |
| Window-level performance | Monthly | Review repeated deterioration, not one small noisy window |

**Do not set numeric drift triggers from this two-day sample.** Define thresholds only after collecting a stable current baseline and agreeing on acceptable business risk.

## Interview summary

> I evaluated a credit-card fraud model on 284,807 historical transactions using chronological train, validation, and test periods. Rather than focusing only on ROC-AUC, I measured how many fraud cases analysts could find within a fixed review budget. At 0.5% capacity, 64 of 75 labeled frauds appeared in the review queue, with 221 false alarms. I also checked duplicates, calibration, uncertainty, and performance over time. The last time window was weaker, so I would validate on newer data before suggesting deployment.

## Reproducible evidence

- [Verified held-out evaluation](VERIFIED_RESULTS.md)
- [Review capacity results](real_results/review_capacity.csv)
- [Deduplication audit](SENSITIVITY_REPORT.md)
- [Calibration experiment](CALIBRATION_REPORT.md)
- [Error analysis and uncertainty](ERROR_AUDIT.md)
- [Time-window analysis](TIME_STABILITY_REPORT.md)

Source: [ULB / Worldline credit-card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
