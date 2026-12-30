# Real transaction data and financial risk analysis

## Dataset and provenance

This extension uses the public **Credit Card Fraud Detection** dataset collected through a collaboration between Worldline and the Machine Learning Group of Université Libre de Bruxelles (ULB).

Original dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The published dataset contains **284,807 anonymized European card transactions from two days in September 2013**, including **492 labeled frauds** (about **0.172%**). These are dataset facts reported by the publisher, **not model performance results**.

The original transaction fields are largely hidden by PCA anonymization. That means this project cannot responsibly claim to explain which merchant, device, location, or customer behavior caused a particular fraud. It also cannot prove performance on modern transactions or another institution.

## Business question

A fraud team has limited time to review alerts. If it can investigate only 0.1%, 0.5%, 1%, or 2% of transactions, how many confirmed frauds would the model put into that queue? How many legitimate payments would reviewers also have to inspect?

This is a **ranking and review-capacity** exercise. It does not estimate actual savings because the dataset does not provide investigation costs, recovery rates, chargeback outcomes, or the loss from blocking legitimate customers.

## Reproduce the analysis

1. Download the original `creditcard.csv` from the dataset publisher.
2. Run `python -m pip install -r requirements.txt`.
3. Run `python real_data_risk.py /path/to/creditcard.csv`.
4. Read `real_results/metrics.json` and `real_results/review_capacity.csv`.

The original CSV is intentionally not committed to GitHub. The script validates required fields and uses chronological 60% training, 20% validation, and 20% testing. It compares a logistic regression baseline with a histogram gradient boosting model, chooses by validation average precision, and evaluates the selected model once on the held-out test period.

The test results are **not published yet**. They must be produced by running the original dataset through the script. Do not confuse the earlier 2,500-row synthetic exercise with this real-data analysis.

## How I would use the findings at work

I would show the fraud operations team a table of alert volume, precision, recall, false alarms and fraud-labeled transaction amounts covered by each review budget. Then I would ask about the team's daily review capacity and actual business costs before recommending a threshold. If the alert queue is too large, the right question is not simply whether ROC-AUC improved; it is whether reviewers can investigate the cases in time.

I would also validate performance over more time periods, monitor changing fraud patterns, and test probability calibration before deployment. This public dataset spans only two days, so it cannot support claims about long-term drift or production readiness.

## Research limitations

A transaction amount flagged as fraudulent is **not the same as prevented loss**. A labeled fraud may already have been reimbursed, declined, or recovered. The anonymized features also limit interpretability. Any financial impact model would require separately documented assumptions or real internal business records.

For an additional large, industry-sourced benchmark, the IEEE-CIS / Vesta dataset contains 590,540 labeled training transactions, but access and reuse are subject to Kaggle competition rules. It is a potential second phase, not an analyzed dataset in this repository.

IEEE-CIS source: https://www.kaggle.com/competitions/ieee-fraud-detection/data
