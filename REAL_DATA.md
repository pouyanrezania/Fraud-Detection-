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

The original dataset has now been executed. See [VERIFIED_RESULTS.md](VERIFIED_RESULTS.md) for held-out results, source checks, operational comparisons and limitations. Do not confuse the earlier 2,500-row synthetic exercise with this real-data analysis.

## How I would use the findings at work

I would show the fraud operations team a table of alert volume, precision, recall, false alarms and fraud-labeled transaction amounts covered by each review budget. Then I would ask about the team's daily review capacity and actual business costs before recommending a threshold. If the alert queue is too large, the right question is not simply whether ROC-AUC improved; it is whether reviewers can investigate the cases in time.

I would also validate performance over more time periods, monitor changing fraud patterns, and test probability calibration before deployment. This public dataset spans only two days, so it cannot support claims about long-term drift or production readiness.

## Research limitations

A transaction amount flagged as fraudulent is **not the same as prevented loss**. A labeled fraud may already have been reimbursed, declined, or recovered. The anonymized features also limit interpretability. Any financial impact model would require separately documented assumptions or real internal business records.

For an additional large, industry-sourced benchmark, the IEEE-CIS / Vesta dataset contains 590,540 labeled training transactions, but access and reuse are subject to Kaggle competition rules. It is a potential second phase, not an analyzed dataset in this repository.

IEEE-CIS source: https://www.kaggle.com/competitions/ieee-fraud-detection/data


## Risk policy comparison

The script now compares three ways to choose which transactions a reviewer sees:

1. **Model score:** review the highest fraud scores first.
2. **Amount only:** review the highest-value transactions first, without a predictive model.
3. **First come:** review the earliest transactions in the test period.

All three policies use the same review budget. The comparison exports `review_capacity.csv`, including precision lift over the fraud rate in the test period. A useful model should be compared with simple operational alternatives, not just with another algorithm.

The script also exports `hypothetical_cost_scenario.csv`. Its default inputs are **5 cost units per reviewed alert, 200 cost units per missed labeled fraud, and 10 cost units per false alarm**. These numbers are deliberately hypothetical and can be changed in the Python script. They are not euros, dollars, actual chargebacks, recovered funds, or measured savings. The output is only a sensitivity exercise showing how an operational choice might change under different assumed costs.

## Validation status

GitHub Actions runs the synthetic example and unit tests, including the policy and cost arithmetic. This verifies that the code runs and the small test cases behave as expected. It **does not** validate real-world predictive performance. That requires the original ULB CSV and an executed, held-out evaluation.

Before treating this as a company-ready solution, I would also investigate duplicate or related transactions across time splits, score calibration, review delays, changes in fraud prevalence, and whether delayed labels would have been known at decision time. The published data lacks customer and merchant identifiers, so several of these checks cannot be completed with this dataset alone.

## Offline management dashboard

After running the real-data experiment, run `python risk_dashboard.py`. It creates
`real_results/risk_dashboard.html`, an offline report showing the test metrics
and fraud-review tradeoffs for all three policies. Open the HTML file in any browser.

The dashboard is generated only from measured test outputs. It cannot display
real-data results until the original dataset has been run successfully. The
illustrative cost scenario remains in its own CSV and is not presented as savings.
