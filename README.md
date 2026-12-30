# Payment Fraud Detection | Which Alerts Are Worth Reviewing?

I wanted to know what a reviewer would actually see if I changed the alert threshold. I used 2,500 synthetic payments and kept 625 for testing. Only 32 of those test payments had a fraud label.

| Cutoff | Alerts | Fraud cases found | False alarms | Missed cases |
|---|---:|---:|---:|---:|
| 0.50 | 1 | 1 | 0 | 31 |
| 0.20 | 16 | 7 | 9 | 25 |

The lower cutoff caught six more cases at the cost of nine additional false alarms. Even then I missed most of the positive cases. These are results from a practice dataset. I wouldn't use either cutoff for real payments without further testing.

## How I ran the comparison

1. In [fraud_model.py](fraud_model.py), I left the transaction ID out of the features. I used a stratified split to keep the fraud share similar in both groups.
2. I put StandardScaler and logistic regression in a pipeline. That way the scaler learned from training rows only.
3. I used predict_proba to score each payment once. Changing the cutoff changes the alerts without retraining the model.
4. I checked both thresholds with a confusion matrix. ROC-AUC was 0.7243 and average precision was 0.2519. The table above helps me understand the workload behind the scores.

![Test results at the 0.50 cutoff](confusion_matrix.png)

## Try it

Run in the repository folder with Python 3.12.

~~~bash
python3 -m pip install -r requirements.txt
python3 fraud_model.py
~~~

[Prediction rows](fraud_prediction_results.csv) use 0.50 for Predicted_Class. Compare Actual_Class with Fraud_Probability to try another cutoff. I also included [a Power BI exercise](dashboard_layout.md). To choose a cutoff for deployment, I'd use a validation set and leave a new test set untouched.
