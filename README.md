# Fraud Detection with Machine Learning and Power BI

## About Project

This project demonstrates a fraud detection workflow using machine learning and Power BI.

The project use Python for cleaning data, training a model and checking the result. In the final part, the prediction results can be used in Power BI to build an analytical dashboard.

The dataset used in this project is synthetic and intended for demonstration and portfolio purposes.

## Tools

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Power BI

## Dataset

The project has a small sample dataset with transaction information.

The target column is `Class`.

- 0 means normal transaction
- 1 means fraud transaction

The sample data is synthetic and created specifically for this project.

## Machine Learning

I used Logistic Regression as a baseline classification model for this project.

The data is divided to training and testing parts. The model is trained with training data and then it predict the test data.

The project checks:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

For fraud detection, recall is important because the model should not miss too many fraud transaction.

## Power BI

After model prediction, the Python code save a file called:

`fraud_prediction_results.csv`

This file can be imported to Power BI.

The dashboard can show:

- Total Transactions
- Total Fraud
- Fraud Percentage
- Average Amount
- Fraud vs Normal
- Actual vs Predicted
- Fraud by Hour
- Fraud by Amount

The DAX measures are inside the `dashboard` folder.

## Project Structure

```text
fraud-detection-powerbi/
│
├── data/
│ └── fraud_sample.csv
│
├── notebooks/
│ └── fraud_detection.ipynb
│
├── src/
│ └── fraud_model.py
│
├── dashboard/
│ ├── powerbi_measures.txt
│ └── dashboard_layout.md
│
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run

Install the packages:

```bash
pip install -r requirements.txt
```

Run the Python file:

```bash
python src/fraud_model.py
```

After running the code, `fraud_prediction_results.csv` will be created inside the data folder.

## What I Learned

I practiced how to clean transaction data and train a classification model.

I also practiced how to evaluate model results with different metrics and prepare Python outputs for Power BI.

This project reinforced that high accuracy alone is not enough, especially when fraudulent transactions are much less common than legitimate ones.

## Future Work

I can improve this project later by using:

- Random Forest
- XGBoost
- SMOTE
- Hyperparameter tuning
- ROC-AUC
- More Power BI visuals
