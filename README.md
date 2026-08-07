# Fraud Detection with Machine Learning and Power BI

## About Project

I made this project as a student project for learning fraud detection with machine learning.

My goal was to practice how machine learning can be used for finding suspicious transactions from financial data. I used Python for cleaning the data, training the model and checking the results.

At the final part, I prepared the prediction result for Power BI and made a simple dashboard idea for showing the result in easier way.

This is not a real bank fraud system. I made it only for learning and practice.

## Tools

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Power BI

## Dataset

For this project, I used a small sample dataset with transaction information.

The target column is `Class`.

- 0 means normal transaction
- 1 means fraud transaction

The sample data is created only for this student project.

## Machine Learning

I used Logistic Regression because it is a simple classification model and it was good for practicing binary classification.

First, I divided the data into training and testing parts. Then I trained the model with training data and used the test data for prediction.

I checked the model with:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

For fraud detection, I think recall is important because I do not want the model to miss too many real fraud transactions.

Also I learned that only high accuracy does not always mean the model is good, specially when fraud transactions are much less than normal transactions.

## Power BI

After I finished the Python part, I saved the prediction result in this file:

`fraud_prediction_results.csv`

I can import this file to Power BI and use it for a simple dashboard.

The dashboard can show:

- Total Transactions
- Total Fraud
- Fraud Percentage
- Average Amount
- Fraud vs Normal
- Actual vs Predicted
- Fraud by Hour
- Fraud by Amount

I also added some DAX measures inside the `dashboard` folder.

## Project Structure

```text
fraud-detection-powerbi/
│
├── data/
│   ├── fraud_sample.csv
│   └── fraud_prediction_results.csv
│
├── notebooks/
│   └── fraud_detection.ipynb
│
├── src/
│   └── fraud_model.py
│
├── dashboard/
│   ├── powerbi_measures.txt
│   ├── dashboard_layout.md
│   └── confusion_matrix.png
│
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run

First I install the packages:

```bash
pip install -r requirements.txt
```

Then I run the Python file:

```bash
python src/fraud_model.py
```

After running the code, the file `fraud_prediction_results.csv` is created inside the data folder.

## What I Learned

In this project, I practiced how to work with transaction data and train a classification model.

I learned how to split data into training and testing data and how to check the model with different evaluation metrics.

I also practiced how to save machine learning results and prepare them for Power BI.

One important thing I learned was that high accuracy is not always enough. In fraud detection, I also need to check recall, precision and F1 score.

I also learned how Python and Power BI can work together. I can use Python for analysis and prediction, and Power BI for showing the result in a more simple and visual way.

## Future Work

In the future, I want to improve this project and try more models like:

- Random Forest
- XGBoost
- Decision Tree

I also want to try:

- SMOTE
- Hyperparameter tuning
- ROC-AUC
- Feature importance
- More Power BI visuals

This project is mainly one of my projects for practicing machine learning, fraud detection and data visualization.

## Author

Pouyan Rezania  
AI Graduate Student  
Atlanta, Georgia
