# Simple Power BI Dashboard Layout

Pouyan can import `data/fraud_prediction_results.csv` to Power BI.

## Top Cards

- Total Transactions
- Total Fraud
- Fraud Percentage
- Average Amount

## Main Charts

1. Clustered column chart
   - Axis: Actual_Class
   - Values: Count of Actual_Class

2. Line chart
   - Axis: Hour
   - Values: Count of Actual_Class
   - Filter: Actual_Class = 1

3. Column chart
   - Axis: Predicted_Class
   - Values: Count of Predicted_Class

4. Scatter chart
   - X axis: Amount
   - Y axis: Fraud_Probability
   - Legend: Actual_Class

5. Table
   - Amount
   - Hour
   - International
   - Online
   - New_Device
   - Actual_Class
   - Predicted_Class
   - Fraud_Probability

