# Payment review in Power BI

I used the 0.50 cutoff in the exported CSV. Here's how to explore it in Power BI Desktop.

1. Import fraud_prediction_results.csv as fraud_prediction_results. Use whole numbers for both class columns.
2. Add each formula in powerbi_measures.txt separately. Fraud Percentage already multiplies by 100.
3. Place Actual_Class on rows and Predicted_Class on columns. Count Transaction_ID in Values. Compare all four cells with confusion_matrix.png.
4. Add Hour as a slicer. Check how the number of missed cases changes alongside the total number of transactions.

This is a report plan. The repository includes the data and DAX, but no PBIX.
