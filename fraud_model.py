from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

project_dir = Path(__file__).resolve().parents[1]
data_path = project_dir / "data" / "fraud_sample.csv"

df = pd.read_csv(data_path)

print(df.head())
print(df.shape)
print(df["Class"].value_counts())

X = df.drop(["Transaction_ID", "Class"], axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_scaled, y_train)

prediction = model.predict(X_test_scaled)
probability = model.predict_proba(X_test_scaled)[:, 1]

print("Accuracy:", round(accuracy_score(y_test, prediction), 4))
print()
print(classification_report(y_test, prediction))
print(confusion_matrix(y_test, prediction))

result = X_test.copy()
result["Actual_Class"] = y_test.values
result["Predicted_Class"] = prediction
result["Fraud_Probability"] = probability

result.to_csv(
    project_dir / "data" / "fraud_prediction_results.csv",
    index=False
)

ConfusionMatrixDisplay.from_predictions(y_test, prediction)
plt.title("Fraud Detection Confusion Matrix")
plt.tight_layout()
plt.savefig(project_dir / "dashboard" / "confusion_matrix.png", dpi=150)
plt.close()

print("Power BI file saved: data/fraud_prediction_results.csv")
