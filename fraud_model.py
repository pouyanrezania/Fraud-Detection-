"""Compare fraud alerts at two thresholds using the synthetic sample."""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "fraud_sample.csv")
assert data.Transaction_ID.is_unique and data.Class.isin([0, 1]).all()
train, test = train_test_split(
    data, test_size=0.25, stratify=data.Class, random_state=42
)
features = [
    "Amount",
    "Hour",
    "International",
    "Online",
    "New_Device",
    "Distance_From_Home",
]

# Fit the scaler on training data only.
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(train[features], train.Class)
score = model.predict_proba(test[features])[:, 1]
print("Test rows:", len(test), "Positive labels:", test.Class.sum())
print(
    "ROC-AUC %.4f | Average precision %.4f"
    % (roc_auc_score(test.Class, score), average_precision_score(test.Class, score))
)

# A lower cutoff sends more payments for review.
for cutoff in [0.2, 0.5]:
    prediction = (score >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(test.Class, prediction).ravel()
    print(
        "Cutoff",
        cutoff,
        "alerts",
        tp + fp,
        "caught",
        tp,
        "false alarms",
        fp,
        "missed",
        fn,
    )

results = test.rename(columns={"Class": "Actual_Class"}).copy()
results["Fraud_Probability"] = score
results["Predicted_Class"] = (score >= 0.5).astype(int)
results.to_csv(
    folder / "fraud_prediction_results.csv", index=False, float_format="%.6f"
)
ConfusionMatrixDisplay.from_predictions(
    test.Class,
    results.Predicted_Class,
    display_labels=["Normal", "Fraud"],
    cmap="Blues",
    colorbar=False,
)
plt.title("Synthetic transactions | Cutoff 0.50")
plt.tight_layout()
plt.savefig(folder / "confusion_matrix.png", dpi=130)
