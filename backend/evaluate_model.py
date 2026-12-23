
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.dummy import DummyClassifier


# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "saved",
    "final_best_model.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "features.csv"
)


# ==========================================
# 2. LOAD MODEL AND DATA
# ==========================================

print("\nLoading model and dataset...")

artifact = joblib.load(MODEL_PATH)

if isinstance(artifact, dict):
    original_model = artifact["model"]
else:
    original_model = artifact

df = pd.read_csv(DATA_PATH)

if "Target" not in df.columns:
    raise ValueError("Target column not found.")

# Sort chronologically
if "Date" in df.columns:
    df["_DateSort"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce"
    )

    if "Time" in df.columns:
        df["_DateSort"] += pd.to_timedelta(
            df["Time"].fillna("00:00:00").astype(str),
            errors="coerce"
        )

    df = df.sort_values(
        "_DateSort",
        kind="stable"
    ).reset_index(drop=True)

df = df.dropna(subset=["Target"]).reset_index(drop=True)

feature_columns = list(
    original_model.named_steps[
        "preprocessor"
    ].feature_names_in_
)

X = df.reindex(columns=feature_columns)

y = df["Target"].astype(str)

# ==========================================
# 3. CHRONOLOGICAL TRAIN/TEST SPLIT
# ==========================================

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nDATASET INFORMATION")
print("----------------------------")

print("Total matches:", len(df))
print("Training matches:", len(X_train))
print("Testing matches:", len(X_test))

print("\nTraining distribution:")
print(y_train.value_counts(normalize=True).mul(100).round(2))

print("\nTesting distribution:")
print(y_test.value_counts(normalize=True).mul(100).round(2))


# ==========================================
# 4. TRAIN A FRESH MODEL
# ==========================================

print("\nTraining fresh Random Forest pipeline...")

model = clone(original_model)

model.fit(X_train, y_train)

predictions = model.predict(X_test)


# ==========================================
# 5. EVALUATION METRICS
# ==========================================

accuracy = accuracy_score(
    y_test,
    predictions
)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    predictions
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

print("\nMODEL PERFORMANCE")
print("============================")

print(f"Accuracy: {accuracy * 100:.2f}%")

print(
    f"Balanced Accuracy: "
    f"{balanced_accuracy * 100:.2f}%"
)

print(f"Macro F1: {macro_f1 * 100:.2f}%")


# ==========================================
# 6. CLASSIFICATION REPORT
# ==========================================

print("\nCLASSIFICATION REPORT")
print("============================")

print(
    classification_report(
        y_test,
        predictions,
        labels=["H", "D", "A"],
        target_names=[
            "Home Win",
            "Draw",
            "Away Win"
        ],
        zero_division=0
    )
)


# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    predictions,
    labels=["H", "D", "A"]
)

cm_df = pd.DataFrame(
    cm,
    index=["Actual H", "Actual D", "Actual A"],
    columns=["Predicted H", "Predicted D", "Predicted A"]
)

print("\nCONFUSION MATRIX")
print("============================")

print(cm_df)


# ==========================================
# 8. PREDICTION DISTRIBUTION
# ==========================================

print("\nPREDICTION DISTRIBUTION")
print("============================")

print(
    pd.Series(predictions)
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ==========================================
# 9. BASELINE COMPARISON
# ==========================================

baseline = DummyClassifier(
    strategy="most_frequent"
)

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions
)

baseline_macro_f1 = f1_score(
    y_test,
    baseline_predictions,
    average="macro",
    zero_division=0
)

print("\nMAJORITY CLASS BASELINE")
print("============================")

print(
    f"Accuracy: {baseline_accuracy * 100:.2f}%"
)

print(
    f"Macro F1: {baseline_macro_f1 * 100:.2f}%"
)


# ==========================================
# 10. PROBABILITY DISTRIBUTION
# ==========================================

probabilities = model.predict_proba(X_test)

classes = model.classes_

probability_df = pd.DataFrame(
    probabilities,
    columns=classes
)

print("\nAVERAGE PREDICTED PROBABILITIES")
print("============================")

print(
    (probability_df.mean() * 100).round(2)
)

print("\nCHRONOLOGICAL EVALUATION COMPLETED!")
