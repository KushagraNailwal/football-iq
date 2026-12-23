
import pandas as pd
import numpy as np
import os
import joblib

import matplotlib.pyplot as plt

from sklearn.model_selection import TimeSeriesSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    log_loss,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =====================================
# 1. PATH CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "features.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models", "saved")
os.makedirs(MODEL_DIR, exist_ok=True)

# =====================================
# 2. LOAD DATASET
# =====================================

df = pd.read_csv(DATA_PATH)

df["_Date"] = pd.to_datetime(df["Date"], errors="coerce")

df = df.dropna(subset=["_Date", "Target"])

df = df[df["Target"].isin(["H", "D", "A"])]

df = df.sort_values("_Date").reset_index(drop=True)

print("Dataset loaded:", df.shape)

# =====================================
# 3. FEATURE SELECTION
# =====================================

X = df.drop(
    columns=["Target", "Date", "_Date"],
    errors="ignore"
)

y = df["Target"]

categorical_cols = [
    col for col in ["HomeTeam", "AwayTeam", "Season"]
    if col in X.columns
]

numeric_cols = [
    col for col in X.columns
    if col not in categorical_cols
]

for col in numeric_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")

# =====================================
# 4. CHRONOLOGICAL SPLIT
# =====================================

unique_dates = np.sort(df["_Date"].unique())

if len(unique_dates) < 10:
    raise ValueError("Insufficient unique dates.")

cutoff = unique_dates[int(len(unique_dates) * 0.8)]

train_mask = df["_Date"] < cutoff
test_mask = df["_Date"] >= cutoff

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# =====================================
# 5. PREPROCESSING
# =====================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )),
    ("scaler", StandardScaler(with_mean=False))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])

# =====================================
# 6. RANDOM FOREST
# =====================================

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),

    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    ))
])

# =====================================
# 7. TRAIN DEFAULT MODEL
# =====================================

print("\nTraining Default Random Forest...")

rf_pipeline.fit(X_train, y_train)

default_predictions = rf_pipeline.predict(X_test)

default_probabilities = rf_pipeline.predict_proba(X_test)

# =====================================
# 8. CALIBRATE RANDOM FOREST
# =====================================

print("\nCalibrating Random Forest...")

calibrated_model = CalibratedClassifierCV(
    estimator=rf_pipeline,
    method="sigmoid",
    cv=TimeSeriesSplit(n_splits=5),
    ensemble=True,
    n_jobs=-1
)

calibrated_model.fit(X_train, y_train)

calibrated_predictions = calibrated_model.predict(X_test)

calibrated_probabilities = calibrated_model.predict_proba(X_test)

# =====================================
# 9. EVALUATION FUNCTION
# =====================================

def evaluate_model(name, y_true, predictions, probabilities):

    accuracy = accuracy_score(y_true, predictions)

    macro_precision = precision_score(
        y_true, predictions,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true, predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true, predictions,
        average="macro",
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_true, predictions
    )

    loss = log_loss(
        y_true,
        probabilities,
        labels=["H", "D", "A"]
    )

    draw_recall = recall_score(
        y_true,
        predictions,
        labels=["D"],
        average="macro",
        zero_division=0
    )

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print("Accuracy:", round(accuracy, 4))
    print("Macro Precision:", round(macro_precision, 4))
    print("Macro Recall:", round(macro_recall, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Balanced Accuracy:", round(balanced_acc, 4))
    print("Log Loss:", round(loss, 4))
    print("Draw Recall:", round(draw_recall, 4))

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        predictions,
        labels=["H", "D", "A"],
        target_names=["Home Win", "Draw", "Away Win"],
        zero_division=0
    ))

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Macro Precision": macro_precision,
        "Macro Recall": macro_recall,
        "Macro F1": macro_f1,
        "Balanced Accuracy": balanced_acc,
        "Log Loss": loss,
        "Draw Recall": draw_recall
    }

# =====================================
# 10. COMPARE MODELS
# =====================================

default_results = evaluate_model(
    "Default Random Forest",
    y_test,
    default_predictions,
    default_probabilities
)

calibrated_results = evaluate_model(
    "Calibrated Random Forest",
    y_test,
    calibrated_predictions,
    calibrated_probabilities
)

results_df = pd.DataFrame([
    default_results,
    calibrated_results
])

results_df.to_csv(
    os.path.join(MODEL_DIR, "calibration_comparison.csv"),
    index=False
)

print("\n========== CALIBRATION COMPARISON ==========")

print(results_df.to_string(index=False))

# =====================================
# 11. SAVE CALIBRATED MODEL
# =====================================

joblib.dump(
    calibrated_model,
    os.path.join(MODEL_DIR, "calibrated_model.pkl")
)

print("\nCalibrated model saved successfully!")

# =====================================
# 12. CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_test,
    calibrated_predictions,
    labels=["H", "D", "A"]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Home Win", "Draw", "Away Win"]
)

fig, ax = plt.subplots(figsize=(8, 6))

disp.plot(
    cmap="Blues",
    ax=ax,
    colorbar=False
)

plt.title("Calibrated Random Forest - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(MODEL_DIR, "calibrated_confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =====================================
# 13. FINAL SUMMARY
# =====================================

print("\n===================================")
print("PROBABILITY CALIBRATION COMPLETED!")
print("===================================")

print("\nSaved Files:")
print("- calibrated_model.pkl")
print("- calibration_comparison.csv")
print("- calibrated_confusion_matrix.png")

print("\nOutput Directory:", MODEL_DIR)
