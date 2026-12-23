
import pandas as pd
import numpy as np
import os
import json
import joblib

from scipy.stats import randint

from sklearn.model_selection import (
    RandomizedSearchCV,
    TimeSeriesSplit
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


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

print("Dataset loaded successfully!")
print("Original Shape:", df.shape)

df["_Date"] = pd.to_datetime(df["Date"], errors="coerce")

df = df.dropna(subset=["_Date", "Target"])

df = df[df["Target"].isin(["H", "D", "A"])]

df = df.sort_values("_Date").reset_index(drop=True)


# =====================================
# 3. REMOVE DATA LEAKAGE
# =====================================

leakage_columns = [
    "FTR", "FTHG", "FTAG",
    "HTR", "HTHG", "HTAG",
    "HS", "AS", "HST", "AST",
    "HF", "AF", "HC", "AC",
    "HY", "AY", "HR", "AR",
    "TotalGoals", "GoalDifference",
    "TotalShots", "TotalShotsOnTarget",
    "TotalCorners", "TotalFouls",
    "TotalYellowCards", "TotalRedCards"
]

df = df.drop(
    columns=leakage_columns,
    errors="ignore"
)

# Select features and target

X = df.drop(
    columns=["Target", "Date", "_Date"],
    errors="ignore"
)

y = df["Target"]


# =====================================
# 4. FEATURE IDENTIFICATION
# =====================================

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

print("\nTotal Features:", X.shape[1])
print("Categorical Features:", categorical_cols)
print("Numeric Features:", len(numeric_cols))


# =====================================
# 5. CHRONOLOGICAL TRAIN-TEST SPLIT
# =====================================

unique_dates = np.sort(df["_Date"].unique())

if len(unique_dates) < 10:
    raise ValueError("Not enough unique dates for time-series validation.")

cutoff_index = int(len(unique_dates) * 0.8)

cutoff = unique_dates[cutoff_index]

train_mask = df["_Date"] < cutoff
test_mask = df["_Date"] >= cutoff

X_train = X.loc[train_mask].reset_index(drop=True)
X_test = X.loc[test_mask].reset_index(drop=True)

y_train = y.loc[train_mask].reset_index(drop=True)
y_test = y.loc[test_mask].reset_index(drop=True)

train_dates = df.loc[train_mask, "_Date"].reset_index(drop=True)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("Test Period Starts:", cutoff)


# =====================================
# 6. CREATE DATE-BASED TIME SERIES CV
# =====================================

train_unique_dates = np.sort(train_dates.unique())

tscv = TimeSeriesSplit(n_splits=4)

cv_splits = []

for fold_train_idx, fold_val_idx in tscv.split(train_unique_dates):

    fold_train_dates = train_unique_dates[fold_train_idx]
    fold_val_dates = train_unique_dates[fold_val_idx]

    train_indices = np.flatnonzero(
        train_dates.isin(fold_train_dates).to_numpy()
    )

    val_indices = np.flatnonzero(
        train_dates.isin(fold_val_dates).to_numpy()
    )

    cv_splits.append((train_indices, val_indices))

print("\nTime Series Cross Validation Created!")
print("Number of Folds:", len(cv_splits))


# =====================================
# 7. PREPROCESSING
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
# 8. RANDOM FOREST PIPELINE
# =====================================

pipeline = Pipeline([
    ("preprocessor", preprocessor),

    ("classifier", RandomForestClassifier(
        random_state=42,
        n_jobs=1
    ))
])


# =====================================
# 9. HYPERPARAMETER SEARCH SPACE
# =====================================

param_distributions = {

    "classifier__n_estimators": randint(200, 701),

    "classifier__max_depth": [
        None, 8, 12, 16, 20, 25, 30
    ],

    "classifier__min_samples_split": randint(2, 16),

    "classifier__min_samples_leaf": randint(1, 9),

    "classifier__max_features": [
        "sqrt", 0.5, 0.8
    ],

    "classifier__class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ],

    "classifier__bootstrap": [
        True, False
    ]
}


# =====================================
# 10. RANDOMIZED SEARCH CV
# =====================================

random_search = RandomizedSearchCV(

    estimator=pipeline,

    param_distributions=param_distributions,

    n_iter=30,

    scoring="f1_macro",

    cv=cv_splits,

    random_state=42,

    n_jobs=-1,

    verbose=2,

    refit=True,

    error_score="raise"
)

print("\n=====================================")
print("STARTING RANDOM FOREST TUNING")
print("=====================================")

random_search.fit(X_train, y_train)


# =====================================
# 11. BEST PARAMETERS
# =====================================

print("\nBEST PARAMETERS:")

for parameter, value in random_search.best_params_.items():
    print(parameter, ":", value)

print("\nBest Cross-Validation Macro F1:",
      round(random_search.best_score_, 4))


# =====================================
# 12. EVALUATE ON TEST DATA
# =====================================

best_model = random_search.best_estimator_

predictions = best_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    y_test,
    predictions
)


# =====================================
# 13. DISPLAY RESULTS
# =====================================

print("\n=====================================")
print("TUNED RANDOM FOREST RESULTS")
print("=====================================")

print("Accuracy:", round(accuracy, 4))
print("Macro Precision:", round(precision, 4))
print("Macro Recall:", round(recall, 4))
print("Macro F1:", round(macro_f1, 4))
print("Balanced Accuracy:", round(balanced_acc, 4))

print("\nCLASSIFICATION REPORT:")

print(classification_report(
    y_test,
    predictions,
    labels=["H", "D", "A"],
    target_names=["Home Win", "Draw", "Away Win"],
    zero_division=0
))


# =====================================
# 14. SAVE TUNED MODEL
# =====================================

MODEL_PATH = os.path.join(
    MODEL_DIR, "tuned_random_forest.pkl"
)

joblib.dump(best_model, MODEL_PATH)


# Save best parameters

with open(
    os.path.join(MODEL_DIR, "best_parameters.json"),
    "w"
) as file:

    json.dump(
        random_search.best_params_,
        file,
        indent=4
    )


# Save evaluation metrics

metrics_df = pd.DataFrame([{
    "Model": "Tuned Random Forest",
    "Accuracy": accuracy,
    "Macro Precision": precision,
    "Macro Recall": recall,
    "Macro F1": macro_f1,
    "Balanced Accuracy": balanced_acc,
    "CV Macro F1": random_search.best_score_
}])

metrics_df.to_csv(
    os.path.join(MODEL_DIR, "tuned_model_metrics.csv"),
    index=False
)


# =====================================
# 15. CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_test,
    predictions,
    labels=["H", "D", "A"]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Home Win",
        "Draw",
        "Away Win"
    ]
)

fig, ax = plt.subplots(figsize=(8, 6))

disp.plot(
    cmap="Blues",
    ax=ax,
    colorbar=False
)

plt.title("Tuned Random Forest - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(MODEL_DIR, "tuned_confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================
# 16. FINAL SUMMARY
# =====================================

print("\n=====================================")
print("HYPERPARAMETER TUNING COMPLETED!")
print("=====================================")

print("\nBest Model: Tuned Random Forest")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))
print("Balanced Accuracy:", round(balanced_acc, 4))

print("\nSaved Files:")
print("- tuned_random_forest.pkl")
print("- best_parameters.json")
print("- tuned_model_metrics.csv")
print("- tuned_confusion_matrix.png")

print("\nOutput Directory:", MODEL_DIR)
