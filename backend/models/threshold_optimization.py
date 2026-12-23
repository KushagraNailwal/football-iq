
import pandas as pd
import numpy as np
import os
import json
import joblib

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

PARAM_PATH = os.path.join(
    MODEL_DIR, "best_parameters.json"
)

os.makedirs(MODEL_DIR, exist_ok=True)


# =====================================
# 2. LOAD DATA
# =====================================

df = pd.read_csv(DATA_PATH)

df["_Date"] = pd.to_datetime(
    df["Date"], errors="coerce"
)

df = df.dropna(
    subset=["_Date", "Target"]
)

df = df[df["Target"].isin(["H", "D", "A"])]

df = df.sort_values("_Date").reset_index(drop=True)

print("Dataset loaded:", df.shape)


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

X = df.drop(
    columns=["Target", "Date", "_Date"],
    errors="ignore"
)

y = df["Target"]


# =====================================
# 4. IDENTIFY FEATURES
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
    X[col] = pd.to_numeric(
        X[col], errors="coerce"
    )


# =====================================
# 5. CHRONOLOGICAL SPLITS
# =====================================

unique_dates = np.sort(df["_Date"].unique())

if len(unique_dates) < 10:
    raise ValueError("Insufficient unique dates.")

# Original 80% training / 20% testing

outer_cutoff = int(len(unique_dates) * 0.80)

test_start_date = unique_dates[outer_cutoff]

train_mask = df["_Date"] < test_start_date
test_mask = df["_Date"] >= test_start_date

X_train_full = X.loc[train_mask].reset_index(drop=True)
y_train_full = y.loc[train_mask].reset_index(drop=True)

X_test = X.loc[test_mask].reset_index(drop=True)
y_test = y.loc[test_mask].reset_index(drop=True)

train_dates = df.loc[
    train_mask, "_Date"
].reset_index(drop=True)

# Split original training data into 80% training
# and 20% validation, keeping dates together.

training_dates = np.sort(train_dates.unique())

inner_cutoff = int(len(training_dates) * 0.80)

validation_start_date = training_dates[inner_cutoff]

model_train_mask = train_dates < validation_start_date
validation_mask = train_dates >= validation_start_date

X_train = X_train_full.loc[model_train_mask].reset_index(drop=True)
y_train = y_train_full.loc[model_train_mask].reset_index(drop=True)

X_val = X_train_full.loc[validation_mask].reset_index(drop=True)
y_val = y_train_full.loc[validation_mask].reset_index(drop=True)

print("\nDATA SPLIT")
print("Model Training:", len(X_train))
print("Validation:", len(X_val))
print("Final Testing:", len(X_test))

print("Validation starts:", validation_start_date)
print("Final test starts:", test_start_date)


# =====================================
# 6. LOAD BEST HYPERPARAMETERS
# =====================================

with open(PARAM_PATH, "r") as file:
    best_params = json.load(file)

# Remove pipeline parameter prefixes

rf_params = {
    key.replace("classifier__", ""): value
    for key, value in best_params.items()
}

print("\nLoaded Best Parameters:")
print(rf_params)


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
    ("imputer", SimpleImputer(
        strategy="most_frequent"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])


# =====================================
# 8. CREATE RANDOM FOREST PIPELINE
# =====================================

rf_params["random_state"] = 42
rf_params["n_jobs"] = -1

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(**rf_params))
])


# =====================================
# 9. TRAIN ON EARLIER MATCHES
# =====================================

print("\nTraining Random Forest...")

pipeline.fit(X_train, y_train)

print("Initial model trained successfully!")


# =====================================
# 10. VALIDATION PROBABILITIES
# =====================================

val_probabilities = pipeline.predict_proba(X_val)

classes = list(pipeline.named_steps["classifier"].classes_)

if not all(label in classes for label in ["H", "D", "A"]):
    raise ValueError(
        "Training data must contain all three outcomes: H, D and A."
    )

home_idx = classes.index("H")
draw_idx = classes.index("D")
away_idx = classes.index("A")


# =====================================
# 11. THRESHOLD OPTIMIZATION
# =====================================

def apply_draw_threshold(probabilities, threshold):

    predictions = []

    for probability in probabilities:

        home_prob = probability[home_idx]
        draw_prob = probability[draw_idx]
        away_prob = probability[away_idx]

        if draw_prob >= threshold:
            predictions.append("D")

        elif home_prob >= away_prob:
            predictions.append("H")

        else:
            predictions.append("A")

    return np.array(predictions)


threshold_results = []

thresholds = np.arange(0.10, 0.61, 0.01)

for threshold in thresholds:

    val_predictions = apply_draw_threshold(
        val_probabilities,
        threshold
    )

    macro_f1 = f1_score(
        y_val,
        val_predictions,
        labels=["H", "D", "A"],
        average="macro",
        zero_division=0
    )

    draw_recall = recall_score(
        y_val,
        val_predictions,
        labels=["D"],
        average="macro",
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_val,
        val_predictions
    )

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        "Macro F1": macro_f1,
        "Draw Recall": draw_recall,
        "Balanced Accuracy": balanced_acc
    })


threshold_df = pd.DataFrame(threshold_results)

threshold_df = threshold_df.sort_values(
    by=["Macro F1", "Balanced Accuracy"],
    ascending=False
).reset_index(drop=True)

best_threshold = float(
    threshold_df.iloc[0]["Threshold"]
)

print("\n=====================================")
print("THRESHOLD OPTIMIZATION RESULTS")
print("=====================================")

print(threshold_df.head(10).to_string(index=False))

print("\nBest Draw Threshold:", best_threshold)


# =====================================
# 12. SAVE THRESHOLD RESULTS
# =====================================

threshold_df.to_csv(
    os.path.join(
        MODEL_DIR, "threshold_comparison.csv"
    ),
    index=False
)

with open(
    os.path.join(
        MODEL_DIR, "optimal_threshold.json"
    ),
    "w"
) as file:

    json.dump(
        {"draw_threshold": best_threshold},
        file,
        indent=4
    )


# =====================================
# 13. RETRAIN ON FULL TRAINING PERIOD
# =====================================

print("\nRetraining on full training data...")

final_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(**rf_params))
])

final_model.fit(
    X_train_full,
    y_train_full
)

print("Final model trained successfully!")


# =====================================
# 14. FINAL TEST EVALUATION
# =====================================

test_probabilities = final_model.predict_proba(X_test)

default_predictions = final_model.predict(X_test)

optimized_predictions = apply_draw_threshold(
    test_probabilities,
    best_threshold
)


def evaluate_model(name, actual, predicted):

    print("\n=====================================")
    print(name)
    print("=====================================")

    accuracy = accuracy_score(actual, predicted)

    macro_precision = precision_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        actual,
        predicted
    )

    draw_recall = recall_score(
        actual,
        predicted,
        labels=["D"],
        average="macro",
        zero_division=0
    )

    print("Accuracy:", round(accuracy, 4))
    print("Macro Precision:", round(macro_precision, 4))
    print("Macro Recall:", round(macro_recall, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Balanced Accuracy:", round(balanced_acc, 4))
    print("Draw Recall:", round(draw_recall, 4))

    print("\nClassification Report:")

    print(classification_report(
        actual,
        predicted,
        labels=["H", "D", "A"],
        target_names=[
            "Home Win",
            "Draw",
            "Away Win"
        ],
        zero_division=0
    ))

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Macro Precision": macro_precision,
        "Macro Recall": macro_recall,
        "Macro F1": macro_f1,
        "Balanced Accuracy": balanced_acc,
        "Draw Recall": draw_recall
    }


# Default prediction

default_metrics = evaluate_model(
    "Default Random Forest",
    y_test,
    default_predictions
)

# Optimized threshold prediction

optimized_metrics = evaluate_model(
    "Threshold Optimized Random Forest",
    y_test,
    optimized_predictions
)


# =====================================
# 15. SAVE FINAL COMPARISON
# =====================================

comparison_df = pd.DataFrame([
    default_metrics,
    optimized_metrics
])

comparison_df.to_csv(
    os.path.join(
        MODEL_DIR, "threshold_model_comparison.csv"
    ),
    index=False
)

print("\nFINAL MODEL COMPARISON")

print(
    comparison_df.to_string(index=False)
)


# =====================================
# 16. SAVE FINAL MODEL
# =====================================

joblib.dump(
    final_model,
    os.path.join(
        MODEL_DIR, "threshold_optimized_model.pkl"
    )
)

print("\nFinal model saved successfully!")


# =====================================
# 17. SAVE CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_test,
    optimized_predictions,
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

plt.title("Threshold Optimized Random Forest")
plt.tight_layout()

plt.savefig(
    os.path.join(
        MODEL_DIR, "threshold_confusion_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================
# 18. FINAL SUMMARY
# =====================================

print("\n=====================================")
print("THRESHOLD OPTIMIZATION COMPLETED!")
print("=====================================")

print("Optimal Draw Threshold:", best_threshold)

print("\nSaved Files:")
print("- threshold_optimized_model.pkl")
print("- optimal_threshold.json")
print("- threshold_comparison.csv")
print("- threshold_model_comparison.csv")
print("- threshold_confusion_matrix.png")

print("\nOutput Directory:", MODEL_DIR)
