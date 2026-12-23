
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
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

# FrozenEstimator supports calibration on a separate holdout set.
try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None


# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "features.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models", "saved")
os.makedirs(MODEL_DIR, exist_ok=True)

PARAM_PATH = os.path.join(
    MODEL_DIR, "best_parameters.json"
)

LABELS = ["H", "D", "A"]


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

df["_Date"] = pd.to_datetime(
    df["Date"], errors="coerce"
)

df = df.dropna(
    subset=["_Date", "Target"]
)

df = df[df["Target"].isin(LABELS)]

df = df.sort_values(
    "_Date"
).reset_index(drop=True)

print("Dataset Shape:", df.shape)


# ==========================================
# 3. FEATURE SELECTION
# ==========================================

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
    X[col] = pd.to_numeric(
        X[col], errors="coerce"
    )

print("Total Features:", X.shape[1])


# ==========================================
# 4. CHRONOLOGICAL 60/20/20 SPLIT
# ==========================================

unique_dates = np.sort(
    df["_Date"].unique()
)

if len(unique_dates) < 10:
    raise ValueError("Insufficient unique match dates.")

train_cutoff = unique_dates[
    int(len(unique_dates) * 0.60)
]

calibration_cutoff = unique_dates[
    int(len(unique_dates) * 0.80)
]

train_mask = df["_Date"] < train_cutoff

calibration_mask = (
    (df["_Date"] >= train_cutoff) &
    (df["_Date"] < calibration_cutoff)
)

test_mask = df["_Date"] >= calibration_cutoff

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_cal = X.loc[calibration_mask]
y_cal = y.loc[calibration_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

print("\nCHRONOLOGICAL DATA SPLIT")
print("-" * 40)

print("Training:", len(X_train))
print("Calibration:", len(X_cal))
print("Testing:", len(X_test))

print("Training ends:", train_cutoff)
print("Test starts:", calibration_cutoff)

for name, target in [
    ("Training", y_train),
    ("Calibration", y_cal),
    ("Testing", y_test)
]:
    missing_classes = set(LABELS) - set(target.unique())

    if missing_classes:
        raise ValueError(
            f"{name} period is missing classes: {missing_classes}"
        )


# ==========================================
# 5. PREPROCESSING
# ==========================================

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


# ==========================================
# 6. LOAD TUNED PARAMETERS
# ==========================================

with open(PARAM_PATH, "r") as file:
    saved_params = json.load(file)

tuned_params = {
    key.replace("classifier__", ""): value
    for key, value in saved_params.items()
    if key.startswith("classifier__")
}

print("\nTuned Parameters:")
print(tuned_params)


# ==========================================
# 7. DEFINE MODEL FACTORY
# ==========================================

def create_pipeline(params):

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            **params,
            random_state=42,
            n_jobs=-1
        ))
    ])


default_params = {
    "n_estimators": 200,
    "max_depth": 15,
    "min_samples_split": 5,
    "class_weight": "balanced"
}

default_model = create_pipeline(default_params)

tuned_model = create_pipeline(tuned_params)


# ==========================================
# 8. TRAIN DEFAULT AND TUNED MODELS
# ==========================================

print("\nTraining Default Random Forest...")

default_model.fit(X_train, y_train)

print("Default model trained!")

print("\nTraining Tuned Random Forest...")

tuned_model.fit(X_train, y_train)

print("Tuned model trained!")


# ==========================================
# 9. PROBABILITY ALIGNMENT
# ==========================================

def get_probabilities(model, data):

    probabilities = model.predict_proba(data)

    model_classes = list(model.classes_)

    order = [
        model_classes.index(label)
        for label in LABELS
    ]

    return probabilities[:, order]


# ==========================================
# 10. OPTIMIZE DRAW THRESHOLD
# ==========================================

print("\nOptimizing Draw Threshold...")

cal_probabilities = get_probabilities(
    tuned_model, X_cal
)


def apply_draw_threshold(probabilities, threshold):

    predictions = []

    for row in probabilities:

        home_prob = row[0]
        draw_prob = row[1]
        away_prob = row[2]

        if draw_prob >= threshold:
            predictions.append("D")

        elif home_prob >= away_prob:
            predictions.append("H")

        else:
            predictions.append("A")

    return np.array(predictions)


threshold_results = []

threshold_values = np.arange(
    0.15, 0.601, 0.01
)

for threshold in threshold_values:

    predictions = apply_draw_threshold(
        cal_probabilities,
        threshold
    )

    macro_f1 = f1_score(
        y_cal,
        predictions,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        "Macro F1": macro_f1
    })

threshold_df = pd.DataFrame(threshold_results)

best_threshold = float(
    threshold_df.loc[
        threshold_df["Macro F1"].idxmax(),
        "Threshold"
    ]
)

threshold_df.to_csv(
    os.path.join(MODEL_DIR, "final_threshold_search.csv"),
    index=False
)

print("Optimal Draw Threshold:", best_threshold)


# ==========================================
# 11. MODEL 1: DEFAULT RANDOM FOREST
# ==========================================

default_prob = get_probabilities(
    default_model, X_test
)

default_predictions = np.array([
    LABELS[i]
    for i in np.argmax(default_prob, axis=1)
])


# ==========================================
# 12. MODEL 2: TUNED RANDOM FOREST
# ==========================================

tuned_prob = get_probabilities(
    tuned_model, X_test
)

tuned_predictions = np.array([
    LABELS[i]
    for i in np.argmax(tuned_prob, axis=1)
])


# ==========================================
# 13. MODEL 3: THRESHOLD OPTIMIZED RF
# ==========================================

threshold_predictions = apply_draw_threshold(
    tuned_prob,
    best_threshold
)


# ==========================================
# 14. MODEL 4: TIME-SERIES CALIBRATED RF
# ==========================================

print("\nTraining Time-Series Calibrated RF...")

time_calibrated = CalibratedClassifierCV(
    estimator=create_pipeline(default_params),
    method="sigmoid",
    cv=TimeSeriesSplit(n_splits=5),
    ensemble=True,
    n_jobs=-1
)

time_calibrated.fit(X_train, y_train)

time_cal_prob = get_probabilities(
    time_calibrated, X_test
)

time_cal_predictions = np.array([
    LABELS[i]
    for i in np.argmax(time_cal_prob, axis=1)
])


# ==========================================
# 15. MODEL 5: CHRONOLOGICAL HOLDOUT CALIBRATION
# ==========================================

print("\nTraining Chronological Holdout Calibration...")

if FrozenEstimator is not None:

    frozen_model = FrozenEstimator(tuned_model)

    chronological_calibrated = CalibratedClassifierCV(
        estimator=frozen_model,
        method="sigmoid"
    )

else:

    # Compatibility fallback for older scikit-learn versions.
    chronological_calibrated = CalibratedClassifierCV(
        estimator=tuned_model,
        method="sigmoid",
        cv="prefit"
    )

chronological_calibrated.fit(X_cal, y_cal)

chronological_prob = get_probabilities(
    chronological_calibrated, X_test
)

chronological_predictions = np.array([
    LABELS[i]
    for i in np.argmax(chronological_prob, axis=1)
])


# ==========================================
# 16. EVALUATION FUNCTION
# ==========================================

def evaluate_model(
    name,
    predictions,
    probabilities
):

    return {
        "Model": name,

        "Accuracy": accuracy_score(
            y_test, predictions
        ),

        "Macro Precision": precision_score(
            y_test,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0
        ),

        "Macro Recall": recall_score(
            y_test,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0
        ),

        "Macro F1": f1_score(
            y_test,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            y_test, predictions
        ),

        "Log Loss": log_loss(
            y_test,
            probabilities,
            labels=LABELS
        ),

        "Draw Recall": recall_score(
            y_test,
            predictions,
            labels=["D"],
            average="macro",
            zero_division=0
        )
    }


# ==========================================
# 17. COMPARE ALL FIVE MODELS
# ==========================================

print("\nEvaluating Models...")

model_objects = {
    "Default Random Forest": default_model,

    "Tuned Random Forest": tuned_model,

    "Threshold Optimized Random Forest": tuned_model,

    "Time-Series Calibrated RF": time_calibrated,

    "Chronological Holdout Calibrated RF":
        chronological_calibrated
}

prediction_sets = {
    "Default Random Forest": (
        default_predictions, default_prob
    ),

    "Tuned Random Forest": (
        tuned_predictions, tuned_prob
    ),

    "Threshold Optimized Random Forest": (
        threshold_predictions, tuned_prob
    ),

    "Time-Series Calibrated RF": (
        time_cal_predictions, time_cal_prob
    ),

    "Chronological Holdout Calibrated RF": (
        chronological_predictions, chronological_prob
    )
}

results = []

for name, (predictions, probabilities) in prediction_sets.items():

    results.append(
        evaluate_model(
            name,
            predictions,
            probabilities
        )
    )

results_df = pd.DataFrame(results)

# Higher Macro F1 is the primary selection criterion.
results_df = results_df.sort_values(
    by=["Macro F1", "Balanced Accuracy"],
    ascending=False
).reset_index(drop=True)

results_df.to_csv(
    os.path.join(
        MODEL_DIR,
        "final_model_comparison.csv"
    ),
    index=False
)

print("\n========== FINAL MODEL COMPARISON ==========")

print(
    results_df.to_string(index=False)
)


# ==========================================
# 18. SELECT BEST MODEL
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

best_model = model_objects[best_model_name]

best_predictions, best_probabilities = prediction_sets[
    best_model_name
]

print("\nBEST MODEL:", best_model_name)

# Save model and prediction configuration.
# Threshold models require the threshold at inference time.

if best_model_name == "Threshold Optimized Random Forest":

    final_artifact = {
        "model": best_model,
        "prediction_type": "draw_threshold",
        "draw_threshold": best_threshold,
        "classes": LABELS
    }

else:

    final_artifact = {
        "model": best_model,
        "prediction_type": "predict",
        "classes": LABELS
    }

joblib.dump(
    final_artifact,
    os.path.join(
        MODEL_DIR,
        "final_best_model.pkl"
    )
)


# ==========================================
# 19. SAVE CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=LABELS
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

plt.title(
    f"Final Confusion Matrix - {best_model_name}"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        MODEL_DIR,
        "final_confusion_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 20. SAVE FINAL REPORT
# ==========================================

report = classification_report(
    y_test,
    best_predictions,
    labels=LABELS,
    target_names=[
        "Home Win",
        "Draw",
        "Away Win"
    ],
    zero_division=0
)

with open(
    os.path.join(
        MODEL_DIR,
        "final_model_report.txt"
    ),
    "w"
) as file:

    file.write("FOOTBALL IQ - FINAL MODEL REPORT\n")
    file.write("=" * 45 + "\n\n")

    file.write(f"Best Model: {best_model_name}\n")

    file.write(
        f"Draw Threshold: {best_threshold:.2f}\n\n"
    )

    file.write(
        results_df.to_string(index=False)
    )

    file.write("\n\nCLASSIFICATION REPORT\n")
    file.write(report)


# ==========================================
# 21. SAVE THRESHOLD CONFIGURATION
# ==========================================

with open(
    os.path.join(
        MODEL_DIR,
        "final_draw_threshold.json"
    ),
    "w"
) as file:

    json.dump(
        {"draw_threshold": best_threshold},
        file,
        indent=4
    )


# ==========================================
# 22. FINAL SUMMARY
# ==========================================

best_row = results_df.iloc[0]

print("\n" + "=" * 50)
print("FINAL MODEL COMPARISON COMPLETED!")
print("=" * 50)

print("\nBest Model:", best_model_name)

print("Accuracy:", round(best_row["Accuracy"], 4))
print("Macro F1:", round(best_row["Macro F1"], 4))
print("Balanced Accuracy:", round(
    best_row["Balanced Accuracy"], 4
))
print("Draw Recall:", round(
    best_row["Draw Recall"], 4
))
print("Log Loss:", round(
    best_row["Log Loss"], 4
))

print("\nSaved Files:")
print("- final_model_comparison.csv")
print("- final_best_model.pkl")
print("- final_confusion_matrix.png")
print("- final_model_report.txt")
print("- final_threshold_search.csv")
print("- final_draw_threshold.json")

print("\nOutput Directory:", MODEL_DIR)

print("\nFINAL MODEL SELECTION COMPLETED!")
