
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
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

# =====================================
# 1. PATH CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "features.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR, "models", "saved"
)

os.makedirs(MODEL_DIR, exist_ok=True)

# =====================================
# 2. LOAD DATASET
# =====================================

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Original Shape:", df.shape)

# Convert date
df["_Date"] = pd.to_datetime(
    df["Date"], errors="coerce"
)

# Remove invalid dates and targets
df = df.dropna(
    subset=["_Date", "Target"]
)

# Keep valid match outcomes
df = df[
    df["Target"].isin(["H", "D", "A"])
].copy()

# Sort chronologically
df = df.sort_values(
    "_Date"
).reset_index(drop=True)

print("Cleaned Dataset Shape:", df.shape)

# =====================================
# 3. SELECT FEATURES
# =====================================

# Remove information unavailable before kickoff
leakage_columns = [
    "FTR",
    "FTHG", "FTAG",
    "HTR", "HTHG", "HTAG",
    "HS", "AS",
    "HST", "AST",
    "HF", "AF",
    "HC", "AC",
    "HY", "AY",
    "HR", "AR",

    # Match-specific engineered statistics
    "TotalGoals",
    "GoalDifference",
    "TotalShots",
    "TotalShotsOnTarget",
    "TotalCorners",
    "TotalFouls",
    "TotalYellowCards",
    "TotalRedCards"
]

df = df.drop(
    columns=leakage_columns,
    errors="ignore"
)

# Separate input and target
X = df.drop(
    columns=["Target", "Date", "_Date"],
    errors="ignore"
)

y = df["Target"]

# Categorical features
categorical_cols = [
    col for col in [
        "Div",
        "HomeTeam",
        "AwayTeam",
        "Season",
        "Time"
    ]
    if col in X.columns
]

# Numerical features
numeric_cols = [
    col for col in X.columns
    if col not in categorical_cols
]

# Convert numerical columns safely
for col in numeric_cols:
    X[col] = pd.to_numeric(
        X[col],
        errors="coerce"
    )

print("\n========== FEATURE SELECTION ==========")

print("Total Features:", X.shape[1])
print("Categorical Features:", categorical_cols)
print("Numeric Features:", len(numeric_cols))

print("\nSelected Features:")
print(X.columns.tolist())

# =====================================
# 4. CHRONOLOGICAL TRAIN-TEST SPLIT
# =====================================

unique_dates = np.sort(
    df["_Date"].unique()
)

if len(unique_dates) < 2:
    raise ValueError(
        "Not enough unique dates for train-test split."
    )

split_index = int(len(unique_dates) * 0.8)

split_index = min(
    max(split_index, 1),
    len(unique_dates) - 1
)

cutoff = unique_dates[split_index]

train_mask = df["_Date"] < cutoff
test_mask = df["_Date"] >= cutoff

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\n========== DATA SPLITTING ==========")

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("Test Period Starts:", cutoff)

print("\nTraining Distribution:")
print(y_train.value_counts())

print("\nTesting Distribution:")
print(y_test.value_counts())

if X_train.empty or X_test.empty:
    raise ValueError("Training or testing dataset is empty.")

# =====================================
# 5. PREPROCESSING
# =====================================

numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )
    ),
    (
        "scaler",
        StandardScaler(with_mean=False)
    )
])

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="most_frequent"
        )
    ),
    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore"
        )
    )
])

transformers = []

if numeric_cols:
    transformers.append(
        ("numeric", numeric_pipeline, numeric_cols)
    )

if categorical_cols:
    transformers.append(
        ("categorical", categorical_pipeline, categorical_cols)
    )

preprocessor = ColumnTransformer(
    transformers=transformers
)

# =====================================
# 6. DEFINE MODELS
# =====================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=10,
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

}

# =====================================
# 7. TRAIN AND EVALUATE
# =====================================

results = []
trained_models = {}

for name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions
    predictions = pipeline.predict(X_test)

    # Evaluation metrics
    accuracy = accuracy_score(
        y_test, predictions
    )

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

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_test,
        predictions
    )

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Balanced Accuracy": balanced_acc
    })

    trained_models[name] = pipeline

    print("\nAccuracy:", round(accuracy, 4))
    print("Macro Precision:", round(precision, 4))
    print("Macro Recall:", round(recall, 4))
    print("Macro F1 Score:", round(f1, 4))
    print("Balanced Accuracy:", round(balanced_acc, 4))

    print("\nClassification Report:")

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

# =====================================
# 8. MODEL COMPARISON
# =====================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")

print(
    results_df.to_string(index=False)
)

# Save comparison results
comparison_path = os.path.join(
    MODEL_DIR,
    "model_comparison.csv"
)

results_df.to_csv(
    comparison_path,
    index=False
)

print("\nModel comparison saved!")

# =====================================
# 9. SAVE BEST MODEL
# =====================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[
    best_model_name
]

best_model_path = os.path.join(
    MODEL_DIR,
    "best_model.pkl"
)

joblib.dump(
    best_model,
    best_model_path
)

print("\nBest Model:", best_model_name)

print("Best Macro F1:",
      round(results_df.iloc[0]["F1 Score"], 4))

print("Best Model Saved Successfully!")

# =====================================
# 10. CONFUSION MATRIX
# =====================================

best_predictions = best_model.predict(
    X_test
)

cm = confusion_matrix(
    y_test,
    best_predictions,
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

fig, ax = plt.subplots(
    figsize=(8, 6)
)

disp.plot(
    cmap="Blues",
    ax=ax,
    colorbar=False
)

plt.title(
    f"Confusion Matrix - {best_model_name}"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        MODEL_DIR,
        "confusion_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nConfusion Matrix Saved!")

# =====================================
# 11. FINAL SUMMARY
# =====================================

print("\n" + "=" * 50)

print("MODEL TRAINING COMPLETED SUCCESSFULLY!")

print("\nBest Algorithm:", best_model_name)

print("Accuracy:",
      round(results_df.iloc[0]["Accuracy"], 4))

print("Macro F1:",
      round(results_df.iloc[0]["F1 Score"], 4))

print("Balanced Accuracy:",
      round(
          results_df.iloc[0]["Balanced Accuracy"], 4
      ))

print("\nSaved Files:")
print("- best_model.pkl")
print("- model_comparison.csv")
print("- confusion_matrix.png")

print("\nOutput Directory:", MODEL_DIR)

print("=" * 50)
