
import pandas as pd
import numpy as np
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report
)

# =====================================
# 1. PATH CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "features.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "models", "saved")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================
# 2. LOAD DATASET
# =====================================

df = pd.read_csv(DATA_PATH)

df["_Date"] = pd.to_datetime(
    df["Date"], errors="coerce"
)

df = df.dropna(
    subset=["_Date", "Target"]
)

df = df[df["Target"].isin(["H", "D", "A"])]

df = df.sort_values(
    "_Date"
).reset_index(drop=True)

print("Dataset Loaded:", df.shape)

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
# 4. IDENTIFY BETTING ODDS
# =====================================

odds_prefixes = (
    "B365", "BW", "IW", "PS",
    "WH", "VC", "Max", "Avg", "BF"
)

odds_cols = [
    col for col in X.columns
    if col.startswith(odds_prefixes)
]

# Model A: All available features
X_with_odds = X.copy()

# Model B: Remove betting odds
X_without_odds = X.drop(
    columns=odds_cols,
    errors="ignore"
)

print("\nBetting Odds Features:", len(odds_cols))
print("Features With Odds:", X_with_odds.shape[1])
print("Features Without Odds:", X_without_odds.shape[1])

# =====================================
# 5. CHRONOLOGICAL TRAIN-TEST SPLIT
# =====================================

unique_dates = np.sort(df["_Date"].unique())

cutoff = unique_dates[
    int(len(unique_dates) * 0.8)
]

train_mask = df["_Date"] < cutoff
test_mask = df["_Date"] >= cutoff

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\nTraining Samples:", len(y_train))
print("Testing Samples:", len(y_test))
print("Test Period Starts:", cutoff)

# =====================================
# 6. MODEL TRAINING FUNCTION
# =====================================

def train_and_evaluate(X_data, model_name):

    categorical_cols = [
        col for col in ["HomeTeam", "AwayTeam", "Season"]
        if col in X_data.columns
    ]

    numeric_cols = [
        col for col in X_data.columns
        if col not in categorical_cols
    ]

    X_data = X_data.copy()

    for col in numeric_cols:
        X_data[col] = pd.to_numeric(
            X_data[col], errors="coerce"
        )

    X_train = X_data.loc[train_mask]
    X_test = X_data.loc[test_mask]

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

    model = Pipeline([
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

    print("\nTraining:", model_name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test, predictions
    )

    macro_f1 = f1_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_test, predictions
    )

    print("\n", model_name)
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Balanced Accuracy:", round(balanced_acc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=["H", "D", "A"],
        target_names=["Home Win", "Draw", "Away Win"],
        zero_division=0
    ))

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Balanced Accuracy": balanced_acc
    }

# =====================================
# 7. COMPARE BOTH MODELS
# =====================================

results = []

results.append(
    train_and_evaluate(
        X_with_odds,
        "Random Forest - With Odds"
    )
)

results.append(
    train_and_evaluate(
        X_without_odds,
        "Random Forest - Without Odds"
    )
)

# =====================================
# 8. SAVE COMPARISON
# =====================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "odds_comparison.csv"
    ),
    index=False
)

print("\n========== FINAL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nComparison saved successfully!")
print("Output:", OUTPUT_DIR)
