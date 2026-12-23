
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib

from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

# =====================================
# 1. PATH CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "features.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models", "saved")

MODEL_PATH = os.path.join(
    MODEL_DIR, "best_model.pkl"
)

os.makedirs(MODEL_DIR, exist_ok=True)

# =====================================
# 2. LOAD DATASET AND MODEL
# =====================================

df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)

print("Dataset loaded successfully!")
print("Model loaded successfully!")

# =====================================
# 3. PREPARE DATA
# =====================================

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

# Remove match-result leakage columns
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
# 4. CHRONOLOGICAL TEST DATA
# =====================================

unique_dates = np.sort(df["_Date"].unique())

cutoff = unique_dates[
    int(len(unique_dates) * 0.8)
]

test_mask = df["_Date"] >= cutoff

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

print("\nTest Samples:", len(X_test))
print("Test Period Starts:", cutoff)

# =====================================
# 5. BASELINE MODEL PERFORMANCE
# =====================================

predictions = model.predict(X_test)

baseline_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

print("\nBaseline Macro F1:", round(baseline_f1, 4))

# =====================================
# 6. PERMUTATION FEATURE IMPORTANCE
# =====================================

print("\nCalculating Feature Importance...")

importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="f1_macro",
    n_repeats=10,
    random_state=42,
    n_jobs=1
)

# =====================================
# 7. CREATE IMPORTANCE DATAFRAME
# =====================================

importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": importance.importances_mean,
    "Std": importance.importances_std
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

print("\n========== FEATURE IMPORTANCE ==========")

print(
    importance_df.head(20).to_string(index=False)
)

# Save complete feature importance
importance_df.to_csv(
    os.path.join(
        MODEL_DIR,
        "feature_importance.csv"
    ),
    index=False
)

# =====================================
# 8. VISUALIZE TOP 20 FEATURES
# =====================================

top_features = importance_df.head(20).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(12, 8))

plt.barh(
    top_features["Feature"],
    top_features["Importance"],
    xerr=top_features["Std"],
    capsize=3
)

plt.title("Top 20 Feature Importance - Random Forest")
plt.xlabel("Decrease in Macro F1 Score")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    os.path.join(
        MODEL_DIR,
        "feature_importance.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =====================================
# 9. FINAL SUMMARY
# =====================================

print("\nFeature Importance Analysis Completed!")

print("\nTop 10 Important Features:")

for _, row in importance_df.head(10).iterrows():
    print(
        f"{row['Feature']}: "
        f"{row['Importance']:.5f}"
    )

print("\nSaved Files:")
print("- feature_importance.csv")
print("- feature_importance.png")

print("\nOutput Directory:", MODEL_DIR)
