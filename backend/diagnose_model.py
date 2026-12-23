
import os
import joblib
import pandas as pd
from collections import Counter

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

# Load model
artifact = joblib.load(MODEL_PATH)

if isinstance(artifact, dict):
    model = artifact["model"]
else:
    model = artifact

print("\nMODEL CLASSES:")
print(model.classes_)

# Load dataset
df = pd.read_csv(DATA_PATH)

target_col = (
    "Target" if "Target" in df.columns else "FTR"
)

if target_col not in df.columns:
    raise ValueError("Target column not found.")

# Actual class distribution
print("\nACTUAL RESULT DISTRIBUTION:")
print(df[target_col].value_counts())

print("\nACTUAL RESULT PERCENTAGES:")
print(
    (df[target_col].value_counts(normalize=True) * 100)
    .round(2)
)

# Prepare model input
feature_columns = list(
    model.named_steps["preprocessor"].feature_names_in_
)

X = df.reindex(columns=feature_columns)

# Predictions on the dataset
predictions = model.predict(X)

print("\nMODEL PREDICTION DISTRIBUTION:")
print(Counter(predictions))

print("\nPREDICTION PERCENTAGES:")
print(
    pd.Series(predictions)
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nPROBABILITY SAMPLE:")

probabilities = model.predict_proba(X.tail(10))

for prediction, probability in zip(
    model.predict(X.tail(10)),
    probabilities
):
    print(
        f"Prediction: {prediction} | "
        f"Probabilities: "
        f"{dict(zip(model.classes_, probability.round(3)))}"
    )
