
import os
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import issparse

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "features.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "saved", "final_best_model.pkl"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "models", "saved", "shap"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 55)
print("FOOTBALL IQ - SHAP EXPLAINABILITY ANALYSIS")
print("=" * 55)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading dataset...")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

df = df.dropna(subset=["Target"])

df = df[
    df["Target"].isin(["H", "D", "A"])
].copy()

print("Valid Dataset Shape:", df.shape)


# ==========================================
# 3. LOAD SAVED MODEL
# ==========================================

print("\nLoading trained model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

saved_object = joblib.load(MODEL_PATH)

# Extract pipeline from saved dictionary
if isinstance(saved_object, dict):

    pipeline = saved_object["model"]

else:

    pipeline = saved_object

# Extract pipeline components
if not hasattr(pipeline, "named_steps"):
    raise TypeError(
        "Saved model is not a Scikit-learn Pipeline."
    )

preprocessor = pipeline.named_steps["preprocessor"]

rf_model = pipeline.named_steps["classifier"]

print("Pipeline Loaded Successfully!")

print("Preprocessor:", type(preprocessor).__name__)

print("Classifier:", type(rf_model).__name__)

if type(rf_model).__name__ != "RandomForestClassifier":
    raise TypeError(
        "Expected RandomForestClassifier."
    )

classes = list(rf_model.classes_)

print("Model Classes:", classes)


# ==========================================
# 4. PREPARE INPUT FEATURES
# ==========================================

print("\nPreparing input features...")

# Get exact input columns used during training
feature_columns = list(
    preprocessor.feature_names_in_
)

missing_columns = [
    col for col in feature_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing features in dataset: {missing_columns}"
    )

X = df[feature_columns].copy()

# Identify numerical columns from fitted preprocessor
numeric_cols = list(
    preprocessor.transformers_[0][2]
)

# Convert numerical columns safely
for col in numeric_cols:

    X[col] = pd.to_numeric(
        X[col],
        errors="coerce"
    )

print("Total Input Features:", X.shape[1])

print("Numeric Features:", len(numeric_cols))


# ==========================================
# 5. SELECT REPRESENTATIVE SAMPLE
# ==========================================

print("\nSelecting representative samples...")

SAMPLE_SIZE = min(300, len(X))

X_sample = X.sample(
    n=SAMPLE_SIZE,
    random_state=42
)

print("Sample Size:", len(X_sample))


# ==========================================
# 6. TRANSFORM FEATURES
# ==========================================

print("\nTransforming features...")

X_transformed = preprocessor.transform(
    X_sample
)

# Convert sparse matrix to dense
if issparse(X_transformed):

    X_transformed = X_transformed.toarray()

X_transformed = np.asarray(
    X_transformed,
    dtype=np.float64
)

# Get transformed feature names
feature_names = list(
    preprocessor.get_feature_names_out()
)

print("Transformed Dataset Shape:", X_transformed.shape)

print("Transformed Features:", len(feature_names))


# ==========================================
# 7. INITIALIZE SHAP EXPLAINER
# ==========================================

print("\nInitializing SHAP TreeExplainer...")

explainer = shap.TreeExplainer(
    rf_model
)

print("SHAP Explainer Initialized Successfully!")


# ==========================================
# 8. CALCULATE SHAP VALUES
# ==========================================

print("\nCalculating SHAP values...")

raw_shap_values = explainer.shap_values(
    X_transformed
)

# ==========================================
# 9. NORMALIZE MULTICLASS SHAP VALUES
# ==========================================

print("\nProcessing SHAP values...")

if hasattr(raw_shap_values, "values"):

    raw_shap_values = raw_shap_values.values

if isinstance(raw_shap_values, list):

    shap_values = np.stack(
        raw_shap_values,
        axis=-1
    )

else:

    shap_values = np.asarray(
        raw_shap_values
    )

# Handle binary/single-output SHAP format
if shap_values.ndim == 2:

    shap_values = shap_values[:, :, np.newaxis]

if shap_values.ndim != 3:

    raise ValueError(
        f"Unexpected SHAP shape: {shap_values.shape}"
    )

if shap_values.shape[1] != len(feature_names):

    raise ValueError(
        "SHAP feature count does not match transformed features."
    )

if shap_values.shape[2] != len(classes):

    raise ValueError(
        "SHAP class count does not match model classes."
    )

print("SHAP Values Shape:", shap_values.shape)

print("SHAP Calculation Completed!")


# ==========================================
# 10. GLOBAL FEATURE IMPORTANCE
# ==========================================

print("\nCalculating global feature importance...")

global_importance = np.mean(
    np.abs(shap_values),
    axis=(0, 2)
)

importance_df = pd.DataFrame({

    "Feature": feature_names,

    "Mean Absolute SHAP": global_importance

})

importance_df = importance_df.sort_values(
    by="Mean Absolute SHAP",
    ascending=False
)

importance_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "shap_feature_importance.csv"
    ),
    index=False
)

print("\nTOP 20 IMPORTANT FEATURES")

print(
    importance_df.head(20).to_string(index=False)
)


# ==========================================
# 11. GLOBAL SHAP BAR PLOT
# ==========================================

print("\nGenerating global SHAP bar plot...")

top_features = importance_df.head(20).sort_values(
    by="Mean Absolute SHAP"
)

plt.figure(figsize=(12, 9))

plt.barh(
    top_features["Feature"],
    top_features["Mean Absolute SHAP"]
)

plt.xlabel("Mean Absolute SHAP Value")

plt.ylabel("Features")

plt.title(
    "Global SHAP Feature Importance - Football IQ"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "shap_global_bar.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 12. CLASS-WISE SHAP SUMMARY PLOTS
# ==========================================

print("\nGenerating class-wise SHAP plots...")

class_names = {

    "H": "Home Win",

    "D": "Draw",

    "A": "Away Win"

}

for class_index, class_code in enumerate(classes):

    display_name = class_names.get(
        class_code,
        str(class_code)
    )

    print("\nProcessing:", display_name)

    class_shap = shap_values[:, :, class_index]

    # -------------------------------
    # Summary Plot
    # -------------------------------

    plt.figure(figsize=(12, 9))

    shap.summary_plot(
        class_shap,
        X_transformed,
        feature_names=feature_names,
        max_display=20,
        show=False
    )

    plt.title(
        f"SHAP Summary - {display_name}"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"shap_summary_{class_code}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------------
    # Class-wise Bar Plot
    # -------------------------------

    class_importance = np.mean(
        np.abs(class_shap),
        axis=0
    )

    class_importance_df = pd.DataFrame({

        "Feature": feature_names,

        "Importance": class_importance

    }).sort_values(
        by="Importance",
        ascending=False
    )

    top_class_features = class_importance_df.head(
        20
    ).sort_values(
        by="Importance"
    )

    plt.figure(figsize=(12, 9))

    plt.barh(
        top_class_features["Feature"],
        top_class_features["Importance"]
    )

    plt.xlabel("Mean Absolute SHAP Value")

    plt.ylabel("Features")

    plt.title(
        f"SHAP Feature Importance - {display_name}"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"shap_bar_{class_code}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# 13. SAVE MATCH-LEVEL SHAP VALUES
# ==========================================

print("\nSaving match-level SHAP values...")

for class_index, class_code in enumerate(classes):

    class_df = pd.DataFrame(
        shap_values[:, :, class_index],
        columns=feature_names
    )

    class_df.insert(
        0,
        "MatchIndex",
        X_sample.index.to_numpy()
    )

    class_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"shap_values_{class_code}.csv"
        ),
        index=False
    )


# ==========================================
# 14. SAVE SHAP SUMMARY DATA
# ==========================================

summary_data = []

for class_index, class_code in enumerate(classes):

    class_shap = shap_values[:, :, class_index]

    class_importance = np.mean(
        np.abs(class_shap),
        axis=0
    )

    for feature, importance in zip(
        feature_names,
        class_importance
    ):

        summary_data.append({

            "Class": class_names.get(
                class_code,
                str(class_code)
            ),

            "Feature": feature,

            "Mean Absolute SHAP": importance

        })

summary_df = pd.DataFrame(summary_data)

summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "shap_class_comparison.csv"
    ),
    index=False
)


# ==========================================
# 15. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 55)

print("SHAP ANALYSIS COMPLETED SUCCESSFULLY!")

print("=" * 55)

print("\nGenerated Files:")

for filename in sorted(
    os.listdir(OUTPUT_DIR)
):

    print("-", filename)

print("\nOutput Directory:")

print(OUTPUT_DIR)

print("\nSHAP EXPLAINABILITY ANALYSIS FINISHED!")
