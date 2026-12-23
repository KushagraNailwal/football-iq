"""Build and save the leak-free engineered feature dataset (features.csv)."""

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from models.features_builder import (  # noqa: E402
    build_training_dataset,
    STATS_FEATURE_COLS,
    ODDS_FEATURE_COLS,
)

OUTPUT_PATH = os.path.join(BASE_DIR, "data", "processed", "features.csv")


def main():
    print("Building leak-free pre-match features...")
    features_df, _ = build_training_dataset()
    features_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print("\nFeature Engineering Completed!")
    print("Dataset saved at:", OUTPUT_PATH)
    print("Shape:", features_df.shape)
    print(f"Stats features: {len(STATS_FEATURE_COLS)}")
    print(f"Odds features:  {len(ODDS_FEATURE_COLS)}")
    print("Target distribution:")
    print(features_df["Target"].value_counts().to_string())


if __name__ == "__main__":
    main()
