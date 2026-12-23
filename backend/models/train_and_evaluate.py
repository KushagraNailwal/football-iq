"""Football IQ v2 Training & Walk-Forward Evaluation Pipeline.

Evaluates all models strictly out-of-sample across 5 Premier League seasons
(2022-23 through 2026-27 = 1,610 future matches) using expanding-window
walk-forward validation:
  For each season S, train ONLY on seasons < S, predict season S.

Saves:
  - final_best_model.pkl   (Primary Stats-Only model: zero odds required)
  - final_odds_model.pkl   (Market + Poisson Blend: used when odds provided)
  - model_metrics.json     (Structured metrics for API / UI dashboard)
  - final_model_comparison.csv
  - final_confusion_matrix.png
  - final_model_report.txt
"""

import json
import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from models.features_builder import (  # noqa: E402
    build_training_dataset,
    ODDS_FEATURE_COLS,
    STATS_FEATURE_COLS,
)
from models.poisson_model import (  # noqa: E402
    LABELS,
    MarketBlendedModel,
    PoissonMatchModel,
    WeightedEnsembleModel,
)

warnings.filterwarnings("ignore")

MODEL_DIR = os.path.join(BASE_DIR, "models", "saved")
DATA_OUT = os.path.join(BASE_DIR, "data", "processed", "features.csv")
os.makedirs(MODEL_DIR, exist_ok=True)


def safe_log_loss(y_true, probs, labels=LABELS):
    """Exact multiclass log loss with explicit label order (no sort bug)."""
    p = np.asarray(probs, dtype=float)
    p = np.clip(p, 1e-6, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    y_idx = np.array([labels.index(str(y)) for y in y_true])
    return float(-np.mean(np.log(p[np.arange(len(y_idx)), y_idx])))


def multiclass_brier(y_true, probs, labels=LABELS):
    p = np.asarray(probs, dtype=float)
    p = np.clip(p, 1e-6, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    y_idx = np.array([labels.index(str(y)) for y in y_true])
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def aligned_proba(model, X, labels=LABELS):
    probs = model.predict_proba(X)
    m_classes = list(model.classes_)
    order = [m_classes.index(c) for c in labels]
    out = np.clip(probs[:, order], 1e-6, 1.0)
    out /= out.sum(axis=1, keepdims=True)
    return out


def compute_metrics(name, y_true, probs):
    preds = np.array([LABELS[i] for i in np.argmax(probs, axis=1)])
    return {
        "Model": name,
        "Accuracy": float(accuracy_score(y_true, preds)),
        "Log Loss": safe_log_loss(y_true, probs, labels=LABELS),
        "Brier Score": multiclass_brier(y_true, probs, labels=LABELS),
        "Macro F1": float(
            f1_score(y_true, preds, labels=LABELS, average="macro", zero_division=0)
        ),
        "Balanced Accuracy": float(balanced_accuracy_score(y_true, preds)),
        "Draw Recall": float(
            recall_score(y_true, preds, labels=["D"], average="macro", zero_division=0)
        ),
    }


def make_lr(C=0.05):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=C, max_iter=1500, random_state=42)),
    ])


def make_rf():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=400, max_depth=8, min_samples_leaf=8,
            min_samples_split=16, max_features="sqrt", random_state=42, n_jobs=-1,
        )),
    ])


def make_et():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", ExtraTreesClassifier(
            n_estimators=400, max_depth=10, min_samples_leaf=8,
            max_features="sqrt", random_state=42, n_jobs=-1,
        )),
    ])


def make_hgb():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", HistGradientBoostingClassifier(
            max_iter=150, max_depth=3, learning_rate=0.025,
            l2_regularization=12.0, min_samples_leaf=30,
            early_stopping=False, random_state=42,
        )),
    ])


def run_walk_forward(df):
    test_seasons = [s for s in sorted(df["Season"].unique()) if s >= "2022-23"]
    print(f"\nWalk-Forward Evaluation across {len(test_seasons)} seasons: {test_seasons}")

    # Collect out-of-sample probabilities per model across all test seasons
    oof_probs = {}
    oof_targets = []
    oof_seasons = []

    model_keys = [
        "Class Prior Baseline",
        "Elo-Only Baseline",
        "Logistic Regression",
        "Random Forest",
        "Extra Trees",
        "HistGradientBoosting",
        "Poisson (Dixon-Coles)",
        "Stats Ensemble (Poisson+LR+RF)",
        "Market Odds Baseline",
        "Market + Poisson Blend",
    ]
    for k in model_keys:
        oof_probs[k] = []

    for season in test_seasons:
        tr = df["Season"] < season
        te = df["Season"] == season

        X_tr = df.loc[tr, STATS_FEATURE_COLS]
        y_tr = df.loc[tr, "Target"].values
        hg_tr = df.loc[tr, "FTHG"].values
        ag_tr = df.loc[tr, "FTAG"].values

        X_te = df.loc[te, STATS_FEATURE_COLS]
        y_te = df.loc[te, "Target"].values

        oof_targets.append(y_te)
        oof_seasons.extend([season] * len(y_te))

        # 1. Class Prior
        pri = np.array([np.mean(y_tr == c) for c in LABELS])
        oof_probs["Class Prior Baseline"].append(np.tile(pri, (len(y_te), 1)))

        # 2. Elo-Only Baseline
        elo_m = make_lr(C=1.0)
        elo_m.fit(X_tr[["EloDiff", "AbsEloDiff"]], y_tr)
        oof_probs["Elo-Only Baseline"].append(
            aligned_proba(elo_m, X_te[["EloDiff", "AbsEloDiff"]])
        )

        # 3. Logistic Regression (regularized)
        lr_m = make_lr(C=0.02)
        lr_m.fit(X_tr, y_tr)
        p_lr = aligned_proba(lr_m, X_te)
        oof_probs["Logistic Regression"].append(p_lr)

        # 4. Random Forest
        rf_m = make_rf()
        rf_m.fit(X_tr, y_tr)
        p_rf = aligned_proba(rf_m, X_te)
        oof_probs["Random Forest"].append(p_rf)

        # 5. Extra Trees
        et_m = make_et()
        et_m.fit(X_tr, y_tr)
        oof_probs["Extra Trees"].append(aligned_proba(et_m, X_te))

        # 6. HistGradientBoosting
        hgb_m = make_hgb()
        hgb_m.fit(X_tr, y_tr)
        oof_probs["HistGradientBoosting"].append(aligned_proba(hgb_m, X_te))

        # 7. Poisson (Dixon-Coles) — alpha=2.0 regularized GLM
        pois_m = PoissonMatchModel(alpha=2.0)
        pois_m.fit(X_tr, y_tr, hg_tr, ag_tr)
        p_pois = aligned_proba(pois_m, X_te)
        oof_probs["Poisson (Dixon-Coles)"].append(p_pois)

        # 8. Simple fixed-weight diverse Stats Ensemble
        p_ens = 0.65 * p_pois + 0.20 * p_lr + 0.15 * p_rf
        oof_probs["Stats Ensemble (Poisson+LR+RF)"].append(p_ens)

        # 9. Market Odds Baseline (pre-closing consensus Avg/PS/B365)
        p_mkt = df.loc[te, ["OddsImpH", "OddsImpD", "OddsImpA"]].values.astype(float)
        oof_probs["Market Odds Baseline"].append(p_mkt)

        # 10. Market + Poisson Blend (10% Poisson stats + 90% Market Odds)
        p_blend = 0.10 * p_pois + 0.90 * p_mkt
        oof_probs["Market + Poisson Blend"].append(p_blend)

        print(
            f"  Season {season} ({len(y_te):3d} matches) | "
            f"Poisson Acc={accuracy_score(y_te, [LABELS[i] for i in np.argmax(p_pois, axis=1)]):.3f} "
            f"LL={safe_log_loss(y_te, p_pois):.4f} | "
            f"Market Acc={accuracy_score(y_te, [LABELS[i] for i in np.argmax(p_mkt, axis=1)]):.3f} "
            f"LL={safe_log_loss(y_te, p_mkt):.4f}"
        )

    y_all = np.concatenate(oof_targets)
    rows = []
    for k in model_keys:
        p_all = np.vstack(oof_probs[k])
        rows.append(compute_metrics(k, y_all, p_all))

    results_df = pd.DataFrame(rows).sort_values(
        by=["Log Loss", "Accuracy"], ascending=[True, False]
    ).reset_index(drop=True)

    print("\n" + "=" * 78)
    print(f"WALK-FORWARD BENCHMARK ({len(y_all)} out-of-sample matches across {len(test_seasons)} seasons)")
    print("=" * 78)
    print(results_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    return results_df, y_all, {k: np.vstack(v) for k, v in oof_probs.items()}, test_seasons


def save_confusion_matrix(y_true, probs, title, path):
    preds = np.array([LABELS[i] for i in np.argmax(probs, axis=1)])
    cm = confusion_matrix(y_true, preds, labels=LABELS)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Home Win", "Draw", "Away Win"],
    )
    fig, ax = plt.subplots(figsize=(7, 5.5))
    disp.plot(cmap="Blues", ax=ax, colorbar=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def main():
    print("Building leak-free pre-match features from matches.csv...")
    df, _ = build_training_dataset()
    df.to_csv(DATA_OUT, index=False, encoding="utf-8")

    # 1) Rigorous 5-season walk-forward validation
    results_df, y_all, oof_map, test_seasons = run_walk_forward(df)

    # Pick best stats-only model by walk-forward Log Loss
    stats_candidates = [
        "Poisson (Dixon-Coles)",
        "Stats Ensemble (Poisson+LR+RF)",
        "Logistic Regression",
        "Random Forest",
        "Extra Trees",
        "HistGradientBoosting",
    ]
    sub_df = results_df[results_df["Model"].isin(stats_candidates)]
    best_stats_name = sub_df.iloc[0]["Model"]
    best_stats_metrics = sub_df.iloc[0].to_dict()
    print(f"\nBEST STATS-ONLY MODEL: {best_stats_name} "
          f"(Acc={best_stats_metrics['Accuracy']:.4f}, LL={best_stats_metrics['Log Loss']:.4f})")

    # 2) Refit deployment models on ALL 2,370 matches so live predictions use the latest data!
    X_full = df[STATS_FEATURE_COLS]
    y_full = df["Target"].values
    hg_full = df["FTHG"].values
    ag_full = df["FTAG"].values

    print("\nRefitting deployment models on all", len(df), "matches...")
    pois_full = PoissonMatchModel(alpha=2.0).fit(X_full, y_full, hg_full, ag_full)

    if best_stats_name == "Stats Ensemble (Poisson+LR+RF)":
        lr_full = make_lr(C=0.02).fit(X_full, y_full)
        rf_full = make_rf().fit(X_full, y_full)
        stats_model = WeightedEnsembleModel(
            models=[pois_full, lr_full, rf_full],
            weights=[0.65, 0.20, 0.15],
            names=["Poisson (Dixon-Coles)", "Logistic Regression", "Random Forest"],
            classes=LABELS,
        )
    elif best_stats_name == "Poisson (Dixon-Coles)":
        stats_model = pois_full
    elif best_stats_name == "Logistic Regression":
        stats_model = make_lr(C=0.02).fit(X_full, y_full)
    elif best_stats_name == "Random Forest":
        stats_model = make_rf().fit(X_full, y_full)
    elif best_stats_name == "Extra Trees":
        stats_model = make_et().fit(X_full, y_full)
    else:
        stats_model = make_hgb().fit(X_full, y_full)

    # Odds-enhanced model blends real user-supplied odds with full Dixon-Coles Poisson
    odds_model = MarketBlendedModel(stats_model=pois_full, w_stats=0.10)
    odds_row = results_df[results_df["Model"] == "Market + Poisson Blend"].iloc[0].to_dict()

    stats_artifact = {
        "model": stats_model,
        "model_name": best_stats_name,
        "mode": "stats_only",
        "feature_cols": list(STATS_FEATURE_COLS),
        "classes": LABELS,
        "prediction_type": "predict",
        "metrics": best_stats_metrics,
        "trained_rows": int(len(df)),
        "eval_rows": int(len(y_all)),
        "eval_seasons": test_seasons,
    }
    odds_artifact = {
        "model": odds_model,
        "model_name": "Market + Poisson Blend",
        "mode": "odds_enhanced",
        "feature_cols": list(STATS_FEATURE_COLS) + list(ODDS_FEATURE_COLS),
        "classes": LABELS,
        "prediction_type": "predict",
        "metrics": odds_row,
        "trained_rows": int(len(df)),
        "eval_rows": int(len(y_all)),
        "eval_seasons": test_seasons,
    }

    joblib.dump(stats_artifact, os.path.join(MODEL_DIR, "final_best_model.pkl"))
    joblib.dump(odds_artifact, os.path.join(MODEL_DIR, "final_odds_model.pkl"))
    results_df.to_csv(os.path.join(MODEL_DIR, "final_model_comparison.csv"), index=False)

    # Save confusion matrix for the winning stats-only model
    save_confusion_matrix(
        y_all,
        oof_map[best_stats_name],
        f"Walk-Forward Confusion Matrix - {best_stats_name}",
        os.path.join(MODEL_DIR, "final_confusion_matrix.png"),
    )

    # Save structured JSON metrics for API & UI
    metrics_payload = {
        "total_matches": int(len(df)),
        "seasons": sorted(df["Season"].dropna().unique().tolist()),
        "date_range": [str(df["Date"].min()), str(df["Date"].max())],
        "eval_protocol": f"Expanding walk-forward ({len(y_all)} matches across {len(test_seasons)} seasons)",
        "previous_model": {
            "name": "Legacy Random Forest (imputed odds)",
            "accuracy": 0.5420,
            "macro_f1": 0.4625,
            "log_loss": 1.3146,
            "draw_recall": 0.1031,
            "test_rows": 417,
        },
        "stats_only": {
            "model_name": best_stats_name,
            "feature_count": len(STATS_FEATURE_COLS),
            "metrics": best_stats_metrics,
            "test_rows": int(len(y_all)),
            "test_seasons": test_seasons,
        },
        "odds_enhanced": {
            "model_name": "Market + Poisson Blend",
            "feature_count": len(STATS_FEATURE_COLS) + len(ODDS_FEATURE_COLS),
            "metrics": odds_row,
            "test_rows": int(len(y_all)),
            "test_seasons": test_seasons,
        },
        "walk_forward_summary": results_df.to_dict(orient="records"),
    }

    with open(os.path.join(MODEL_DIR, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    best_preds = np.array([LABELS[i] for i in np.argmax(oof_map[best_stats_name], axis=1)])
    with open(os.path.join(MODEL_DIR, "final_model_report.txt"), "w", encoding="utf-8") as f:
        f.write("FOOTBALL IQ v2 - WALK-FORWARD MODEL REPORT\n")
        f.write("=" * 64 + "\n\n")
        f.write(f"Dataset: {len(df)} matches ({df['Date'].min()} to {df['Date'].max()})\n")
        f.write(f"Evaluation: {len(y_all)} out-of-sample matches ({', '.join(test_seasons)})\n")
        f.write(f"Primary Stats-Only Model: {best_stats_name}\n")
        f.write(f"Optional Odds-Enhanced Model: Market + Poisson Blend (10% stats / 90% market)\n\n")
        f.write(results_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        f.write("\n\nCLASSIFICATION REPORT (Stats-Only, Walk-Forward)\n")
        f.write(classification_report(
            y_all, best_preds, labels=LABELS,
            target_names=["Home Win", "Draw", "Away Win"], zero_division=0,
        ))

    print("\nSaved v2 model artifacts to:", MODEL_DIR)


if __name__ == "__main__":
    main()
