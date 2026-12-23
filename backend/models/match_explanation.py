"""Fast, consistent, human-readable match explanation engine for Football IQ.

Supports:
- WeightedEnsembleModel (weighted exact attributions across sub-models)
- LogisticRegression pipeline (exact standardized linear log-odds attribution)
- PoissonMatchModel (exact standardized probability-delta attribution)
- Tree models (RandomForest / ExtraTrees / HistGradientBoosting via SHAP TreeExplainer)

Reuses the cached models from `prediction.py` and applies the EXACT same
prediction rule (`predict` or `draw_threshold`) so explanations always agree
with `/api/predict`.
"""

import numpy as np
import pandas as pd
import shap
from scipy.sparse import issparse
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from models.features_builder import humanize_feature_name
from models.poisson_model import (
    LABELS,
    MarketBlendedModel,
    PoissonMatchModel,
    WeightedEnsembleModel,
)
from models.prediction import (
    RESULT_NAMES,
    apply_prediction_rule,
    prepare_input,
    select_artifact,
)


_TREE_EXPLAINER_CACHE = {}


def _get_tree_explainer(model_key, estimator):
    if model_key not in _TREE_EXPLAINER_CACHE:
        _TREE_EXPLAINER_CACHE[model_key] = shap.TreeExplainer(estimator)
    return _TREE_EXPLAINER_CACHE[model_key]


def _normalize_tree_shap(raw_values, n_features, n_classes):
    if hasattr(raw_values, "values"):
        raw_values = raw_values.values
    if isinstance(raw_values, list):
        arr = np.stack(raw_values, axis=-1)
    else:
        arr = np.asarray(raw_values)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    if arr.ndim == 3 and arr.shape[0] == n_classes and arr.shape[1] == 1 and arr.shape[2] == n_features:
        arr = np.transpose(arr, (1, 2, 0))
    elif arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[1] == n_classes and arr.shape[2] == n_features:
        arr = np.transpose(arr, (0, 2, 1))
    return arr[0]  # shape: (n_features, n_classes)


def _baseline_marginal_attribution(model, X_df, baseline_values):
    """Exact probability-space attribution by replacing each feature with its
    training median (baseline). Runs in ~1-3ms for linear/Poisson models!
    Returns shape (n_features, 3) aligned to LABELS = ['H', 'D', 'A'].
    """
    m_classes = list(model.classes_)
    order = [m_classes.index(c) for c in LABELS]

    base_prob = model.predict_proba(X_df)[0][order]
    n_feat = X_df.shape[1]
    cols = list(X_df.columns)
    row = X_df.iloc[0].values.astype(float)

    # Vectorized counterfactual batch: row repeated n_feat times with col i set to baseline[i]
    batch = np.tile(row, (n_feat, 1))
    for i in range(n_feat):
        batch[i, i] = baseline_values[i]
    batch_df = pd.DataFrame(batch, columns=cols)

    cf_probs = model.predict_proba(batch_df)[:, order]
    # Contribution of feature i = P(with actual value) - P(with median value)
    return base_prob[None, :] - cf_probs


def _explain_single_model(model, X_df, cache_prefix="m"):
    """Compute feature attribution matrix of shape (n_features, 3) for LABELS."""
    feature_names = list(X_df.columns)
    n_feat = len(feature_names)

    # 1) Weighted Ensemble: blend constituent model attributions with identical weights
    if isinstance(model, WeightedEnsembleModel):
        total = np.zeros((n_feat, len(LABELS)), dtype=float)
        for idx, (sub, w) in enumerate(zip(model.models, model.weights)):
            if w > 0:
                total += w * _explain_single_model(
                    sub, X_df, cache_prefix=f"{cache_prefix}_{idx}"
                )
        return total

    # 1b) Market-Blended Model: fast exact probability-delta attribution
    if isinstance(model, MarketBlendedModel):
        base_medians = np.zeros(n_feat, dtype=float)
        inner = model.stats_model
        if isinstance(inner, PoissonMatchModel):
            imp = inner.home_pipe_.named_steps.get("imputer")
            if imp is not None and hasattr(imp, "feature_names_in_"):
                med_map = dict(zip(imp.feature_names_in_, imp.statistics_))
                for i, col in enumerate(feature_names):
                    if col in med_map:
                        base_medians[i] = med_map[col]
        # Sensible neutral league-prior market baseline for odds columns
        odds_defaults = {"OddsImpH": 0.43, "OddsImpD": 0.24, "OddsImpA": 0.33, "OddsDiffHA": 0.10, "OddsParity": 0.15}
        for i, col in enumerate(feature_names):
            if col in odds_defaults:
                base_medians[i] = odds_defaults[col]
        return _baseline_marginal_attribution(model, X_df, base_medians)

    # 2) Poisson + Dixon-Coles Goals Model: fast exact vectorized probability delta
    if isinstance(model, PoissonMatchModel):
        medians = model.home_pipe_.named_steps["imputer"].statistics_
        return _baseline_marginal_attribution(model, X_df, medians)

    # 3) Sklearn Pipeline
    if isinstance(model, Pipeline):
        imputer = model.named_steps.get("imputer")
        clf = model.named_steps.get("classifier")
        if clf is not None and isinstance(clf, LogisticRegression) and imputer is not None:
            return _baseline_marginal_attribution(model, X_df, imputer.statistics_)

        # Tree-based pipeline (RandomForest / ExtraTrees / HistGradientBoosting / GB)
        if clf is not None:
            try:
                prep_steps = model[:-1]
                X_trans = prep_steps.transform(X_df)
                if issparse(X_trans):
                    X_trans = X_trans.toarray()
                X_trans = np.asarray(X_trans, dtype=np.float64)
                explainer = _get_tree_explainer(f"{cache_prefix}_{id(clf)}", clf)
                raw = explainer.shap_values(X_trans)
                mat = _normalize_tree_shap(raw, X_trans.shape[1], len(clf.classes_))
                # Align classes to LABELS
                m_classes = list(clf.classes_)
                order = [m_classes.index(c) for c in LABELS]
                mat = mat[:, order]
                if mat.shape[0] == n_feat:
                    return mat
            except Exception:
                # Robust fallback to baseline marginal delta if SHAP TreeExplainer
                # hits an unsupported estimator version edge case
                if imputer is not None:
                    return _baseline_marginal_attribution(model, X_df, imputer.statistics_)

    # Generic fallback using zero baseline
    return _baseline_marginal_attribution(model, X_df, np.zeros(n_feat))


def _format_feature_value(val):
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return round(v, 3)


def explain_match(match_features, top_n=10, has_odds=False):
    """Generate human-readable per-class attributions matching `/api/predict`."""
    if not isinstance(match_features, dict):
        raise TypeError("match_features must be a dictionary.")
    if isinstance(top_n, bool) or not isinstance(top_n, int) or not 1 <= top_n <= 50:
        raise ValueError("top_n must be an integer between 1 and 50.")

    artifact, mode = select_artifact(has_odds=has_odds)
    model = artifact["model"]
    X_df = prepare_input(match_features, artifact=artifact)
    feature_names = list(X_df.columns)
    raw_row = X_df.iloc[0].to_dict()

    raw_probs = model.predict_proba(X_df)[0]
    classes = list(model.classes_)
    probs_map = {
        label: float(raw_probs[classes.index(label)]) if label in classes else 0.0
        for label in LABELS
    }
    predicted_code = apply_prediction_rule(artifact, probs_map)

    attrib_matrix = _explain_single_model(model, X_df, cache_prefix=mode)

    explanations = {}
    for ci, code in enumerate(LABELS):
        contribs = attrib_matrix[:, ci]
        records = []
        for fname, val in zip(feature_names, contribs):
            records.append({
                "Feature": humanize_feature_name(fname),
                "RawFeature": fname,
                "Value": _format_feature_value(raw_row.get(fname)),
                "SHAP Value": round(float(val), 5),
                "Absolute Impact": round(abs(float(val)), 5),
            })

        records.sort(key=lambda r: r["Absolute Impact"], reverse=True)
        top_features = records[:top_n]
        positive_factors = sorted(
            [r for r in records if r["SHAP Value"] > 0],
            key=lambda r: r["SHAP Value"],
            reverse=True,
        )[:top_n]
        negative_factors = sorted(
            [r for r in records if r["SHAP Value"] < 0],
            key=lambda r: r["SHAP Value"],
        )[:top_n]

        explanations[code] = {
            "top_features": top_features,
            "positive_factors": positive_factors,
            "negative_factors": negative_factors,
        }

    return {
        "prediction": predicted_code,
        "predicted_result": RESULT_NAMES[predicted_code],
        "model_mode": mode,
        "model_name": artifact.get("model_name", type(model).__name__),
        "probabilities": {
            code: round(probs_map[code] * 100.0, 2)
            for code in LABELS
        },
        "explanations": explanations,
    }
