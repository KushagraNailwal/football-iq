"""Sklearn-compatible Poisson + Dixon-Coles football match prediction model.

Fits two regularized Poisson GLMs (for Home Goals and Away Goals) on
standardized pre-match features, then derives calibrated 1X2 probabilities
(H, D, A) from the exact scoreline matrix P(i, j) with a Dixon-Coles low-score
correlation adjustment parameter `rho` tuned by negative log-likelihood.
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


LABELS = ["H", "D", "A"]


def scoreline_probs_from_lambdas(lam_h, lam_a, rho=-0.05, max_goals=9):
    """Compute exact (H, D, A) probabilities from expected goal rates."""
    n = len(lam_h)
    goals = np.arange(max_goals + 1)

    lam_h = np.clip(np.asarray(lam_h, dtype=float), 0.15, 5.5)
    lam_a = np.clip(np.asarray(lam_a, dtype=float), 0.15, 5.5)

    # Vectorized Poisson PMFs: shape (n, max_goals+1)
    pmf_h = poisson.pmf(goals[None, :], lam_h[:, None])
    pmf_a = poisson.pmf(goals[None, :], lam_a[:, None])

    # Normalize each row over [0..max_goals]
    pmf_h /= pmf_h.sum(axis=1, keepdims=True)
    pmf_a /= pmf_a.sum(axis=1, keepdims=True)

    # Joint matrix: shape (n, g, g)
    mat = pmf_h[:, :, None] * pmf_a[:, None, :]

    # Dixon-Coles tau correction for low-scoring outcomes (0-0, 1-0, 0-1, 1-1)
    if rho != 0.0:
        t00 = np.clip(1.0 - lam_h * lam_a * rho, 0.2, 2.0)
        t01 = np.clip(1.0 + lam_h * rho, 0.2, 2.0)
        t10 = np.clip(1.0 + lam_a * rho, 0.2, 2.0)
        t11 = np.clip(1.0 - rho, 0.2, 2.0)
        mat[:, 0, 0] *= t00
        mat[:, 0, 1] *= t01
        mat[:, 1, 0] *= t10
        mat[:, 1, 1] *= t11
        mat /= mat.sum(axis=(1, 2), keepdims=True)

    # Sum upper/lower/diagonal triangles
    idx_h, idx_a = np.triu_indices(max_goals + 1, k=1)
    p_a = mat[:, idx_h, idx_a].sum(axis=1)  # i < j => away win
    p_h = mat[:, idx_a, idx_h].sum(axis=1)  # i > j => home win
    p_d = np.diagonal(mat, axis1=1, axis2=2).sum(axis=1)

    probs = np.column_stack([p_h, p_d, p_a])
    probs = np.clip(probs, 1e-6, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


class PoissonMatchModel(BaseEstimator, ClassifierMixin):
    """Predicts (H, D, A) using regularized Poisson goal regressions + DC tau."""

    def __init__(self, alpha=1.0, max_goals=9, fit_rho=True):
        self.alpha = alpha
        self.max_goals = max_goals
        self.fit_rho = fit_rho

    def fit(self, X, y_ftr, y_home_goals=None, y_away_goals=None):
        if y_home_goals is None or y_away_goals is None:
            raise ValueError(
                "PoissonMatchModel.fit requires y_home_goals and y_away_goals."
            )

        y_hg = np.asarray(y_home_goals, dtype=float)
        y_ag = np.asarray(y_away_goals, dtype=float)
        y_ftr = np.asarray(y_ftr)

        self.home_pipe_ = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg", PoissonRegressor(alpha=self.alpha, max_iter=500)),
        ])
        self.away_pipe_ = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg", PoissonRegressor(alpha=self.alpha, max_iter=500)),
        ])

        self.home_pipe_.fit(X, y_hg)
        self.away_pipe_.fit(X, y_ag)

        self.classes_ = np.array(LABELS)

        lam_h = self.home_pipe_.predict(X)
        lam_a = self.away_pipe_.predict(X)

        if self.fit_rho:
            label_idx = np.array([LABELS.index(str(lbl)) for lbl in y_ftr])

            def nll(rho):
                p = scoreline_probs_from_lambdas(
                    lam_h, lam_a, rho=rho, max_goals=self.max_goals
                )
                return -float(np.mean(np.log(p[np.arange(len(label_idx)), label_idx])))

            res = minimize_scalar(nll, bounds=(-0.2, 0.2), method="bounded")
            self.rho_ = float(res.x)
        else:
            self.rho_ = 0.0

        return self

    def predict_expected_goals(self, X):
        lam_h = np.clip(self.home_pipe_.predict(X), 0.15, 5.5)
        lam_a = np.clip(self.away_pipe_.predict(X), 0.15, 5.5)
        return lam_h, lam_a

    def predict_proba(self, X):
        lam_h, lam_a = self.predict_expected_goals(X)
        return scoreline_probs_from_lambdas(
            lam_h, lam_a, rho=self.rho_, max_goals=self.max_goals
        )

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class WeightedEnsembleModel:
    """Simple weighted probability ensemble across diverse fitted models."""

    def __init__(self, models, weights, names=None, classes=LABELS):
        self.models = models
        weights = np.asarray(weights, dtype=float)
        self.weights = weights / weights.sum()
        self.names = names or [f"model_{i}" for i in range(len(models))]
        self.classes_ = np.array(classes)

    def _aligned_probs(self, model, X):
        probs = model.predict_proba(X)
        m_classes = list(model.classes_)
        order = [m_classes.index(c) for c in self.classes_]
        return probs[:, order]

    def predict_proba(self, X):
        total = np.zeros((len(X), len(self.classes_)), dtype=float)
        for m, w in zip(self.models, self.weights):
            if w > 0:
                total += w * self._aligned_probs(m, X)
        total = np.clip(total, 1e-6, 1.0)
        total /= total.sum(axis=1, keepdims=True)
        return total

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    def predict_expected_goals(self, X):
        """Return expected goals if any constituent model exposes them."""
        for m in self.models:
            if hasattr(m, "predict_expected_goals"):
                return m.predict_expected_goals(X)
        return None


class MarketBlendedModel:
    """Blends calibrated overround-removed 1X2 market odds with a stats model.

    Falls back gracefully to the stats model if odds columns are NaN.
    """

    def __init__(self, stats_model, w_stats=0.15, odds_cols=("OddsImpH", "OddsImpD", "OddsImpA")):
        self.stats_model = stats_model
        self.w_stats = float(w_stats)
        self.odds_cols = list(odds_cols)
        self.classes_ = np.array(LABELS)

    def _stats_input(self, X):
        """Pass only the columns the inner stats model was fitted on."""
        if hasattr(self.stats_model, "home_pipe_"):
            imp = self.stats_model.home_pipe_.named_steps.get("imputer")
            if imp is not None and hasattr(imp, "feature_names_in_"):
                return X[list(imp.feature_names_in_)]
        if hasattr(self.stats_model, "feature_names_in_"):
            return X[list(self.stats_model.feature_names_in_)]
        return X.drop(columns=self.odds_cols + ["OddsDiffHA", "OddsParity"], errors="ignore")

    def _stats_probs(self, X):
        X_stats = self._stats_input(X)
        probs = self.stats_model.predict_proba(X_stats)
        m_classes = list(self.stats_model.classes_)
        order = [m_classes.index(c) for c in self.classes_]
        out = np.clip(probs[:, order], 1e-6, 1.0)
        out /= out.sum(axis=1, keepdims=True)
        return out

    def predict_proba(self, X):
        ps = self._stats_probs(X)
        if not all(c in X.columns for c in self.odds_cols):
            return ps
        po = X[self.odds_cols].values.astype(float)
        valid = np.isfinite(po).all(axis=1)
        out = ps.copy()
        if valid.any():
            pv = np.clip(po[valid], 1e-6, 1.0)
            pv /= pv.sum(axis=1, keepdims=True)
            blended = self.w_stats * ps[valid] + (1.0 - self.w_stats) * pv
            blended = np.clip(blended, 1e-6, 1.0)
            blended /= blended.sum(axis=1, keepdims=True)
            out[valid] = blended
        return out

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    def predict_expected_goals(self, X):
        if hasattr(self.stats_model, "predict_expected_goals"):
            return self.stats_model.predict_expected_goals(self._stats_input(X))
        return None
