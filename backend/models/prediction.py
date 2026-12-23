"""Cached, leak-free match prediction engine for Football IQ.

Loads the trained model artifacts and replays historical matches ONCE at
startup (or on explicit `reload_state()`), making `/api/predict` and
`/api/teams` orders of magnitude faster.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd

from models.features_builder import (
    MATCHES_PATH,
    LABELS,
    STATS_FEATURE_COLS,
    ODDS_FEATURE_COLS,
    build_live_tracker,
    odds_to_implied_probs,
)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models", "saved")
STATS_MODEL_PATH = os.path.join(MODEL_DIR, "final_best_model.pkl")
ODDS_MODEL_PATH = os.path.join(MODEL_DIR, "final_odds_model.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.json")
THRESHOLD_PATH = os.path.join(MODEL_DIR, "final_draw_threshold.json")

RESULT_NAMES = {
    "H": "Home Win",
    "D": "Draw",
    "A": "Away Win",
}


class _EngineState:
    def __init__(self):
        self.loaded = False
        self.stats_artifact = None
        self.odds_artifact = None
        self.tracker = None
        self.matches_df = None
        self.teams = []
        self.team_lookup = {}
        self.latest_season = None
        self.metrics_info = None


_STATE = _EngineState()


def _load_artifact(path):
    if not os.path.exists(path):
        return None
    obj = joblib.load(path)
    if isinstance(obj, dict) and "model" in obj:
        return obj
    return {
        "model": obj,
        "model_name": type(obj).__name__,
        "prediction_type": "predict",
        "classes": LABELS,
    }


def ensure_loaded(force=False):
    """Lazily initialize cached models, historical tracker, and team lookup."""
    if _STATE.loaded and not force:
        return _STATE

    stats_art = _load_artifact(STATS_MODEL_PATH)
    if stats_art is None:
        raise FileNotFoundError(
            f"Primary model artifact not found: {STATS_MODEL_PATH}"
        )

    odds_art = _load_artifact(ODDS_MODEL_PATH)
    tracker, df = build_live_tracker(None)

    teams = sorted(
        set(df["HomeTeam"].dropna()) | set(df["AwayTeam"].dropna())
    )
    team_lookup = {t.lower(): t for t in teams}

    latest_season = None
    if "Season" in df.columns and not df["Season"].dropna().empty:
        latest_season = str(df["Season"].dropna().iloc[-1])

    metrics_info = None
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics_info = json.load(f)

    _STATE.stats_artifact = stats_art
    _STATE.odds_artifact = odds_art
    _STATE.tracker = tracker
    _STATE.matches_df = df
    _STATE.teams = teams
    _STATE.team_lookup = team_lookup
    _STATE.latest_season = latest_season
    _STATE.metrics_info = metrics_info
    _STATE.loaded = True
    return _STATE


def reload_state():
    """Force-reload models and historical matches from disk."""
    return ensure_loaded(force=True)


def get_teams():
    return list(ensure_loaded().teams)


def load_matches():
    """Return cached chronological matches DataFrame."""
    return ensure_loaded().matches_df


def get_model_info():
    state = ensure_loaded()
    return {
        "total_teams": len(state.teams),
        "total_matches": int(len(state.matches_df)),
        "latest_season": state.latest_season,
        "date_range": [
            str(state.matches_df["Date"].min()),
            str(state.matches_df["Date"].max()),
        ],
        "stats_model_name": state.stats_artifact.get("model_name"),
        "odds_model_available": state.odds_artifact is not None,
        "odds_model_name": (
            state.odds_artifact.get("model_name")
            if state.odds_artifact
            else None
        ),
        "metrics": state.metrics_info,
    }


def resolve_team_names(home_team, away_team):
    """Validate and canonicalize (home_team, away_team) names.

    Raises ValueError for invalid format/duplicates, LookupError for unknown team.
    """
    if not isinstance(home_team, str) or not isinstance(away_team, str):
        raise ValueError("Team names must be strings.")

    home_clean = home_team.strip()
    away_clean = away_team.strip()

    if not home_clean or not away_clean:
        raise ValueError("Team names cannot be empty.")

    if home_clean.lower() == away_clean.lower():
        raise ValueError("Home and away teams must be different.")

    state = ensure_loaded()
    if home_clean.lower() not in state.team_lookup:
        raise LookupError(f"Unknown home team: {home_clean}")
    if away_clean.lower() not in state.team_lookup:
        raise LookupError(f"Unknown away team: {away_clean}")

    return (
        state.team_lookup[home_clean.lower()],
        state.team_lookup[away_clean.lower()],
    )


def parse_optional_odds(odds):
    """Validate optional 1X2 decimal odds dict (`{home, draw, away}`).

    Returns None when omitted/empty, or validated dict when all three given.
    """
    if odds is None or odds == {}:
        return None
    if not isinstance(odds, dict):
        raise ValueError("Odds must be provided as a JSON object.")

    keys_present = [k for k in ("home", "draw", "away") if odds.get(k) not in (None, "")]
    if not keys_present:
        return None
    if len(keys_present) != 3:
        raise ValueError(
            "Provide all three decimal odds (home, draw, away) or leave them empty."
        )

    parsed = {}
    for k in ("home", "draw", "away"):
        try:
            val = float(odds[k])
        except (TypeError, ValueError):
            raise ValueError(f"Invalid decimal odds for '{k}'.")
        if not np.isfinite(val) or val <= 1.0 or val > 100.0:
            raise ValueError(
                f"Decimal odds for '{k}' must be between 1.01 and 100.0."
            )
        parsed[k] = val

    if odds_to_implied_probs(parsed["home"], parsed["draw"], parsed["away"]) is None:
        raise ValueError("Unable to parse valid 1X2 odds.")
    return parsed


def select_artifact(has_odds):
    """Pick stats-only or odds-enhanced artifact cleanly."""
    state = ensure_loaded()
    if has_odds and state.odds_artifact is not None:
        return state.odds_artifact, "odds_enhanced"
    return state.stats_artifact, "stats_only"


def apply_prediction_rule(artifact, probabilities):
    """Apply saved prediction rule (`predict` or `draw_threshold`) consistently."""
    pred_type = artifact.get("prediction_type", "predict")
    if pred_type == "draw_threshold":
        threshold = artifact.get("draw_threshold")
        if threshold is None and os.path.exists(THRESHOLD_PATH):
            with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
                threshold = json.load(f).get("draw_threshold")
        if threshold is None:
            raise ValueError("Draw threshold not found.")
        if probabilities["D"] >= threshold:
            return "D"
        return "H" if probabilities["H"] >= probabilities["A"] else "A"

    return max(LABELS, key=lambda k: probabilities[k])


def build_match_features(home_team, away_team, season=None, odds=None):
    """Build strictly pre-match features using the cached live tracker."""
    home_canon, away_canon = resolve_team_names(home_team, away_team)
    parsed_odds = parse_optional_odds(odds)
    state = ensure_loaded()
    use_season = season or state.latest_season
    return state.tracker.build_features(
        home=home_canon,
        away=away_canon,
        kickoff=None,
        season=use_season,
        odds=parsed_odds,
    )


def prepare_input(features, artifact=None):
    """Align input feature dictionary/DataFrame to artifact's expected columns."""
    if artifact is None:
        artifact = ensure_loaded().stats_artifact

    expected_cols = artifact.get("feature_cols")
    if expected_cols is None:
        model = artifact["model"]
        if hasattr(model, "named_steps") and "preprocessor" in model.named_steps:
            expected_cols = list(model.named_steps["preprocessor"].feature_names_in_)
        elif hasattr(model, "feature_names_in_"):
            expected_cols = list(model.feature_names_in_)
        else:
            expected_cols = list(STATS_FEATURE_COLS)

    if isinstance(features, dict):
        df = pd.DataFrame([features])
    elif isinstance(features, pd.DataFrame):
        df = features.copy()
    else:
        raise ValueError("Features must be a dictionary or DataFrame.")

    df = df.reindex(columns=expected_cols).copy()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def predict_match(home_team, away_team, season=None, odds=None):
    """Generate match prediction, probabilities, expected goals, and form context."""
    home_canon, away_canon = resolve_team_names(home_team, away_team)
    parsed_odds = parse_optional_odds(odds)
    state = ensure_loaded()

    artifact, mode = select_artifact(has_odds=parsed_odds is not None)
    model = artifact["model"]

    features = state.tracker.build_features(
        home=home_canon,
        away=away_canon,
        kickoff=None,
        season=season or state.latest_season,
        odds=parsed_odds,
    )
    X = prepare_input(features, artifact=artifact)

    raw_probs = model.predict_proba(X)[0]
    classes = list(model.classes_)
    probabilities = {
        label: float(raw_probs[classes.index(label)]) if label in classes else 0.0
        for label in LABELS
    }

    predicted_code = apply_prediction_rule(artifact, probabilities)

    expected_goals = None
    if hasattr(model, "predict_expected_goals"):
        eg = model.predict_expected_goals(X)
        if eg is not None:
            expected_goals = {
                "home": round(float(eg[0][0]), 2),
                "away": round(float(eg[1][0]), 2),
            }
    else:
        # Fallback to pre-match smoothed Poisson attack/defense expected goals
        expected_goals = {
            "home": round(float(features["ExpHomeGoals"]), 2),
            "away": round(float(features["ExpAwayGoals"]), 2),
        }

    context = state.tracker.get_matchup_context(home_canon, away_canon)

    return {
        "home_team": home_canon,
        "away_team": away_canon,
        "prediction": predicted_code,
        "predicted_result": RESULT_NAMES[predicted_code],
        "probabilities": {
            RESULT_NAMES[k]: round(v * 100.0, 2)
            for k, v in probabilities.items()
        },
        "expected_goals": expected_goals,
        "prediction_type": artifact.get("prediction_type", "predict"),
        "model_mode": mode,
        "model_name": artifact.get("model_name", type(model).__name__),
        "context": context,
    }


def get_team_summary(team_name):
    """Return recent form, Elo, and season summary for a single team."""
    state = ensure_loaded()
    if not isinstance(team_name, str) or team_name.strip().lower() not in state.team_lookup:
        raise LookupError(f"Unknown team: {team_name}")
    canon = state.team_lookup[team_name.strip().lower()]
    # Use dummy opponent to reuse context formatter cleanly
    other = next(t for t in state.teams if t != canon)
    return state.tracker.get_matchup_context(canon, other)["home"]


def get_standings_snapshot():
    """Return current Elo power rankings & latest-season stats for all teams."""
    state = ensure_loaded()
    df = state.matches_df
    latest = state.latest_season
    season_df = df[df["Season"] == latest] if latest else df
    active_teams = sorted(
        set(season_df["HomeTeam"].dropna()) | set(season_df["AwayTeam"].dropna())
    )
    rows = []
    for team in active_teams:
        info = get_team_summary(team)
        rows.append(info)
    rows.sort(key=lambda r: (r["elo"], r["season_points"]), reverse=True)
    return {
        "season": latest,
        "teams": rows,
    }
