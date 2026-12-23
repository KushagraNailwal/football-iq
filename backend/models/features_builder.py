"""Shared, strictly leak-free pre-match feature builder for Football IQ.

Used identically by:
- Training & evaluation (`feature_engineering.py`, `train_and_evaluate.py`)
- Real-time inference (`prediction.py`)
- SHAP explanation (`match_explanation.py`)
- UI team form / H2H summaries (`/api/predict`, `/api/team/<name>`)

All features for a match at kickoff `t` are computed strictly from matches
that kicked off before `t`. Same-timestamp matches never leak into each other.
"""

from collections import defaultdict, deque
import math
import os
import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATCHES_PATH = os.path.join(BASE_DIR, "data", "processed", "matches.csv")

LABELS = ["H", "D", "A"]

# Elo hyperparameters (standard football settings)
ELO_INITIAL = 1500.0
ELO_NEW_TEAM = 1425.0  # Newly promoted sides start slightly below average
ELO_K = 24.0
ELO_HOME_ADV = 65.0
ELO_SEASON_REVERSION = 0.25  # Pull 25% toward league mean each new season

# Bayesian shrinkage strength for attack/defense ratios (pseudo-matches)
PRIOR_GAMES = 8.0


# Human-readable labels for SHAP & UI display
FEATURE_LABELS = {
    "EloHome": "Home Elo Rating",
    "EloAway": "Away Elo Rating",
    "EloDiff": "Elo Rating Gap (Home - Away)",
    "AbsEloDiff": "Strength Parity (|Elo Gap|)",
    "EloExpectedHome": "Elo Win Expectancy (Home)",
    "ExpHomeGoals": "Expected Home Goals (Poisson)",
    "ExpAwayGoals": "Expected Away Goals (Poisson)",
    "ExpGoalDiff": "Expected Goal Margin",
    "ExpTotalGoals": "Expected Total Goals",
    "HomeAttackRating": "Home Attack Strength",
    "HomeDefenseRating": "Home Defense Weakness",
    "AwayAttackRating": "Away Attack Strength",
    "AwayDefenseRating": "Away Defense Weakness",
    "HomeAvgPoints5": "Home PPG (Last 5)",
    "AwayAvgPoints5": "Away PPG (Last 5)",
    "FormPPGDiff5": "Form PPG Edge (Last 5)",
    "HomeAvgPoints10": "Home PPG (Last 10)",
    "AwayAvgPoints10": "Away PPG (Last 10)",
    "FormPPGDiff10": "Form PPG Edge (Last 10)",
    "HomeAvgGoalsScored5": "Home Goals Scored/G (Last 5)",
    "HomeAvgGoalsConceded5": "Home Goals Conceded/G (Last 5)",
    "AwayAvgGoalsScored5": "Away Goals Scored/G (Last 5)",
    "AwayAvgGoalsConceded5": "Away Goals Conceded/G (Last 5)",
    "HomeAvgGD5": "Home Goal Diff/G (Last 5)",
    "AwayAvgGD5": "Away Goal Diff/G (Last 5)",
    "FormGDDiff5": "Goal Diff Edge (Last 5)",
    "HomeAvgGD10": "Home Goal Diff/G (Last 10)",
    "AwayAvgGD10": "Away Goal Diff/G (Last 10)",
    "FormGDDiff10": "Goal Diff Edge (Last 10)",
    "HomeWinRate5": "Home Win Rate (Last 5)",
    "AwayWinRate5": "Away Win Rate (Last 5)",
    "HomeDrawRate10": "Home Draw Rate (Last 10)",
    "AwayDrawRate10": "Away Draw Rate (Last 10)",
    "HomeAvgSoT5": "Home Shots on Target/G (Last 5)",
    "AwayAvgSoT5": "Away Shots on Target/G (Last 5)",
    "HomeAvgSoTConceded5": "Home SoT Conceded/G (Last 5)",
    "AwayAvgSoTConceded5": "Away SoT Conceded/G (Last 5)",
    "SoTDiff5": "SoT Margin Edge (Last 5)",
    "HomeAvgSoTDiff10": "Home SoT Diff/G (Last 10)",
    "AwayAvgSoTDiff10": "Away SoT Diff/G (Last 10)",
    "SoTDiff10": "SoT Margin Edge (Last 10)",
    "HomeAvgShotDiff5": "Home Shot Diff/G (Last 5)",
    "AwayAvgShotDiff5": "Away Shot Diff/G (Last 5)",
    "ShotDiff5": "Shot Margin Edge (Last 5)",
    "HomeAvgCornerDiff5": "Home Corner Diff/G (Last 5)",
    "AwayAvgCornerDiff5": "Away Corner Diff/G (Last 5)",
    "HomeEMAPoints": "Home Momentum (EMA Points)",
    "AwayEMAPoints": "Away Momentum (EMA Points)",
    "EMAPointsDiff": "Momentum Edge (EMA Points)",
    "HomeEMAGD": "Home Momentum (EMA Goal Diff)",
    "AwayEMAGD": "Away Momentum (EMA Goal Diff)",
    "EMAGDDiff": "Momentum Edge (EMA Goal Diff)",
    "HomeVenueAvgPoints5": "Home PPG at Home (Last 5)",
    "AwayVenueAvgPoints5": "Away PPG Away (Last 5)",
    "VenuePPGDiff5": "Venue Form Edge (Last 5)",
    "HomeVenueAvgGD5": "Home Goal Diff at Home (Last 5)",
    "AwayVenueAvgGD5": "Away Goal Diff Away (Last 5)",
    "VenueGDDiff5": "Venue Goal Diff Edge (Last 5)",
    "HomeVenueAvgGoalsScored5": "Home Goals/G at Home (Last 5)",
    "AwayVenueAvgGoalsScored5": "Away Goals/G Away (Last 5)",
    "HomeVenueAvgGoalsConceded5": "Home Conceded/G at Home (Last 5)",
    "AwayVenueAvgGoalsConceded5": "Away Conceded/G Away (Last 5)",
    "HomeSeasonPPG": "Home Season PPG",
    "AwaySeasonPPG": "Away Season PPG",
    "SeasonPPGDiff": "Season PPG Edge",
    "HomeSeasonGD": "Home Season Goal Diff/G",
    "AwaySeasonGD": "Away Season Goal Diff/G",
    "SeasonGDDiff": "Season Goal Diff Edge",
    "HomeSeasonGames": "Home Season Matches",
    "AwaySeasonGames": "Away Season Matches",
    "HomeRestDays": "Home Days Rest",
    "AwayRestDays": "Away Days Rest",
    "RestDaysDiff": "Rest Advantage (Days)",
    "HomeUnbeatenStreak": "Home Unbeaten Streak",
    "AwayUnbeatenStreak": "Away Unbeaten Streak",
    "HomeWinStreak": "Home Win Streak",
    "AwayWinStreak": "Away Win Streak",
    "H2HHomeWinRate": "H2H Home Win Rate",
    "H2HAwayWinRate": "H2H Away Win Rate",
    "H2HDrawRate": "H2H Draw Rate",
    "H2HAvgGD": "H2H Avg Goal Margin",
    "H2HMatchesPlayed": "H2H Meetings Count",
    "HomeEloFormTrend": "Home Elo Trend (Last 5)",
    "AwayEloFormTrend": "Away Elo Trend (Last 5)",
    "EloTrendDiff": "Elo Trend Edge (Last 5)",
    "HomeAvgCardDiff5": "Home Discipline Edge (Last 5)",
    "AwayAvgCardDiff5": "Away Discipline Edge (Last 5)",
    "OddsImpH": "Market Implied Home Prob",
    "OddsImpD": "Market Implied Draw Prob",
    "OddsImpA": "Market Implied Away Prob",
    "OddsDiffHA": "Market Home-Away Edge",
    "OddsParity": "Market Parity (|H-A|)",
}


def humanize_feature_name(raw_name):
    """Turn pipeline feature name (e.g. 'numeric__EloDiff') into readable text."""
    name = str(raw_name)
    for prefix in ("numeric__", "num__", "categorical__", "cat__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    return name.replace("_", " ")


# Ordered list of pure pre-match football features (used without betting odds)
STATS_FEATURE_COLS = [
    # Elo & strength
    "EloHome",
    "EloAway",
    "EloDiff",
    "AbsEloDiff",
    "EloExpectedHome",
    "HomeEloFormTrend",
    "AwayEloFormTrend",
    "EloTrendDiff",
    # Poisson attack / defense ratings & expected goals
    "HomeAttackRating",
    "HomeDefenseRating",
    "AwayAttackRating",
    "AwayDefenseRating",
    "ExpHomeGoals",
    "ExpAwayGoals",
    "ExpGoalDiff",
    "ExpTotalGoals",
    # Rolling 5-match overall form
    "HomeAvgPoints5",
    "AwayAvgPoints5",
    "FormPPGDiff5",
    "HomeAvgGoalsScored5",
    "HomeAvgGoalsConceded5",
    "AwayAvgGoalsScored5",
    "AwayAvgGoalsConceded5",
    "HomeAvgGD5",
    "AwayAvgGD5",
    "FormGDDiff5",
    "HomeWinRate5",
    "AwayWinRate5",
    # Rolling 10-match overall form
    "HomeAvgPoints10",
    "AwayAvgPoints10",
    "FormPPGDiff10",
    "HomeAvgGD10",
    "AwayAvgGD10",
    "FormGDDiff10",
    "HomeDrawRate10",
    "AwayDrawRate10",
    # Underlying shot / SoT / corner dominance
    "HomeAvgSoT5",
    "AwayAvgSoT5",
    "HomeAvgSoTConceded5",
    "AwayAvgSoTConceded5",
    "SoTDiff5",
    "HomeAvgSoTDiff10",
    "AwayAvgSoTDiff10",
    "SoTDiff10",
    "HomeAvgShotDiff5",
    "AwayAvgShotDiff5",
    "ShotDiff5",
    "HomeAvgCornerDiff5",
    "AwayAvgCornerDiff5",
    # Exponentially weighted momentum
    "HomeEMAPoints",
    "AwayEMAPoints",
    "EMAPointsDiff",
    "HomeEMAGD",
    "AwayEMAGD",
    "EMAGDDiff",
    # Venue-specific rolling 5
    "HomeVenueAvgPoints5",
    "AwayVenueAvgPoints5",
    "VenuePPGDiff5",
    "HomeVenueAvgGD5",
    "AwayVenueAvgGD5",
    "VenueGDDiff5",
    "HomeVenueAvgGoalsScored5",
    "AwayVenueAvgGoalsScored5",
    "HomeVenueAvgGoalsConceded5",
    "AwayVenueAvgGoalsConceded5",
    # Season-to-date strength
    "HomeSeasonPPG",
    "AwaySeasonPPG",
    "SeasonPPGDiff",
    "HomeSeasonGD",
    "AwaySeasonGD",
    "SeasonGDDiff",
    "HomeSeasonGames",
    "AwaySeasonGames",
    # Fatigue / streaks
    "HomeRestDays",
    "AwayRestDays",
    "RestDaysDiff",
    "HomeUnbeatenStreak",
    "AwayUnbeatenStreak",
    "HomeWinStreak",
    "AwayWinStreak",
    # Head-to-head (smoothed)
    "H2HHomeWinRate",
    "H2HAwayWinRate",
    "H2HDrawRate",
    "H2HAvgGD",
    "H2HMatchesPlayed",
]

ODDS_FEATURE_COLS = [
    "OddsImpH",
    "OddsImpD",
    "OddsImpA",
    "OddsDiffHA",
    "OddsParity",
]


def load_matches(path=MATCHES_PATH):
    """Load and chronologically sort processed matches."""
    df = pd.read_csv(path, encoding="utf-8-sig")

    required = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["HomeTeam"] = df["HomeTeam"].astype(str).str.strip()
    df["AwayTeam"] = df["AwayTeam"].astype(str).str.strip()

    time_series = (
        df["Time"].fillna("15:00").astype(str).str.strip()
        if "Time" in df.columns
        else pd.Series("15:00", index=df.index)
    )
    df["_Kickoff"] = pd.to_datetime(
        df["Date"].astype(str).str.strip() + " " + time_series,
        errors="coerce"
    )
    df = df.dropna(subset=["_Kickoff", "HomeTeam", "AwayTeam"])
    df = df.sort_values(
        by=["_Kickoff", "HomeTeam", "AwayTeam"]
    ).reset_index(drop=True)
    return df


def odds_to_implied_probs(h, d, a):
    """Convert decimal 1X2 odds to overround-removed implied probabilities."""
    try:
        h, d, a = float(h), float(d), float(a)
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(v) and v > 1.0 for v in (h, d, a)):
        return None
    inv_h, inv_d, inv_a = 1.0 / h, 1.0 / d, 1.0 / a
    total = inv_h + inv_d + inv_a
    if total <= 0:
        return None
    return inv_h / total, inv_d / total, inv_a / total


def extract_match_odds_features(row_or_odds):
    """Extract normalized market-consensus opening/average 1X2 implied probs.

    Prefers pre-closing consensus/market averages (AvgH/D/A, then PSH/D/A,
    then B365H/D/A) to avoid relying on dozens of collinear closing columns.
    """
    if isinstance(row_or_odds, dict) and all(
        k in row_or_odds for k in ("home", "draw", "away")
    ):
        probs = odds_to_implied_probs(
            row_or_odds["home"], row_or_odds["draw"], row_or_odds["away"]
        )
    else:
        candidates = [
            ("AvgH", "AvgD", "AvgA"),
            ("PSH", "PSD", "PSA"),
            ("B365H", "B365D", "B365A"),
            ("BWH", "BWD", "BWA"),
        ]
        probs = None
        for ch, cd, ca in candidates:
            if ch in row_or_odds and cd in row_or_odds and ca in row_or_odds:
                probs = odds_to_implied_probs(
                    row_or_odds[ch], row_or_odds[cd], row_or_odds[ca]
                )
                if probs is not None:
                    break

    if probs is None:
        return {col: np.nan for col in ODDS_FEATURE_COLS}

    ph, pd_, pa = probs
    return {
        "OddsImpH": ph,
        "OddsImpD": pd_,
        "OddsImpA": pa,
        "OddsDiffHA": ph - pa,
        "OddsParity": abs(ph - pa),
    }


def _safe_float(val, default=np.nan):
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _mean_or_default(values, default):
    clean = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(clean)) if clean else float(default)


def _elo_expected(home_elo, away_elo, home_adv=ELO_HOME_ADV):
    diff = (home_elo + home_adv) - away_elo
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def _goal_margin_multiplier(goal_diff):
    """Standard World Football Elo goal-difference multiplier."""
    abs_gd = abs(goal_diff)
    if abs_gd <= 1:
        return 1.0
    if abs_gd == 2:
        return 1.5
    return (11.0 + abs_gd) / 8.0


class MatchStateTracker:
    """Tracks strictly chronological pre-match team states across seasons."""

    def __init__(self):
        self.current_season = None
        self.first_season_seen = None
        self.seen_teams = set()

        self.elo = {}
        self.elo_history = defaultdict(lambda: deque(maxlen=6))

        # Overall match tuples (dicts for clarity)
        self.history_10 = defaultdict(lambda: deque(maxlen=10))
        self.home_history_5 = defaultdict(lambda: deque(maxlen=5))
        self.away_history_5 = defaultdict(lambda: deque(maxlen=5))
        self.h2h_history = defaultdict(lambda: deque(maxlen=6))

        # EMA trackers (overall points & GD)
        self.ema_points = {}
        self.ema_gd = {}

        # Streaks
        self.unbeaten_streak = defaultdict(int)
        self.win_streak = defaultdict(int)

        # Last kickoff timestamp per team
        self.last_match_time = {}

        # Season-to-date stats
        self.season_stats = defaultdict(
            lambda: {"games": 0, "points": 0, "gf": 0, "ga": 0}
        )

        # Running league & team attack/defense stats (for smoothed Poisson rates)
        self.league_games = 0
        self.league_home_goals = 0.0
        self.league_away_goals = 0.0
        self.team_attack_games = defaultdict(int)
        self.team_gf_total = defaultdict(float)
        self.team_ga_total = defaultdict(float)

        # Store recent match cards for UI display
        self.recent_results = defaultdict(lambda: deque(maxlen=5))

    def _ensure_season(self, season):
        if season is None or season == self.current_season:
            return
        if self.first_season_seen is None:
            self.first_season_seen = season
            self.current_season = season
            return

        # Regress Elo ratings toward mean at start of a new season
        if self.elo:
            mean_elo = float(np.mean(list(self.elo.values())))
            for team in list(self.elo.keys()):
                self.elo[team] = (
                    (1.0 - ELO_SEASON_REVERSION) * self.elo[team]
                    + ELO_SEASON_REVERSION * mean_elo
                )
        # Slightly decay historical attack/defense totals so old seasons fade
        for team in list(self.team_attack_games.keys()):
            self.team_attack_games[team] *= 0.65
            self.team_gf_total[team] *= 0.65
            self.team_ga_total[team] *= 0.65
        self.league_games *= 0.65
        self.league_home_goals *= 0.65
        self.league_away_goals *= 0.65

        # Reset season-to-date stats
        self.season_stats.clear()
        self.current_season = season

    def _get_elo(self, team, season=None):
        if team not in self.elo:
            is_opening = season == self.first_season_seen
            self.elo[team] = ELO_INITIAL if is_opening else ELO_NEW_TEAM
        return self.elo[team]

    def _league_goal_avgs(self):
        if self.league_games >= 10:
            avg_h = self.league_home_goals / self.league_games
            avg_a = self.league_away_goals / self.league_games
            return max(0.8, min(2.4, avg_h)), max(0.6, min(2.0, avg_a))
        return 1.50, 1.22

    def _attack_defense_ratings(self, team):
        avg_h, avg_a = self._league_goal_avgs()
        league_avg = 0.5 * (avg_h + avg_a)
        n = self.team_attack_games[team]
        # Bayesian shrinkage toward league average (1.0)
        gf_rate = (self.team_gf_total[team] + PRIOR_GAMES * league_avg) / (
            n + PRIOR_GAMES
        )
        ga_rate = (self.team_ga_total[team] + PRIOR_GAMES * league_avg) / (
            n + PRIOR_GAMES
        )
        return gf_rate / league_avg, ga_rate / league_avg

    def _rolling_summary(self, entries, n_window=5):
        subset = list(entries)[-n_window:]
        if not subset:
            return {
                "AvgGoalsScored": 1.35,
                "AvgGoalsConceded": 1.35,
                "AvgGD": 0.0,
                "AvgPoints": 1.35,
                "WinRate": 0.36,
                "DrawRate": 0.25,
                "AvgSoT": 4.2,
                "AvgSoTConceded": 4.2,
                "AvgSoTDiff": 0.0,
                "AvgShotDiff": 0.0,
                "AvgCornerDiff": 0.0,
                "Games": 0,
            }
        return {
            "AvgGoalsScored": _mean_or_default([e["gf"] for e in subset], 1.35),
            "AvgGoalsConceded": _mean_or_default([e["ga"] for e in subset], 1.35),
            "AvgGD": _mean_or_default([e["gf"] - e["ga"] for e in subset], 0.0),
            "AvgPoints": _mean_or_default([e["pts"] for e in subset], 1.35),
            "WinRate": _mean_or_default(
                [1.0 if e["pts"] == 3 else 0.0 for e in subset], 0.36
            ),
            "DrawRate": _mean_or_default(
                [1.0 if e["pts"] == 1 else 0.0 for e in subset], 0.25
            ),
            "AvgSoT": _mean_or_default([e["sot"] for e in subset], 4.2),
            "AvgSoTConceded": _mean_or_default([e["sot_a"] for e in subset], 4.2),
            "AvgSoTDiff": _mean_or_default(
                [e["sot"] - e["sot_a"] for e in subset], 0.0
            ),
            "AvgShotDiff": _mean_or_default(
                [e["sh"] - e["sh_a"] for e in subset], 0.0
            ),
            "AvgCornerDiff": _mean_or_default(
                [e["co"] - e["co_a"] for e in subset], 0.0
            ),
            "Games": len(subset),
        }

    def _rest_days(self, team, kickoff):
        prev = self.last_match_time.get(team)
        if prev is None or kickoff is None or pd.isna(kickoff):
            return 7.0
        days = (kickoff - prev).total_seconds() / 86400.0
        return float(max(2.0, min(21.0, days)))

    def _elo_trend(self, team, current_elo):
        hist = self.elo_history[team]
        if not hist:
            return 0.0
        return float(current_elo - hist[0])

    def build_features(self, home, away, kickoff=None, season=None, odds=None):
        """Compute strictly pre-match feature dictionary for (home vs away)."""
        self._ensure_season(season)

        elo_h = self._get_elo(home, season)
        elo_a = self._get_elo(away, season)
        elo_diff = elo_h - elo_a
        elo_exp_h = _elo_expected(elo_h, elo_a)

        h_trend = self._elo_trend(home, elo_h)
        a_trend = self._elo_trend(away, elo_a)

        avg_h_goals, avg_a_goals = self._league_goal_avgs()
        h_att, h_def = self._attack_defense_ratings(home)
        a_att, a_def = self._attack_defense_ratings(away)
        exp_hg = max(0.25, min(4.5, avg_h_goals * h_att * a_def))
        exp_ag = max(0.25, min(4.5, avg_a_goals * a_att * h_def))

        # Rolling overall form
        h5 = self._rolling_summary(self.history_10[home], 5)
        a5 = self._rolling_summary(self.history_10[away], 5)
        h10 = self._rolling_summary(self.history_10[home], 10)
        a10 = self._rolling_summary(self.history_10[away], 10)

        # Venue-specific rolling 5
        hv5 = self._rolling_summary(self.home_history_5[home], 5)
        av5 = self._rolling_summary(self.away_history_5[away], 5)

        # EMA momentum
        h_ema_pts = self.ema_points.get(home, 1.35)
        a_ema_pts = self.ema_points.get(away, 1.35)
        h_ema_gd = self.ema_gd.get(home, 0.0)
        a_ema_gd = self.ema_gd.get(away, 0.0)

        # Season-to-date
        hs = self.season_stats[home]
        as_ = self.season_stats[away]
        # Shrink early-season PPG slightly toward 1.35
        h_s_ppg = (hs["points"] + 3.0 * 1.35) / (hs["games"] + 3.0)
        a_s_ppg = (as_["points"] + 3.0 * 1.35) / (as_["games"] + 3.0)
        h_s_gd = (hs["gf"] - hs["ga"]) / (hs["games"] + 3.0)
        a_s_gd = (as_["gf"] - as_["ga"]) / (as_["games"] + 3.0)

        # Rest days
        h_rest = self._rest_days(home, kickoff)
        a_rest = self._rest_days(away, kickoff)

        # Head-to-head (Bayesian smoothed toward Premier League home/draw/away priors)
        h2h = list(self.h2h_history[(home, away)])
        n_h2h = len(h2h)
        prior_w = 2.0
        h2h_h_rate = (sum(1 for x in h2h if x["res"] == "H") + prior_w * 0.44) / (
            n_h2h + prior_w
        )
        h2h_d_rate = (sum(1 for x in h2h if x["res"] == "D") + prior_w * 0.25) / (
            n_h2h + prior_w
        )
        h2h_a_rate = (sum(1 for x in h2h if x["res"] == "A") + prior_w * 0.31) / (
            n_h2h + prior_w
        )
        h2h_avg_gd = (sum(x["gd"] for x in h2h) + prior_w * 0.25) / (n_h2h + prior_w)

        features = {
            # Elo
            "EloHome": elo_h,
            "EloAway": elo_a,
            "EloDiff": elo_diff,
            "AbsEloDiff": abs(elo_diff),
            "EloExpectedHome": elo_exp_h,
            "HomeEloFormTrend": h_trend,
            "AwayEloFormTrend": a_trend,
            "EloTrendDiff": h_trend - a_trend,
            # Poisson attack/defense
            "HomeAttackRating": h_att,
            "HomeDefenseRating": h_def,
            "AwayAttackRating": a_att,
            "AwayDefenseRating": a_def,
            "ExpHomeGoals": exp_hg,
            "ExpAwayGoals": exp_ag,
            "ExpGoalDiff": exp_hg - exp_ag,
            "ExpTotalGoals": exp_hg + exp_ag,
            # Last 5
            "HomeAvgPoints5": h5["AvgPoints"],
            "AwayAvgPoints5": a5["AvgPoints"],
            "FormPPGDiff5": h5["AvgPoints"] - a5["AvgPoints"],
            "HomeAvgGoalsScored5": h5["AvgGoalsScored"],
            "HomeAvgGoalsConceded5": h5["AvgGoalsConceded"],
            "AwayAvgGoalsScored5": a5["AvgGoalsScored"],
            "AwayAvgGoalsConceded5": a5["AvgGoalsConceded"],
            "HomeAvgGD5": h5["AvgGD"],
            "AwayAvgGD5": a5["AvgGD"],
            "FormGDDiff5": h5["AvgGD"] - a5["AvgGD"],
            "HomeWinRate5": h5["WinRate"],
            "AwayWinRate5": a5["WinRate"],
            # Last 10
            "HomeAvgPoints10": h10["AvgPoints"],
            "AwayAvgPoints10": a10["AvgPoints"],
            "FormPPGDiff10": h10["AvgPoints"] - a10["AvgPoints"],
            "HomeAvgGD10": h10["AvgGD"],
            "AwayAvgGD10": a10["AvgGD"],
            "FormGDDiff10": h10["AvgGD"] - a10["AvgGD"],
            "HomeDrawRate10": h10["DrawRate"],
            "AwayDrawRate10": a10["DrawRate"],
            # Shot / SoT / corner dominance
            "HomeAvgSoT5": h5["AvgSoT"],
            "AwayAvgSoT5": a5["AvgSoT"],
            "HomeAvgSoTConceded5": h5["AvgSoTConceded"],
            "AwayAvgSoTConceded5": a5["AvgSoTConceded"],
            "SoTDiff5": h5["AvgSoTDiff"] - a5["AvgSoTDiff"],
            "HomeAvgSoTDiff10": h10["AvgSoTDiff"],
            "AwayAvgSoTDiff10": a10["AvgSoTDiff"],
            "SoTDiff10": h10["AvgSoTDiff"] - a10["AvgSoTDiff"],
            "HomeAvgShotDiff5": h5["AvgShotDiff"],
            "AwayAvgShotDiff5": a5["AvgShotDiff"],
            "ShotDiff5": h5["AvgShotDiff"] - a5["AvgShotDiff"],
            "HomeAvgCornerDiff5": h5["AvgCornerDiff"],
            "AwayAvgCornerDiff5": a5["AvgCornerDiff"],
            # EMA momentum
            "HomeEMAPoints": h_ema_pts,
            "AwayEMAPoints": a_ema_pts,
            "EMAPointsDiff": h_ema_pts - a_ema_pts,
            "HomeEMAGD": h_ema_gd,
            "AwayEMAGD": a_ema_gd,
            "EMAGDDiff": h_ema_gd - a_ema_gd,
            # Venue rolling 5
            "HomeVenueAvgPoints5": hv5["AvgPoints"],
            "AwayVenueAvgPoints5": av5["AvgPoints"],
            "VenuePPGDiff5": hv5["AvgPoints"] - av5["AvgPoints"],
            "HomeVenueAvgGD5": hv5["AvgGD"],
            "AwayVenueAvgGD5": av5["AvgGD"],
            "VenueGDDiff5": hv5["AvgGD"] - av5["AvgGD"],
            "HomeVenueAvgGoalsScored5": hv5["AvgGoalsScored"],
            "AwayVenueAvgGoalsScored5": av5["AvgGoalsScored"],
            "HomeVenueAvgGoalsConceded5": hv5["AvgGoalsConceded"],
            "AwayVenueAvgGoalsConceded5": av5["AvgGoalsConceded"],
            # Season-to-date
            "HomeSeasonPPG": h_s_ppg,
            "AwaySeasonPPG": a_s_ppg,
            "SeasonPPGDiff": h_s_ppg - a_s_ppg,
            "HomeSeasonGD": h_s_gd,
            "AwaySeasonGD": a_s_gd,
            "SeasonGDDiff": h_s_gd - a_s_gd,
            "HomeSeasonGames": float(hs["games"]),
            "AwaySeasonGames": float(as_["games"]),
            # Fatigue / streaks
            "HomeRestDays": h_rest,
            "AwayRestDays": a_rest,
            "RestDaysDiff": h_rest - a_rest,
            "HomeUnbeatenStreak": float(self.unbeaten_streak[home]),
            "AwayUnbeatenStreak": float(self.unbeaten_streak[away]),
            "HomeWinStreak": float(self.win_streak[home]),
            "AwayWinStreak": float(self.win_streak[away]),
            # H2H
            "H2HHomeWinRate": h2h_h_rate,
            "H2HAwayWinRate": h2h_a_rate,
            "H2HDrawRate": h2h_d_rate,
            "H2HAvgGD": h2h_avg_gd,
            "H2HMatchesPlayed": float(n_h2h),
        }

        if odds is not None:
            features.update(extract_match_odds_features(odds))
        else:
            features.update({col: np.nan for col in ODDS_FEATURE_COLS})

        return features

    def update(self, row):
        """Update tracker state AFTER a completed match row."""
        season = row.get("Season")
        self._ensure_season(season)

        home = row["HomeTeam"]
        away = row["AwayTeam"]
        hg = _safe_float(row.get("FTHG"))
        ag = _safe_float(row.get("FTAG"))
        if not (np.isfinite(hg) and np.isfinite(ag)):
            return

        hg, ag = int(hg), int(ag)
        kickoff = row.get("_Kickoff")

        self.seen_teams.add(home)
        self.seen_teams.add(away)

        if hg > ag:
            hp, ap, res_h, res_a = 3, 0, "W", "L"
            ftr = "H"
            rev_ftr = "A"
        elif hg < ag:
            hp, ap, res_h, res_a = 0, 3, "L", "W"
            ftr = "A"
            rev_ftr = "H"
        else:
            hp, ap, res_h, res_a = 1, 1, "D", "D"
            ftr = "D"
            rev_ftr = "D"

        # Elo update with home-field advantage & goal-difference multiplier
        elo_h = self._get_elo(home, season)
        elo_a = self._get_elo(away, season)
        self.elo_history[home].append(elo_h)
        self.elo_history[away].append(elo_a)

        exp_h = _elo_expected(elo_h, elo_a)
        actual_h = 1.0 if ftr == "H" else (0.5 if ftr == "D" else 0.0)
        mult = _goal_margin_multiplier(hg - ag)
        delta = ELO_K * mult * (actual_h - exp_h)
        self.elo[home] = elo_h + delta
        self.elo[away] = elo_a - delta

        # Shot / corner stats (fallback to NaN safely)
        hs = _safe_float(row.get("HS"))
        as_ = _safe_float(row.get("AS"))
        hst = _safe_float(row.get("HST"))
        ast = _safe_float(row.get("AST"))
        hc = _safe_float(row.get("HC"))
        ac = _safe_float(row.get("AC"))

        home_entry = {
            "gf": hg, "ga": ag, "pts": hp,
            "sh": hs, "sh_a": as_,
            "sot": hst, "sot_a": ast,
            "co": hc, "co_a": ac,
        }
        away_entry = {
            "gf": ag, "ga": hg, "pts": ap,
            "sh": as_, "sh_a": hs,
            "sot": ast, "sot_a": hst,
            "co": ac, "co_a": hc,
        }

        self.history_10[home].append(home_entry)
        self.history_10[away].append(away_entry)
        self.home_history_5[home].append(home_entry)
        self.away_history_5[away].append(away_entry)

        # EMA momentum update (alpha=0.25 puts strong weight on last ~4-6 games)
        alpha = 0.25
        self.ema_points[home] = (
            alpha * hp + (1 - alpha) * self.ema_points.get(home, 1.35)
        )
        self.ema_points[away] = (
            alpha * ap + (1 - alpha) * self.ema_points.get(away, 1.35)
        )
        self.ema_gd[home] = (
            alpha * (hg - ag) + (1 - alpha) * self.ema_gd.get(home, 0.0)
        )
        self.ema_gd[away] = (
            alpha * (ag - hg) + (1 - alpha) * self.ema_gd.get(away, 0.0)
        )

        # Streaks
        self.unbeaten_streak[home] = (
            self.unbeaten_streak[home] + 1 if hp >= 1 else 0
        )
        self.unbeaten_streak[away] = (
            self.unbeaten_streak[away] + 1 if ap >= 1 else 0
        )
        self.win_streak[home] = self.win_streak[home] + 1 if hp == 3 else 0
        self.win_streak[away] = self.win_streak[away] + 1 if ap == 3 else 0

        # Season stats
        hs_stat = self.season_stats[home]
        hs_stat["games"] += 1
        hs_stat["points"] += hp
        hs_stat["gf"] += hg
        hs_stat["ga"] += ag

        as_stat = self.season_stats[away]
        as_stat["games"] += 1
        as_stat["points"] += ap
        as_stat["gf"] += ag
        as_stat["ga"] += hg

        # League & attack/defense totals
        self.league_games += 1
        self.league_home_goals += hg
        self.league_away_goals += ag
        self.team_attack_games[home] += 1
        self.team_gf_total[home] += hg
        self.team_ga_total[home] += ag
        self.team_attack_games[away] += 1
        self.team_gf_total[away] += ag
        self.team_ga_total[away] += hg

        # H2H (store both orientations consistently)
        date_str = str(row.get("Date", ""))
        self.h2h_history[(home, away)].append(
            {"res": ftr, "gd": hg - ag, "date": date_str,
             "home": home, "away": away, "hg": hg, "ag": ag}
        )
        self.h2h_history[(away, home)].append(
            {"res": rev_ftr, "gd": ag - hg, "date": date_str,
             "home": home, "away": away, "hg": hg, "ag": ag}
        )

        # Recent UI match cards
        self.recent_results[home].append({
            "date": date_str,
            "opponent": away,
            "venue": "H",
            "gf": hg,
            "ga": ag,
            "result": res_h,
        })
        self.recent_results[away].append({
            "date": date_str,
            "opponent": home,
            "venue": "A",
            "gf": ag,
            "ga": hg,
            "result": res_a,
        })

        # Update last match kickoff time
        if kickoff is not None and not pd.isna(kickoff):
            self.last_match_time[home] = kickoff
            self.last_match_time[away] = kickoff

    def get_matchup_context(self, home, away):
        """Return rich, UI-friendly summary for a matchup (form, Elo, H2H)."""
        h5 = self._rolling_summary(self.history_10[home], 5)
        a5 = self._rolling_summary(self.history_10[away], 5)
        hs = self.season_stats[home]
        as_ = self.season_stats[away]

        def _fmt_team(team, summary, season_stat, elo_val):
            recent = list(self.recent_results[team])[::-1]
            return {
                "team": team,
                "elo": round(float(elo_val), 1),
                "form": [m["result"] for m in recent],
                "recent_matches": recent,
                "avg_points_5": round(summary["AvgPoints"], 2),
                "avg_goals_scored_5": round(summary["AvgGoalsScored"], 2),
                "avg_goals_conceded_5": round(summary["AvgGoalsConceded"], 2),
                "avg_sot_5": round(summary["AvgSoT"], 2),
                "season_games": int(season_stat["games"]),
                "season_points": int(season_stat["points"]),
                "season_gd": int(season_stat["gf"] - season_stat["ga"]),
                "unbeaten_streak": int(self.unbeaten_streak[team]),
                "win_streak": int(self.win_streak[team]),
            }

        h2h_list = list(self.h2h_history[(home, away)])[::-1]
        h2h_summary = {
            "total": len(h2h_list),
            "home_wins": sum(1 for x in h2h_list if x["res"] == "H"),
            "draws": sum(1 for x in h2h_list if x["res"] == "D"),
            "away_wins": sum(1 for x in h2h_list if x["res"] == "A"),
            "matches": [
                {
                    "date": x["date"],
                    "home": x["home"],
                    "away": x["away"],
                    "score": f"{x['hg']}-{x['ag']}",
                }
                for x in h2h_list[:5]
            ],
        }

        elo_h = self._get_elo(home, self.current_season)
        elo_a = self._get_elo(away, self.current_season)
        return {
            "home": _fmt_team(home, h5, hs, elo_h),
            "away": _fmt_team(away, a5, as_, elo_a),
            "h2h": h2h_summary,
        }


def build_training_dataset(df=None):
    """Build full leak-free feature DataFrame and fitted tracker."""
    if df is None:
        df = load_matches()

    tracker = MatchStateTracker()
    rows = []

    for kickoff, group in df.groupby("_Kickoff", sort=True):
        # 1) Generate features for ALL matches at this kickoff before updating
        batch_rows = []
        for _, row in group.iterrows():
            target = row.get("FTR", row.get("Target"))
            if target not in LABELS:
                continue
            feats = tracker.build_features(
                home=row["HomeTeam"],
                away=row["AwayTeam"],
                kickoff=kickoff,
                season=row.get("Season"),
                odds=row,
            )
            feats["Date"] = row["Date"]
            feats["Season"] = row.get("Season")
            feats["HomeTeam"] = row["HomeTeam"]
            feats["AwayTeam"] = row["AwayTeam"]
            feats["FTHG"] = int(row["FTHG"])
            feats["FTAG"] = int(row["FTAG"])
            feats["Target"] = target
            batch_rows.append(feats)

        rows.extend(batch_rows)

        # 2) Update state AFTER all matches in this kickoff group
        for _, row in group.iterrows():
            tracker.update(row)

    features_df = pd.DataFrame(rows)
    return features_df, tracker


def build_live_tracker(df=None):
    """Replay all historical matches once to get the live current team state."""
    if df is None:
        df = load_matches()
    tracker = MatchStateTracker()
    for _, row in df.iterrows():
        tracker.update(row)
    return tracker, df
