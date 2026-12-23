import { useState } from "react";
import {
  House,
  Plane,
  Target,
  ChevronRight,
  ChevronDown,
  ChevronUp,
  ArrowLeftRight,
  LoaderCircle,
  AlertCircle,
  Zap,
  Sparkles,
} from "lucide-react";

const FEATURED_MATCHUPS = [
  ["Arsenal", "Liverpool"],
  ["Man City", "Chelsea"],
  ["Man United", "Tottenham"],
  ["Newcastle", "Aston Villa"],
];

function computeImpliedPreview(odds) {
  const h = parseFloat(odds.home);
  const d = parseFloat(odds.draw);
  const a = parseFloat(odds.away);
  if (![h, d, a].every((v) => Number.isFinite(v) && v > 1.0 && v <= 100)) {
    return null;
  }
  const invH = 1 / h;
  const invD = 1 / d;
  const invA = 1 / a;
  const total = invH + invD + invA;
  return {
    H: ((invH / total) * 100).toFixed(1),
    D: ((invD / total) * 100).toFixed(1),
    A: ((invA / total) * 100).toFixed(1),
  };
}

export default function MatchPredictor({
  teams,
  homeTeam,
  awayTeam,
  onHomeChange,
  onAwayChange,
  onSwap,
  odds,
  onOddsChange,
  onPredict,
  loading,
  error,
  oddsModelAvailable,
}) {
  const [showOdds, setShowOdds] = useState(false);

  const impliedPreview = showOdds ? computeImpliedPreview(odds) : null;
  const validFeatured = FEATURED_MATCHUPS.filter(
    ([h, a]) => teams.includes(h) && teams.includes(a)
  );

  const handleQuickPick = (h, a) => {
    onHomeChange(h);
    onAwayChange(a);
  };

  return (
    <section className="panel predictor-panel" id="predictor">
      <div className="section-heading">
        <div>
          <p className="eyebrow">MATCH ANALYSIS</p>
          <h2>Predict a Match</h2>
          <p className="section-description">
            Compare any two Premier League clubs using Elo ratings, Poisson
            expected goals, shot dominance, and recent form.
          </p>
        </div>

        <span className="panel-tag">
          <Zap size={14} />
          {impliedPreview && oddsModelAvailable
            ? "ODDS-ENHANCED"
            : "STATS-ONLY ENGINE"}
        </span>
      </div>

      {/* Quick Featured Fixtures */}
      {validFeatured.length > 0 && (
        <div className="quick-picks">
          <span className="quick-picks-label">
            <Sparkles size={13} />
            Quick Picks:
          </span>
          {validFeatured.map(([h, a]) => (
            <button
              key={`${h}-${a}`}
              type="button"
              className={`quick-chip ${
                homeTeam === h && awayTeam === a ? "active" : ""
              }`}
              onClick={() => handleQuickPick(h, a)}
            >
              {h} vs {a}
            </button>
          ))}
        </div>
      )}

      {/* Team Selection with Swap */}
      <div className="team-selection-row">
        <div className="team-input">
          <label htmlFor="home-select">HOME TEAM</label>
          <div className="select-wrapper">
            <House size={18} />
            <select
              id="home-select"
              value={homeTeam}
              onChange={(e) => onHomeChange(e.target.value)}
            >
              <option value="">Select home team</option>
              {teams.map((team) => (
                <option key={team} value={team}>
                  {team}
                </option>
              ))}
            </select>
          </div>
        </div>

        <button
          type="button"
          className="swap-button"
          onClick={onSwap}
          title="Swap Home and Away Teams"
          aria-label="Swap home and away teams"
        >
          <ArrowLeftRight size={18} />
        </button>

        <div className="team-input">
          <label htmlFor="away-select">AWAY TEAM</label>
          <div className="select-wrapper">
            <Plane size={18} />
            <select
              id="away-select"
              value={awayTeam}
              onChange={(e) => onAwayChange(e.target.value)}
            >
              <option value="">Select away team</option>
              {teams.map((team) => (
                <option key={team} value={team}>
                  {team}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Matchup Preview Strip */}
      <div className="selected-match-preview">
        <div className="preview-team">
          <div className="team-initial home-initial">
            {homeTeam ? homeTeam.charAt(0) : "H"}
          </div>
          <div>
            <strong>{homeTeam || "Home Team"}</strong>
            <span>Home Venue</span>
          </div>
        </div>

        <div className="preview-versus">VS</div>

        <div className="preview-team away-preview">
          <div>
            <strong>{awayTeam || "Away Team"}</strong>
            <span>Away Venue</span>
          </div>
          <div className="team-initial away-initial">
            {awayTeam ? awayTeam.charAt(0) : "A"}
          </div>
        </div>
      </div>

      {/* Optional Odds Accordion */}
      {oddsModelAvailable && (
        <div className="odds-accordion">
          <button
            type="button"
            className="odds-toggle"
            onClick={() => setShowOdds((prev) => !prev)}
          >
            <span>
              Optional: Add Bookmaker 1X2 Decimal Odds{" "}
              <em className="optional-tag">Boosts calibration</em>
            </span>
            {showOdds ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>

          {showOdds && (
            <div className="odds-body">
              <div className="odds-inputs-grid">
                <div>
                  <label htmlFor="odds-home">Home Win Odds</label>
                  <input
                    id="odds-home"
                    type="number"
                    min="1.01"
                    max="100"
                    step="0.01"
                    placeholder="e.g. 1.95"
                    value={odds.home}
                    onChange={(e) =>
                      onOddsChange({ ...odds, home: e.target.value })
                    }
                  />
                </div>
                <div>
                  <label htmlFor="odds-draw">Draw Odds</label>
                  <input
                    id="odds-draw"
                    type="number"
                    min="1.01"
                    max="100"
                    step="0.01"
                    placeholder="e.g. 3.60"
                    value={odds.draw}
                    onChange={(e) =>
                      onOddsChange({ ...odds, draw: e.target.value })
                    }
                  />
                </div>
                <div>
                  <label htmlFor="odds-away">Away Win Odds</label>
                  <input
                    id="odds-away"
                    type="number"
                    min="1.01"
                    max="100"
                    step="0.01"
                    placeholder="e.g. 3.80"
                    value={odds.away}
                    onChange={(e) =>
                      onOddsChange({ ...odds, away: e.target.value })
                    }
                  />
                </div>
              </div>

              <div className="odds-hint-row">
                {impliedPreview ? (
                  <span className="implied-chip">
                    Market Implied: <strong>H {impliedPreview.H}%</strong> ·{" "}
                    <strong>D {impliedPreview.D}%</strong> ·{" "}
                    <strong>A {impliedPreview.A}%</strong>
                  </span>
                ) : (
                  <span className="muted-note">
                    Leave blank to use the pure stats-only engine (no imputed odds).
                  </span>
                )}
                {(odds.home || odds.draw || odds.away) && (
                  <button
                    type="button"
                    className="link-clear"
                    onClick={() => onOddsChange({ home: "", draw: "", away: "" })}
                  >
                    Clear odds
                  </button>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Action Button */}
      <button
        type="button"
        className="predict-button"
        onClick={() => onPredict(showOdds)}
        disabled={loading || teams.length === 0}
      >
        {loading ? (
          <>
            <LoaderCircle className="spin" size={19} />
            Analyzing Match &amp; Feature Impact...
          </>
        ) : (
          <>
            <Target size={19} />
            Generate Prediction
            <ChevronRight size={18} />
          </>
        )}
      </button>

      {error && (
        <div className="error-message">
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}
    </section>
  );
}
