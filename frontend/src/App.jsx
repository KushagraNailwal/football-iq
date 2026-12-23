import { useEffect, useState } from "react";
import {
  Activity,
  Brain,
  CalendarDays,
  Target,
  Trophy,
} from "lucide-react";

import {
  getTeams,
  getModelInfo,
  getPowerRankings,
  predictMatch,
  explainMatch,
} from "./services/api";

import Sidebar from "./components/Sidebar";
import MatchPredictor from "./components/MatchPredictor";
import PredictionResults from "./components/PredictionResults";
import ExplanationPanel from "./components/ExplanationPanel";
import PowerRankings from "./components/PowerRankings";
import ModelBenchmarks from "./components/ModelBenchmarks";

import "./App.css";

function parseOddsPayload(odds, useOdds) {
  if (!useOdds) return null;
  const h = odds.home?.trim();
  const d = odds.draw?.trim();
  const a = odds.away?.trim();
  if (!h && !d && !a) return null;
  return { home: h, draw: d, away: a };
}

export default function App() {
  const [teams, setTeams] = useState([]);
  const [modelInfo, setModelInfo] = useState(null);
  const [rankings, setRankings] = useState(null);

  const [homeTeam, setHomeTeam] = useState("");
  const [awayTeam, setAwayTeam] = useState("");
  const [odds, setOdds] = useState({ home: "", draw: "", away: "" });

  const [prediction, setPrediction] = useState(null);
  const [explanation, setExplanation] = useState(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [explainError, setExplainError] = useState("");
  const [backendOnline, setBackendOnline] = useState(false);
  const [activeView, setActiveView] = useState("predictor");

  // Load teams, model info, and live Elo rankings in parallel on mount
  useEffect(() => {
    let active = true;
    async function bootstrap() {
      try {
        const [teamsRes, infoRes, rankRes] = await Promise.allSettled([
          getTeams(),
          getModelInfo(),
          getPowerRankings(),
        ]);

        if (!active) return;

        if (teamsRes.status === "fulfilled") {
          const list = Array.isArray(teamsRes.value)
            ? teamsRes.value
            : teamsRes.value?.teams || [];
          setTeams(list);
          setBackendOnline(true);
          if (list.includes("Arsenal") && list.includes("Liverpool")) {
            setHomeTeam("Arsenal");
            setAwayTeam("Liverpool");
          } else if (list.length >= 2) {
            setHomeTeam(list[0]);
            setAwayTeam(list[1]);
          }
        } else {
          setBackendOnline(false);
          setError(
            "Unable to connect to the backend. Start the Flask API on port 5000."
          );
        }

        if (infoRes.status === "fulfilled") {
          setModelInfo(infoRes.value);
        }
        if (rankRes.status === "fulfilled") {
          setRankings(rankRes.value);
        }
      } catch {
        if (!active) return;
        setBackendOnline(false);
        setError("Unable to connect to the backend API.");
      }
    }
    bootstrap();
    return () => {
      active = false;
    };
  }, []);

  const navigateTo = (view) => {
    if (view === "explanation" && !explanation) {
      setActiveView("predictor");
      document
        .getElementById("predictor")
        ?.scrollIntoView({ behavior: "smooth", block: "start" });
      setError("Generate a prediction first to inspect feature explanations.");
      return;
    }
    setActiveView(view);
    setTimeout(() => {
      document
        .getElementById(view)
        ?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 30);
  };

  const handleSwapTeams = () => {
    setHomeTeam(awayTeam);
    setAwayTeam(homeTeam);
  };

  const handleSelectFromRankings = (teamName) => {
    if (teamName === awayTeam) {
      setAwayTeam(homeTeam);
    }
    setHomeTeam(teamName);
    navigateTo("predictor");
  };

  const handlePredict = async (useOddsFlag) => {
    if (!homeTeam || !awayTeam) {
      setError("Please select both home and away teams.");
      return;
    }
    if (homeTeam === awayTeam) {
      setError("Home and away teams must be different.");
      return;
    }

    const oddsPayload = parseOddsPayload(odds, useOddsFlag);
    if (oddsPayload) {
      const vals = [oddsPayload.home, oddsPayload.draw, oddsPayload.away];
      if (vals.some((v) => !v || Number(v) <= 1.0 || Number(v) > 100)) {
        setError(
          "Enter all three decimal odds between 1.01 and 100.0, or clear them."
        );
        return;
      }
    }

    setLoading(true);
    setError("");
    setExplainError("");
    setPrediction(null);
    setExplanation(null);

    try {
      // Run prediction and feature explanation IN PARALLEL for half the wait time
      const [predRes, expRes] = await Promise.allSettled([
        predictMatch(homeTeam, awayTeam, oddsPayload),
        explainMatch(homeTeam, awayTeam, 10, oddsPayload),
      ]);

      if (predRes.status === "fulfilled") {
        setPrediction(predRes.value);
        setActiveView("predictor");
      } else {
        const msg =
          predRes.reason?.response?.data?.message ||
          "Prediction failed. Please check the Flask backend.";
        setError(msg);
      }

      if (expRes.status === "fulfilled") {
        setExplanation(expRes.value);
      } else if (predRes.status === "fulfilled") {
        setExplainError(
          expRes.reason?.response?.data?.message ||
            "Feature explanation could not be loaded for this match."
        );
      }
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setPrediction(null);
    setExplanation(null);
    setError("");
    setExplainError("");
  };

  const formattedDate = new Date().toLocaleDateString("en-IN", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });

  const statsAccuracy =
    modelInfo?.metrics?.stats_only?.metrics?.Accuracy;
  const statsLogLoss =
    modelInfo?.metrics?.stats_only?.metrics?.["Log Loss"];

  return (
    <div className="app">
      <Sidebar
        activeView={activeView}
        onSelect={navigateTo}
        backendOnline={backendOnline}
        totalMatches={modelInfo?.total_matches}
        hasExplanation={Boolean(explanation)}
      />

      <main className="main-content">
        {/* TOPBAR */}
        <header className="topbar">
          <div>
            <p className="eyebrow">PREMIER LEAGUE ANALYTICS · v2.0</p>
            <h1>Football IQ</h1>
            <p className="header-subtitle">
              Elo-powered match predictions, expected goals &amp; transparent
              explanations.
            </p>
          </div>

          <div className="header-right">
            <div className="date-display">
              <CalendarDays size={15} />
              {formattedDate}
            </div>
            <div className="topbar-status">
              <span
                className={`live-dot ${backendOnline ? "" : "offline"}`}
              />
              {backendOnline ? "System Online" : "Offline"}
            </div>
          </div>
        </header>

        {/* COMPACT KPI OVERVIEW */}
        <section className="stats-grid">
          <div className="stat-card">
            <div className="stat-icon green">
              <Activity size={21} />
            </div>
            <div>
              <span>PRIMARY ENGINE</span>
              <h3>{modelInfo?.stats_model_name || "Poisson (DC)"}</h3>
              <p>
                {statsLogLoss
                  ? `Log Loss ${Number(statsLogLoss).toFixed(4)}`
                  : "Leak-free stats model"}
              </p>
            </div>
          </div>

          <div className="stat-card">
            <div className="stat-icon blue">
              <Trophy size={21} />
            </div>
            <div>
              <span>WALK-FORWARD ACC</span>
              <h3>
                {statsAccuracy
                  ? `${(Number(statsAccuracy) * 100).toFixed(1)}%`
                  : "--"}
              </h3>
              <p>
                {modelInfo?.metrics?.stats_only?.test_rows
                  ? `${modelInfo.metrics.stats_only.test_rows.toLocaleString()} out-of-sample matches`
                  : "5-season validation"}
              </p>
            </div>
          </div>

          <div className="stat-card">
            <div className="stat-icon orange">
              <Target size={21} />
            </div>
            <div>
              <span>DATASET</span>
              <h3>
                {modelInfo?.total_matches
                  ? modelInfo.total_matches.toLocaleString()
                  : "--"}
              </h3>
              <p>
                {teams.length} clubs · {modelInfo?.latest_season || "PL"}
              </p>
            </div>
          </div>

          <div className="stat-card">
            <div className="stat-icon purple">
              <Brain size={21} />
            </div>
            <div>
              <span>EXPLAINABILITY</span>
              <h3>Exact Attribution</h3>
              <p>Readable per-outcome impact</p>
            </div>
          </div>
        </section>

        {/* MATCH PREDICTOR */}
        <MatchPredictor
          teams={teams}
          homeTeam={homeTeam}
          awayTeam={awayTeam}
          onHomeChange={setHomeTeam}
          onAwayChange={setAwayTeam}
          onSwap={handleSwapTeams}
          odds={odds}
          onOddsChange={setOdds}
          onPredict={handlePredict}
          loading={loading}
          error={error}
          oddsModelAvailable={Boolean(modelInfo?.odds_model_available)}
        />

        {/* PREDICTION RESULTS + FORM / H2H */}
        <PredictionResults
          prediction={prediction}
          onReset={handleReset}
        />

        {/* FEATURE EXPLANATIONS */}
        <ExplanationPanel
          explanation={explanation}
          explainError={explainError}
          homeTeam={prediction?.home_team || homeTeam}
          awayTeam={prediction?.away_team || awayTeam}
        />

        {/* LIVE ELO POWER RANKINGS */}
        <PowerRankings
          rankings={rankings}
          onSelectTeam={handleSelectFromRankings}
        />

        {/* MODEL BENCHMARKS */}
        <ModelBenchmarks modelInfo={modelInfo} />

        <footer>
          <div className="footer-brand">
            <Trophy size={14} />
            FOOTBALL IQ v2.0
          </div>
          <span>PREMIER LEAGUE MATCH INTELLIGENCE · POWERED BY ML</span>
        </footer>
      </main>
    </div>
  );
}
