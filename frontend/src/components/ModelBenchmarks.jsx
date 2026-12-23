import { BarChart3, CheckCircle2 } from "lucide-react";

function pct(val) {
  if (val === null || val === undefined) return "--";
  return `${(Number(val) * 100).toFixed(1)}%`;
}

function num(val) {
  if (val === null || val === undefined) return "--";
  return Number(val).toFixed(4);
}

export default function ModelBenchmarks({ modelInfo }) {
  const metrics = modelInfo?.metrics;
  if (!metrics) {
    return (
      <section className="panel" id="benchmarks">
        <p className="muted-note">Model benchmark metadata not available.</p>
      </section>
    );
  }

  const statsInfo = metrics.stats_only;
  const oddsInfo = metrics.odds_enhanced;
  const legacy = metrics.previous_model;
  const walkForward = metrics.walk_forward_summary || [];

  return (
    <section className="panel" id="benchmarks">
      <div className="section-heading">
        <div>
          <p className="eyebrow">OUT-OF-SAMPLE VALIDATION</p>
          <h2>Model Benchmarks</h2>
          <p className="section-description">
            Evaluated strictly chronologically across{" "}
            <strong>{metrics.total_matches?.toLocaleString()}</strong> matches (
            {metrics.seasons?.[0]} to{" "}
            {metrics.seasons?.[metrics.seasons.length - 1]}). Lower Log Loss &amp;
            Brier mean better-calibrated probabilities.
          </p>
        </div>
        <div className="stat-icon green">
          <BarChart3 size={22} />
        </div>
      </div>

      <div className="benchmark-cards">
        <div className="benchmark-card active-card">
          <span className="bench-tag">
            <CheckCircle2 size={13} /> PRIMARY (STATS-ONLY)
          </span>
          <h3>{statsInfo?.model_name}</h3>
          <div className="bench-stats">
            <div>
              <strong>{pct(statsInfo?.metrics?.Accuracy)}</strong>
              <span>Accuracy</span>
            </div>
            <div>
              <strong>{num(statsInfo?.metrics?.["Log Loss"])}</strong>
              <span>Log Loss</span>
            </div>
            <div>
              <strong>{num(statsInfo?.metrics?.["Brier Score"])}</strong>
              <span>Brier</span>
            </div>
          </div>
          <p className="muted-note">
            Zero betting odds needed — exact train/inference match.
          </p>
        </div>

        <div className="benchmark-card">
          <span className="bench-tag purple-tag">OPTIONAL (ODDS-ENHANCED)</span>
          <h3>{oddsInfo?.model_name}</h3>
          <div className="bench-stats">
            <div>
              <strong>{pct(oddsInfo?.metrics?.Accuracy)}</strong>
              <span>Accuracy</span>
            </div>
            <div>
              <strong>{num(oddsInfo?.metrics?.["Log Loss"])}</strong>
              <span>Log Loss</span>
            </div>
            <div>
              <strong>{num(oddsInfo?.metrics?.["Brier Score"])}</strong>
              <span>Brier</span>
            </div>
          </div>
          <p className="muted-note">
            Blends market-implied probabilities with our Poisson stats model.
          </p>
        </div>

        {legacy && (
          <div className="benchmark-card legacy-card">
            <span className="bench-tag muted-tag">LEGACY v1 (FIXED)</span>
            <h3>{legacy.name}</h3>
            <div className="bench-stats">
              <div>
                <strong>{pct(legacy.accuracy)}</strong>
                <span>Legacy Acc*</span>
              </div>
              <div>
                <strong>{num(legacy.log_loss)}</strong>
                <span>Old LogLoss*</span>
              </div>
              <div>
                <strong>{legacy.test_rows}</strong>
                <span>Test Rows</span>
              </div>
            </div>
            <p className="muted-note">
              *Trained on closing odds that were imputed to medians at inference.
            </p>
          </div>
        )}
      </div>

      {/* Walk-Forward Summary Table if present */}
      {walkForward.length > 0 && (
        <>
          <h3 className="subtable-title">
            Multi-Season Walk-Forward Comparison (5 Seasons)
          </h3>
          <div className="table-wrap">
            <table className="rankings-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Accuracy</th>
                  <th>Log Loss</th>
                  <th>Brier Score</th>
                  <th>Macro F1</th>
                </tr>
              </thead>
              <tbody>
                {walkForward.map((row) => (
                  <tr
                    key={row.Model}
                    className={
                      row.Model === statsInfo?.model_name ? "highlight-row" : ""
                    }
                  >
                    <td className="team-col">{row.Model}</td>
                    <td>{pct(row.Accuracy)}</td>
                    <td>{num(row["Log Loss"])}</td>
                    <td>{num(row["Brier Score"])}</td>
                    <td>{num(row["Macro F1"])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
