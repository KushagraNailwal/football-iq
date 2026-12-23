import { useEffect, useState } from "react";
import { Brain, AlertCircle, TrendingUp, TrendingDown } from "lucide-react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  Cell,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ReferenceLine,
} from "recharts";

const CLASS_META = {
  H: { label: "Home Win", accent: "#45c8f5" },
  D: { label: "Draw", accent: "#a98bfa" },
  A: { label: "Away Win", accent: "#f2b85b" },
};

function CustomTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const item = payload[0].payload;
  const val = Number(item["SHAP Value"] || 0);
  const sign = val >= 0 ? "+" : "";
  return (
    <div className="shap-tooltip">
      <div className="shap-tooltip-title">{item.Feature}</div>
      {item.Value !== null && item.Value !== undefined && (
        <div className="shap-tooltip-row">
          <span>Match Value:</span>
          <strong>{Number(item.Value).toFixed(2)}</strong>
        </div>
      )}
      <div className="shap-tooltip-row">
        <span>Probability Impact:</span>
        <strong className={val >= 0 ? "pos-text" : "neg-text"}>
          {sign}
          {(val * 100).toFixed(2)} pts
        </strong>
      </div>
    </div>
  );
}

export default function ExplanationPanel({
  explanation,
  explainError,
  homeTeam,
  awayTeam,
}) {
  const predictedCode = explanation?.prediction || "H";
  const [selectedClass, setSelectedClass] = useState(predictedCode);

  useEffect(() => {
    if (explanation?.prediction) {
      setSelectedClass(explanation.prediction);
    }
  }, [explanation]);

  if (explainError && !explanation) {
    return (
      <section className="panel empty-explanation" id="explanation">
        <AlertCircle size={22} />
        <div>
          <h3>Explanation Unavailable</h3>
          <p>{explainError}</p>
        </div>
      </section>
    );
  }

  if (!explanation) return null;

  const classesData = explanation.explanations || {};
  const details = classesData[selectedClass] || {};
  const chartData = (details.top_features || []).map((item) => ({
    ...item,
    shortLabel:
      item.Feature.length > 28
        ? item.Feature.slice(0, 26) + "…"
        : item.Feature,
  }));

  const positiveFactors = details.positive_factors || [];
  const negativeFactors = details.negative_factors || [];

  return (
    <section className="panel explanation-panel" id="explanation">
      <div className="section-heading">
        <div>
          <p className="eyebrow">MODEL INTERPRETABILITY</p>
          <h2>Why This Prediction?</h2>
          <p className="section-description">
            Feature impact on{" "}
            <strong>{homeTeam}</strong> vs <strong>{awayTeam}</strong> (
            {explanation.model_name || "ML Engine"}). Green pushes probability up;
            red pulls it down.
          </p>
        </div>
        <div className="stat-icon blue">
          <Brain size={22} />
        </div>
      </div>

      {/* Outcome Tabs */}
      <div className="tab-row">
        {["H", "D", "A"].map((code) => {
          const prob = explanation.probabilities?.[code];
          const isPred = code === predictedCode;
          return (
            <button
              key={code}
              type="button"
              className={`outcome-tab ${
                selectedClass === code ? "active" : ""
              } tab-${code.toLowerCase()}`}
              onClick={() => setSelectedClass(code)}
            >
              <span>{CLASS_META[code].label}</span>
              {prob !== undefined && (
                <strong>{Number(prob).toFixed(1)}%</strong>
              )}
              {isPred && <em className="tab-badge">PICK</em>}
            </button>
          );
        })}
      </div>

      {/* Diverging Horizontal Attribution Bar Chart */}
      <div className="chart-container">
        <ResponsiveContainer width="100%" height={340}>
          <BarChart
            data={chartData}
            layout="vertical"
            margin={{ top: 8, right: 24, left: 10, bottom: 8 }}
          >
            <CartesianGrid
              strokeDasharray="3 3"
              stroke="rgba(148,163,184,0.12)"
              horizontal={false}
            />
            <XAxis
              type="number"
              stroke="#94a3b8"
              tickFormatter={(v) => `${(v * 100).toFixed(1)}%`}
              tick={{ fontSize: 11 }}
            />
            <YAxis
              type="category"
              dataKey="shortLabel"
              width={195}
              stroke="#cbd5e1"
              tick={{ fontSize: 12 }}
            />
            <ReferenceLine x={0} stroke="#64748b" strokeWidth={1.5} />
            <Tooltip content={<CustomTooltip />} cursor={{ fill: "rgba(69,200,245,0.06)" }} />
            <Bar dataKey="SHAP Value" radius={[4, 4, 4, 4]} maxBarSize={22}>
              {chartData.map((entry, idx) => (
                <Cell
                  key={`cell-${idx}`}
                  fill={entry["SHAP Value"] >= 0 ? "#36d399" : "#f87171"}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Factor Lists */}
      <div className="factor-grid">
        <div className="factor-column">
          <h4>
            <TrendingUp size={15} className="pos-text" />
            Pushing {CLASS_META[selectedClass].label} Up
          </h4>
          {positiveFactors.length === 0 ? (
            <p className="muted-note">No strong positive drivers.</p>
          ) : (
            positiveFactors.slice(0, 6).map((item) => (
              <div key={item.RawFeature || item.Feature} className="factor-item positive-factor">
                <span>{item.Feature}</span>
                <strong>+{(Number(item["SHAP Value"]) * 100).toFixed(2)}%</strong>
              </div>
            ))
          )}
        </div>

        <div className="factor-column">
          <h4>
            <TrendingDown size={15} className="neg-text" />
            Pulling {CLASS_META[selectedClass].label} Down
          </h4>
          {negativeFactors.length === 0 ? (
            <p className="muted-note">No strong negative drivers.</p>
          ) : (
            negativeFactors.slice(0, 6).map((item) => (
              <div key={item.RawFeature || item.Feature} className="factor-item negative-factor">
                <span>{item.Feature}</span>
                <strong>{(Number(item["SHAP Value"]) * 100).toFixed(2)}%</strong>
              </div>
            ))
          )}
        </div>
      </div>
    </section>
  );
}
