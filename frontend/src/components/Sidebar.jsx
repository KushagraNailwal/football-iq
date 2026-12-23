import {
  Trophy,
  Target,
  Brain,
  BarChart3,
  ListOrdered,
} from "lucide-react";

const NAV_ITEMS = [
  { id: "predictor", label: "Match Predictor", icon: Target },
  { id: "explanation", label: "Explainability", icon: Brain },
  { id: "rankings", label: "Power Rankings", icon: ListOrdered },
  { id: "benchmarks", label: "Model Benchmarks", icon: BarChart3 },
];

export default function Sidebar({
  activeView,
  onSelect,
  backendOnline,
  totalMatches,
  hasExplanation,
}) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-icon">
          <Trophy size={24} />
        </div>
        <div>
          <h2>FOOTBALL IQ</h2>
          <span>MATCH INTELLIGENCE</span>
        </div>
      </div>

      <div className="sidebar-label">WORKSPACE</div>

      <nav>
        {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
          const isDisabled = id === "explanation" && !hasExplanation;
          return (
            <button
              key={id}
              type="button"
              className={`nav-link ${activeView === id ? "active" : ""} ${
                isDisabled ? "nav-muted" : ""
              }`}
              onClick={() => onSelect(id)}
            >
              <Icon size={18} />
              <span>{label}</span>
            </button>
          );
        })}
      </nav>

      <div className="sidebar-bottom">
        <div className="status-row">
          <span
            className={`status-dot ${backendOnline ? "" : "offline"}`}
          />
          <strong>
            {backendOnline ? "API Connected" : "API Offline"}
          </strong>
        </div>
        <span className="status-sub">
          {totalMatches
            ? `${totalMatches.toLocaleString()} matches indexed`
            : "Local Flask Engine v2.0"}
        </span>
      </div>
    </aside>
  );
}
