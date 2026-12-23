import { ListOrdered } from "lucide-react";

export default function PowerRankings({ rankings, onSelectTeam }) {
  if (!rankings?.teams?.length) {
    return (
      <section className="panel" id="rankings">
        <p className="muted-note">Power rankings unavailable.</p>
      </section>
    );
  }

  return (
    <section className="panel" id="rankings">
      <div className="section-heading">
        <div>
          <p className="eyebrow">LIVE ELO STRENGTH</p>
          <h2>Premier League Power Rankings</h2>
          <p className="section-description">
            Season {rankings.season} clubs ranked by dynamic Elo rating
            (click any club to load as Home team).
          </p>
        </div>
        <div className="stat-icon orange">
          <ListOrdered size={22} />
        </div>
      </div>

      <div className="table-wrap">
        <table className="rankings-table">
          <thead>
            <tr>
              <th>#</th>
              <th>Club</th>
              <th>Elo</th>
              <th>MP</th>
              <th>Pts</th>
              <th>GD</th>
              <th>PPG (L5)</th>
              <th>Form</th>
            </tr>
          </thead>
          <tbody>
            {rankings.teams.map((row, idx) => (
              <tr
                key={row.team}
                onClick={() => onSelectTeam(row.team)}
                className="clickable-row"
                title={`Load ${row.team} in Match Predictor`}
              >
                <td className="rank-col">{idx + 1}</td>
                <td className="team-col">{row.team}</td>
                <td className="elo-col">{row.elo.toFixed(1)}</td>
                <td>{row.season_games}</td>
                <td>{row.season_points}</td>
                <td
                  className={
                    row.season_gd > 0
                      ? "pos-text"
                      : row.season_gd < 0
                      ? "neg-text"
                      : ""
                  }
                >
                  {row.season_gd > 0 ? `+${row.season_gd}` : row.season_gd}
                </td>
                <td>{row.avg_points_5.toFixed(2)}</td>
                <td>
                  <div className="form-pills compact">
                    {row.form.map((r, i) => (
                      <span
                        key={i}
                        className={`form-pill pill-${r.toLowerCase()}`}
                      >
                        {r}
                      </span>
                    ))}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
