"""Football IQ Flask API — cached, consistent, and production-clean."""

import os
from flask import Flask, jsonify, request
from flask_cors import CORS

from models.match_explanation import explain_match
from models.prediction import (
    build_match_features,
    ensure_loaded,
    get_model_info,
    get_standings_snapshot,
    get_team_summary,
    get_teams,
    parse_optional_odds,
    predict_match,
    resolve_team_names,
)


app = Flask(__name__)
CORS(app)
app.config["JSON_SORT_KEYS"] = False


def _validate_match_payload(data):
    """Shared validation for `/api/predict` and `/api/explain`."""
    if not isinstance(data, dict):
        raise ValueError("Request must contain valid JSON.")

    home_raw = data.get("home_team")
    away_raw = data.get("away_team")
    home_team, away_team = resolve_team_names(home_raw, away_raw)

    season = data.get("season")
    if season is not None and not isinstance(season, str):
        raise ValueError("Season must be a string.")

    odds = parse_optional_odds(data.get("odds"))
    return home_team, away_team, season, odds


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "Welcome to Football IQ API",
        "version": "2.0",
        "available_endpoints": [
            "/api/health",
            "/api/teams",
            "/api/model-info",
            "/api/power-rankings",
            "/api/team/<team_name>",
            "/api/predict",
            "/api/explain",
        ],
    })


@app.route("/api/health", methods=["GET"])
def health():
    info = get_model_info()
    return jsonify({
        "status": "success",
        "message": "Football IQ backend is running",
        "total_matches": info["total_matches"],
        "total_teams": info["total_teams"],
        "stats_model": info["stats_model_name"],
        "odds_model_available": info["odds_model_available"],
    })


@app.route("/api/teams", methods=["GET"])
def teams_endpoint():
    try:
        teams = get_teams()
        return jsonify({
            "status": "success",
            "total_teams": len(teams),
            "teams": teams,
        })
    except Exception:
        app.logger.exception("Unable to load teams")
        return jsonify({
            "status": "error",
            "message": "Unable to retrieve teams.",
        }), 500


@app.route("/api/model-info", methods=["GET"])
def model_info_endpoint():
    try:
        return jsonify({
            "status": "success",
            "data": get_model_info(),
        })
    except Exception:
        app.logger.exception("Unable to retrieve model info")
        return jsonify({
            "status": "error",
            "message": "Unable to retrieve model info.",
        }), 500


@app.route("/api/power-rankings", methods=["GET"])
def power_rankings_endpoint():
    try:
        return jsonify({
            "status": "success",
            "data": get_standings_snapshot(),
        })
    except Exception:
        app.logger.exception("Unable to compute power rankings")
        return jsonify({
            "status": "error",
            "message": "Unable to compute power rankings.",
        }), 500


@app.route("/api/team/<team_name>", methods=["GET"])
def team_summary_endpoint(team_name):
    try:
        return jsonify({
            "status": "success",
            "data": get_team_summary(team_name),
        })
    except LookupError as e:
        return jsonify({"status": "error", "message": str(e)}), 404
    except Exception:
        app.logger.exception("Unable to retrieve team summary")
        return jsonify({
            "status": "error",
            "message": "Unable to retrieve team summary.",
        }), 500


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)
        home_team, away_team, season, odds = _validate_match_payload(data)

        result = predict_match(
            home_team=home_team,
            away_team=away_team,
            season=season,
            odds=odds,
        )

        return jsonify({
            "status": "success",
            "message": "Prediction generated successfully",
            "data": result,
        }), 200

    except LookupError as e:
        return jsonify({"status": "error", "message": str(e)}), 404
    except ValueError as e:
        return jsonify({"status": "error", "message": str(e)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({
            "status": "error",
            "message": "Internal prediction server error.",
        }), 500


@app.route("/api/explain", methods=["POST"])
def explain_prediction():
    try:
        data = request.get_json(silent=True)
        home_team, away_team, season, odds = _validate_match_payload(data)

        top_n = data.get("top_n", 10)
        if isinstance(top_n, bool) or not isinstance(top_n, int) or not 1 <= top_n <= 50:
            return jsonify({
                "status": "error",
                "message": "top_n must be an integer between 1 and 50.",
            }), 400

        match_features = build_match_features(
            home_team=home_team,
            away_team=away_team,
            season=season,
            odds=odds,
        )

        result = explain_match(
            match_features=match_features,
            top_n=top_n,
            has_odds=odds is not None,
        )
        result["home_team"] = home_team
        result["away_team"] = away_team

        return jsonify({
            "status": "success",
            "message": "Match explanation generated successfully",
            "data": result,
        }), 200

    except LookupError as e:
        return jsonify({"status": "error", "message": str(e)}), 404
    except ValueError as e:
        return jsonify({"status": "error", "message": str(e)}), 400
    except Exception:
        app.logger.exception("Explanation failed")
        return jsonify({
            "status": "error",
            "message": "Unable to generate match explanation.",
        }), 500


# Warm cache at import/startup when run as server
try:
    ensure_loaded()
except FileNotFoundError:
    app.logger.warning("Model artifact missing at startup; run train_and_evaluate.py.")


if __name__ == "__main__":
    print("=" * 45)
    print("       FOOTBALL IQ BACKEND v2.0")
    print("=" * 45)
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=debug_mode)
