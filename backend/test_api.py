"""Automated verification suite for Football IQ v2 backend API & ML engine."""

import sys
import os
import unittest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import app  # noqa: E402
from models.features_builder import odds_to_implied_probs  # noqa: E402


class TestFootballIQAPI(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_health(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["status"], "success")
        self.assertGreaterEqual(body["total_matches"], 2000)

    def test_teams(self):
        resp = self.client.get("/api/teams")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertIn("Arsenal", body["teams"])
        self.assertIn("Liverpool", body["teams"])

    def test_model_info(self):
        resp = self.client.get("/api/model-info")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()["data"]
        self.assertTrue(data["odds_model_available"])
        self.assertIn("metrics", data)

    def test_power_rankings(self):
        resp = self.client.get("/api/power-rankings")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()["data"]
        self.assertGreaterEqual(len(data["teams"]), 18)
        elos = [t["elo"] for t in data["teams"]]
        self.assertEqual(elos, sorted(elos, reverse=True))

    def test_predict_stats_only(self):
        resp = self.client.post(
            "/api/predict",
            json={"home_team": "Arsenal", "away_team": "Liverpool"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()["data"]
        self.assertEqual(data["model_mode"], "stats_only")
        self.assertIn(data["prediction"], ("H", "D", "A"))
        probs = data["probabilities"]
        total = probs["Home Win"] + probs["Draw"] + probs["Away Win"]
        self.assertAlmostEqual(total, 100.0, delta=0.1)
        self.assertIn("expected_goals", data)
        self.assertIn("context", data)

    def test_predict_odds_enhanced(self):
        resp = self.client.post(
            "/api/predict",
            json={
                "home_team": "Arsenal",
                "away_team": "Liverpool",
                "odds": {"home": 2.1, "draw": 3.5, "away": 3.4},
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()["data"]
        self.assertEqual(data["model_mode"], "odds_enhanced")

    def test_predict_and_explain_consistency(self):
        payload = {"home_team": "Man City", "away_team": "Chelsea", "top_n": 8}
        p_resp = self.client.post("/api/predict", json=payload)
        e_resp = self.client.post("/api/explain", json=payload)
        self.assertEqual(p_resp.status_code, 200)
        self.assertEqual(e_resp.status_code, 200)
        p_data = p_resp.get_json()["data"]
        e_data = e_resp.get_json()["data"]
        self.assertEqual(p_data["prediction"], e_data["prediction"])
        self.assertEqual(len(e_data["explanations"]["H"]["top_features"]), 8)
        # Ensure human-readable labels (no raw 'numeric__' prefixes)
        first_feat = e_data["explanations"]["H"]["top_features"][0]["Feature"]
        self.assertFalse(first_feat.startswith("numeric__"))

    def test_explain_odds_enhanced(self):
        payload = {
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "odds": {"home": 1.85, "draw": 3.7, "away": 4.2},
            "top_n": 6,
        }
        e_resp = self.client.post("/api/explain", json=payload)
        self.assertEqual(e_resp.status_code, 200)
        data = e_resp.get_json()["data"]
        self.assertEqual(data["model_mode"], "odds_enhanced")

    def test_error_handling_consistency(self):
        # Same team -> 400
        self.assertEqual(
            self.client.post("/api/predict", json={"home_team": "Arsenal", "away_team": "Arsenal"}).status_code,
            400,
        )
        # Unknown team -> 404 on BOTH /api/predict and /api/explain
        self.assertEqual(
            self.client.post("/api/predict", json={"home_team": "Mars FC", "away_team": "Arsenal"}).status_code,
            404,
        )
        self.assertEqual(
            self.client.post("/api/explain", json={"home_team": "Mars FC", "away_team": "Arsenal"}).status_code,
            404,
        )
        # Invalid partial odds -> 400
        self.assertEqual(
            self.client.post(
                "/api/predict",
                json={"home_team": "Arsenal", "away_team": "Chelsea", "odds": {"home": 2.0}},
            ).status_code,
            400,
        )

    def test_odds_implied_probs_sum_to_one(self):
        ph, pd_, pa = odds_to_implied_probs(2.0, 3.5, 4.0)
        self.assertAlmostEqual(ph + pd_ + pa, 1.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
