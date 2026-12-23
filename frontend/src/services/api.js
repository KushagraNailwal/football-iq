import axios from "axios";

const API_BASE_URL =
  import.meta.env.VITE_API_URL || "http://127.0.0.1:5000";

const API = axios.create({
  baseURL: API_BASE_URL,
  timeout: 15000,
  headers: {
    "Content-Type": "application/json",
  },
});

export const getTeams = async () => {
  const { data } = await API.get("/api/teams");
  return data;
};

export const getModelInfo = async () => {
  const { data } = await API.get("/api/model-info");
  return data?.data || data;
};

export const getPowerRankings = async () => {
  const { data } = await API.get("/api/power-rankings");
  return data?.data || data;
};

export const predictMatch = async (homeTeam, awayTeam, odds = null) => {
  const payload = { home_team: homeTeam, away_team: awayTeam };
  if (odds) payload.odds = odds;
  const { data } = await API.post("/api/predict", payload);
  return data?.data || data;
};

export const explainMatch = async (
  homeTeam,
  awayTeam,
  topN = 10,
  odds = null
) => {
  const payload = {
    home_team: homeTeam,
    away_team: awayTeam,
    top_n: topN,
  };
  if (odds) payload.odds = odds;
  const { data } = await API.post("/api/explain", payload);
  return data?.data || data;
};

export default API;
