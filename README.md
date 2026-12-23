# Football IQ

AI-powered Premier League match prediction and analytics platform featuring a leak-free **Dixon-Coles Poisson** engine, optional bookmaker odds blending, live Elo power rankings, and transparent per-outcome explanations.

## Features

- **Match Predictor (`stats_only` & `odds_enhanced`)**: Predicts Home Win / Draw / Away Win probabilities and projected expected goals (`xG`) across 2,370 historical Premier League matches (`2020-21` through `2026-27`).
- **Explainable Predictions**: Interactive outcome tabs (`Home Win`, `Draw`, `Away Win`) with diverging probability-impact charts, readable feature labels, and current match values.
- **Team Form & Head-to-Head**: Displays Elo ratings, last-5 `W/D/L` form pills, PPG, goals/game, shots on target/game, and recent H2H meetings.
- **Live Elo Power Rankings**: Current-season clubs ranked by dynamic Elo rating — click any club to load it into the predictor.
- **Model Benchmarks**: Out-of-sample 5-season walk-forward validation metrics (`2022-23` through `2026-27`, 1,610 matches) served live from `/api/model-info`.

## Project Structure

```text
football-iq/
├── backend/
│   ├── app.py                        # Flask REST API (cached startup)
│   ├── test_api.py                   # Automated API & engine tests
│   ├── utils/
│   │   ├── preprocessing.py          # Auto-discovers & cleans season CSVs
│   │   └── eda.py                    # Exploratory charts
│   ├── models/
│   │   ├── features_builder.py       # Shared leak-free feature & Elo tracker
│   │   ├── poisson_model.py          # PoissonMatchModel, Ensemble & MarketBlend
│   │   ├── train_and_evaluate.py     # Walk-forward training & benchmarking
│   │   ├── prediction.py             # Cached inference engine
│   │   ├── match_explanation.py      # Feature attribution engine
│   │   └── saved/                    # Trained artifacts & benchmark reports
│   └── data/
│       ├── raw/                      # Season CSVs (2020-21 .. 2026-27)
│       └── processed/                # Cleaned matches.csv & features.csv
└── frontend/
    └── src/
        ├── App.jsx                   # Dashboard shell & parallel API orchestration
        ├── services/api.js           # Axios client (supports VITE_API_URL)
        └── components/               # Predictor, Results, Explanation, Rankings, Benchmarks
```

## Walk-Forward Benchmark (1,610 out-of-sample matches)

| Model | Accuracy | Log Loss | Brier Score |
|---|---:|---:|---:|
| Market Odds Baseline (bookmakers) | 54.29% | 0.9683 | 0.5760 |
| Market + Poisson Blend (`odds_enhanced`) | 53.91% | 0.9686 | 0.5762 |
| **Poisson (Dixon-Coles) (`stats_only`)** | **53.54%** | **0.9826** | **0.5852** |
| Random Forest | 51.93% | 0.9906 | 0.5902 |
| Logistic Regression | 51.18% | 1.0022 | 0.5979 |
| Class Prior Baseline | 44.22% | 1.0725 | 0.6492 |

## Getting Started

### Backend

```powershell
cd backend
.\venv312\Scripts\python.exe utils\preprocessing.py
.\venv312\Scripts\python.exe models\train_and_evaluate.py
.\venv312\Scripts\python.exe test_api.py
.\venv312\Scripts\python.exe app.py
```

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

Set `VITE_API_URL` in `frontend/.env` to point the UI at a non-default backend URL (defaults to `http://127.0.0.1:5000`).
