---
title: Optivate - Golden Signature Engine
emoji: ⚗️
colorFrom: yellow
colorTo: gray
sdk: streamlit
sdk_version: 1.45.1
app_file: app.py
pinned: false
license: mit
---

# Golden Signature Engine

> AI-powered pharmaceutical manufacturing batch optimization.  
> Identifies the best historical process parameters (**Golden Signature**) and provides real-time advisory for new batches.

---

## Architecture

```
Excel Data → SQLite ← FastAPI (11 endpoints)
                ↓
            Streamlit Dashboard (6 screens)
```

### Tech Stack
| Layer | Technology |
|---|---|
| Database | SQLite (60 historical + live simulated batches) |
| ML Models | XGBoost + Ridge (5-fold CV, R² > 0.98 test) |
| Explainability | SHAP TreeExplainer |
| Optimization | Bayesian Optimization (scikit-optimize) |
| Anomaly Detection | Isolation Forest (14,526 real telemetry rows) |
| DTW Comparison | dtaidistance |
| API | FastAPI + Uvicorn |
| Dashboard | Streamlit |

---

## Quick Start

```bash
# 1. Create virtualenv
python3 -m venv venv && source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy your Excel files into data/
cp /path/to/_h_batch_production_data.xlsx data/
cp /path/to/_h_batch_process_data.xlsx    data/

# 4. Initialize DB + train models (one-time, ~30s)
python src/db_setup.py
python src/golden_signature.py
python src/models.py
python src/recommender.py   # trains Isolation Forest

# 5. Launch API
uvicorn api.main:app --host 0.0.0.0 --port 8000

# 6. Launch Dashboard (separate terminal)
streamlit run dashboard/app.py
```

Dashboard: http://localhost:8501  
API docs:   http://localhost:8000/docs

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | DB stats, service status |
| GET | `/batches` | List all batches (source filter, pagination) |
| GET | `/batches/{id}` | Batch detail + full telemetry |
| GET | `/golden-signature` | Active Golden Signature + phase telemetry |
| GET | `/pareto-front` | Full Pareto set + tiebreaker rule |
| POST | `/predict` | XGBoost quality prediction + SHAP |
| GET | `/recommend/{id}` | DTW + Bayesian Opt recommendation |
| GET | `/anomalies/{id}` | Isolation Forest flags |
| GET | `/model-metrics` | 5-fold CV results (train + test R²) |
| POST | `/simulate` | Generate synthetic batches |
| POST | `/decision-log` | Log operator accept/reject/defer |

---

## Dashboard Screens

1. **🏠 Home** — KPI cards, quality landscape scatter, model accuracy table  
2. **🔬 Golden Signature** — Radar profile, 5D Pareto scatter, phase telemetry curves  
3. **🧪 Predict Quality** — Parameter sliders → XGBoost → SHAP bar charts  
4. **📡 Live Monitor** — Telemetry vs. Golden Signature overlay + DTW gauge  
5. **🚨 Anomaly Detection** — Phase-level Isolation Forest heatmap  
6. **📋 Decision Log** — Recommendation history + inline accept/reject/defer  

---

## Golden Signature Results

| Metric | Value |
|---|---|
| **Winning Batch** | T048 |
| Hardness | 107.0 N |
| Dissolution Rate | 87.9% |
| Friability | 0.53% |
| Moisture Content | 2.5% |
| Avg Power | 19.74 kW (lowest in Pareto set) |
| Pareto Front Size | 53 / 60 batches |
| Tiebreaker Rule | weighted_score (50% quality + 50% energy) |

---

## Model Performance (5-fold CV)

| Target | XGB Train R² | XGB Test R² | PRD Threshold |
|---|---|---|---|
| Hardness | 0.9998 | **0.9804** | > 0.85 ✓ |
| Dissolution Rate | 0.9997 | **0.9731** | > 0.85 ✓ |
| Friability | 0.9998 | **0.9798** | — |

---

## Deploy to Streamlit Cloud

1. Push this repo to GitHub (include `db/` and `models/` — already committed)
2. On [share.streamlit.io](https://share.streamlit.io): New app → `dashboard/app.py`
3. No environment variables required

## Deploy API to Render

1. Connect GitHub repo to Render
2. Build command: `pip install -r requirements.txt`
3. Start command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
4. Free tier (512MB RAM) is sufficient

---

*Advisory only. All recommendations require human operator review before implementation.*
