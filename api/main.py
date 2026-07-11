"""
Phase 6 — FastAPI Backend
=========================
11 endpoints as specified in TRD §5:
  GET  /health
  GET  /batches
  GET  /batches/{batch_id}
  GET  /golden-signature
  GET  /pareto-front
  POST /predict
  GET  /recommend/{batch_id}
  GET  /anomalies/{batch_id}
  GET  /model-metrics
  POST /simulate
  POST /decision-log

All responses are JSON. Auth: none (single-user college project per PRD).
CORS: allow all origins (needed for Streamlit cross-origin requests).
"""

import os
import sys
import json
import sqlite3
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Load src modules by absolute path to avoid name shadowing by Anaconda packages
import importlib.util as _ilu

def _load_src(name: str):
    """Load a module from src/ by absolute file path."""
    _HERE    = os.path.dirname(os.path.abspath(__file__))
    src_path = os.path.join(_HERE, '..', 'src', f'{name}.py')
    spec     = _ilu.spec_from_file_location(name, src_path)
    mod      = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_models      = _load_src('models')
_recommender = _load_src('recommender')
_simulator   = _load_src('simulator')

predict_all_targets          = _models.predict_all_targets
explain_prediction           = _models.explain_prediction
MODEL_FEATURES               = _models.FEATURES

compute_dtw_deviation        = _recommender.compute_dtw_deviation
generate_recommendation      = _recommender.generate_recommendation
detect_anomalies             = _recommender.detect_anomalies
check_pareto_dominance       = _recommender.check_pareto_dominance
_get_active_golden_signature = _recommender._get_active_golden_signature

emit_batches                 = _simulator.emit_batches

DB_PATH   = os.path.join(os.path.dirname(__file__), '..', 'db', 'golden_signature.db')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


def _np_safe(obj):
    """Recursively convert numpy scalars/arrays to JSON-native Python types."""
    import numpy as np
    if isinstance(obj, dict):
        return {k: _np_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_np_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

app = FastAPI(
    title="Golden Signature Engine API",
    version="1.0.0",
    description=(
        "AI-powered pharmaceutical manufacturing optimization. "
        "Identifies the Golden Signature batch configuration for Hardness, "
        "Dissolution Rate, Friability, and Energy Efficiency."
    )
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    granulation_time:  float
    binder_amount:     float
    drying_temp:       float
    drying_time:       float
    compression_force: float
    machine_speed:     float
    lubricant_conc:    float
    moisture_content:  float


class SimulateRequest(BaseModel):
    count:        int   = 5
    anomaly_rate: float = 0.2


class DecisionLogRequest(BaseModel):
    recommendation_id: int
    action:            str  # "accept" | "reject" | "defer"
    operator_note:     Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _row_to_dict(row) -> dict:
    return dict(row) if row else {}


def _rows_to_list(rows) -> list:
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check():
    conn = get_connection()
    n_batches = conn.execute("SELECT COUNT(*) FROM batches").fetchone()[0]
    n_telem   = conn.execute("SELECT COUNT(*) FROM process_telemetry").fetchone()[0]
    conn.close()
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat(),
        "db_batches": n_batches,
        "db_telemetry_rows": n_telem,
    }


@app.get("/batches")
def list_batches(source: Optional[str] = None, limit: int = 100, offset: int = 0):
    conn = get_connection()
    if source:
        rows = conn.execute(
            "SELECT * FROM batches WHERE source=? ORDER BY batch_id LIMIT ? OFFSET ?",
            (source, limit, offset)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM batches ORDER BY batch_id LIMIT ? OFFSET ?",
            (limit, offset)
        ).fetchall()
    total = conn.execute(
        "SELECT COUNT(*) FROM batches" + (f" WHERE source='{source}'" if source else "")
    ).fetchone()[0]
    conn.close()
    return {"total": total, "limit": limit, "offset": offset, "batches": _rows_to_list(rows)}


@app.get("/batches/{batch_id}")
def get_batch(batch_id: str):
    conn = get_connection()
    batch = conn.execute("SELECT * FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
    telem = conn.execute(
        "SELECT * FROM process_telemetry WHERE batch_id=? ORDER BY time_minutes",
        (batch_id,)
    ).fetchall()
    conn.close()
    if not batch:
        raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found")
    return {
        "batch": _row_to_dict(batch),
        "telemetry": _rows_to_list(telem),
        "telemetry_rows": len(telem),
    }


@app.get("/golden-signature")
def get_golden_signature():
    conn = get_connection()
    gs = conn.execute(
        "SELECT * FROM golden_signature_history WHERE status='active' ORDER BY version_id DESC LIMIT 1"
    ).fetchone()
    if not gs:
        raise HTTPException(status_code=404, detail="No active Golden Signature. Run Phase 2 first.")
    gs_dict = _row_to_dict(gs)

    batch = conn.execute(
        "SELECT * FROM batches WHERE batch_id=?", (gs_dict['batch_id'],)
    ).fetchone()
    telem = conn.execute(
        "SELECT phase, AVG(temperature_c) AS avg_temp, AVG(motor_speed_rpm) AS avg_motor, "
        "AVG(compression_force_kn) AS avg_comp, AVG(power_consumption_kw) AS avg_power "
        "FROM process_telemetry WHERE batch_id=? GROUP BY phase",
        (gs_dict['batch_id'],)
    ).fetchall()
    conn.close()

    return {
        "golden_signature": gs_dict,
        "batch_data": _row_to_dict(batch),
        "telemetry_summary_by_phase": _rows_to_list(telem),
    }


@app.get("/pareto-front")
def get_pareto_front():
    conn = get_connection()
    gs = conn.execute(
        "SELECT * FROM golden_signature_history WHERE status='active' ORDER BY version_id DESC LIMIT 1"
    ).fetchone()
    if not gs:
        raise HTTPException(status_code=404, detail="No active Golden Signature.")

    gs_dict   = _row_to_dict(gs)
    pareto_ids = json.loads(gs_dict.get('pareto_set_json', '[]'))

    batches = []
    for bid in pareto_ids:
        row = conn.execute("SELECT * FROM batches WHERE batch_id=?", (bid,)).fetchone()
        if row:
            batches.append(_row_to_dict(row))
    conn.close()

    return {
        "golden_signature_batch_id": gs_dict['batch_id'],
        "tiebreaker_rule":           gs_dict['tiebreaker_rule'],
        "pareto_front_size":         len(pareto_ids),
        "pareto_batches":            batches,
    }


@app.post("/predict")
def predict(req: PredictRequest):
    params = req.model_dump()
    try:
        predictions = {k: float(v) for k, v in predict_all_targets(params).items()}
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Models not trained yet. Run Phase 3 (python src/models.py) first."
        )
    explanations = {}
    for target in ['hardness', 'dissolution_rate', 'friability']:
        try:
            explanations[target] = _np_safe(explain_prediction(params, target))
        except Exception:
            pass

    return _np_safe({
        "inputs":        params,
        "predictions":   predictions,
        "explanations":  explanations,
        "model_version": "xgb_v1",
    })


@app.get("/recommend/{batch_id}")
def recommend(batch_id: str):
    conn = get_connection()
    batch = conn.execute("SELECT 1 FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
    conn.close()
    if not batch:
        raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found")

    golden_id = _get_active_golden_signature()
    dtw_result = compute_dtw_deviation(batch_id, golden_id)
    rec = generate_recommendation(
        batch_id,
        dtw_score=dtw_result.get('total_dtw'),
        golden_sig_id=golden_id
    )
    pareto = check_pareto_dominance(batch_id)

    return {
        "batch_id":          batch_id,
        "dtw_deviation":     dtw_result,
        "recommendation":    rec,
        "pareto_dominance":  pareto,
    }


@app.get("/anomalies/{batch_id}")
def detect_batch_anomalies(batch_id: str):
    conn = get_connection()
    batch = conn.execute("SELECT 1 FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
    conn.close()
    if not batch:
        raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found")

    try:
        flags = detect_anomalies(batch_id)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Isolation Forest not trained yet. Run Phase 5 (python src/recommender.py) first."
        )

    return {
        "batch_id":      batch_id,
        "n_flags":       len(flags),
        "anomaly_flags": flags,
    }


@app.get("/model-metrics")
def model_metrics():
    metrics_path = os.path.join(MODEL_DIR, 'model_metrics.json')
    if not os.path.exists(metrics_path):
        raise HTTPException(
            status_code=503,
            detail="Model metrics not available. Run Phase 3 (python src/models.py) first."
        )
    with open(metrics_path) as f:
        data = json.load(f)
    return data


@app.post("/simulate")
def simulate_batches(req: SimulateRequest, background_tasks: BackgroundTasks):
    if req.count < 1 or req.count > 50:
        raise HTTPException(status_code=400, detail="count must be 1–50")
    if not 0.0 <= req.anomaly_rate <= 1.0:
        raise HTTPException(status_code=400, detail="anomaly_rate must be 0.0–1.0")

    import numpy as np
    np.random.seed(None)  # fresh seed per request
    batch_ids = emit_batches(count=req.count, anomaly_rate=req.anomaly_rate, speed_multiplier=10.0)

    return {
        "created_batch_ids": batch_ids,
        "count":             len(batch_ids),
        "anomaly_rate":      req.anomaly_rate,
    }


@app.post("/decision-log")
def log_decision(req: DecisionLogRequest):
    if req.action not in ("accept", "reject", "defer"):
        raise HTTPException(status_code=400, detail="action must be 'accept', 'reject', or 'defer'")

    conn = get_connection()
    rec = conn.execute(
        "SELECT 1 FROM recommendations WHERE recommendation_id=?",
        (req.recommendation_id,)
    ).fetchone()
    if not rec:
        conn.close()
        raise HTTPException(status_code=404, detail=f"Recommendation {req.recommendation_id} not found")

    log_id = conn.execute('''
        INSERT INTO decision_log (recommendation_id, action, operator_note, logged_at)
        VALUES (?,?,?,?)
    ''', (req.recommendation_id, req.action,
          req.operator_note, datetime.utcnow().isoformat())).lastrowid
    conn.commit()
    conn.close()

    return {"log_id": log_id, "recommendation_id": req.recommendation_id, "action": req.action}


# ---------------------------------------------------------------------------
# Dev runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
