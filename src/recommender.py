"""
Phase 5 — Recommendation Engine + Anomaly Detection
=====================================================
Components:
  1. DTW trajectory comparison (batch vs. Golden Signature real curve)
  2. Bayesian Optimization recommendation (motor speed / phase-duration levers)
  3. Isolation Forest anomaly detection (trained on real 14,526-row telemetry)
  4. Automatic Pareto dominance check on every new batch

PRD constraints:
  - DTW validated: self-comparison should score ~0 deviation
  - Recommendation targets motor speed / vibration / phase-time (NOT naive compression dial)
  - Isolation Forest precision/recall reported honestly against is_anomaly_injected ground truth
"""

import sqlite3
import pandas as pd
import numpy as np
import json
import os
import sys
import joblib
import warnings
warnings.filterwarnings('ignore')

from datetime import datetime
from dtaidistance import dtw as dtw_lib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score
from skopt import gp_minimize
from skopt.space import Real

DB_PATH   = os.path.join(os.path.dirname(__file__), '..', 'db', 'golden_signature.db')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

PHASES        = ['Preparation', 'Granulation', 'Drying', 'Milling',
                 'Blending', 'Compression', 'Coating', 'Quality_Testing']
DTW_CHANNELS  = ['temperature_c', 'motor_speed_rpm', 'compression_force_kn',
                 'vibration_mm_s', 'power_consumption_kw']
FEATURES      = ['granulation_time', 'binder_amount', 'drying_temp', 'drying_time',
                 'compression_force', 'machine_speed', 'lubricant_conc', 'moisture_content']

# Recommendation levers per PRD §4 — phase-time/vibration/motor speed
RECOMMENDATION_PARAMS = {
    'machine_speed':     (-50.0,  50.0),   # RPM delta
    'granulation_time':  (-10.0,  10.0),   # min delta
    'drying_time':       (-10.0,  10.0),   # min delta
}


def get_connection():
    return sqlite3.connect(DB_PATH)


# ---------------------------------------------------------------------------
# Helper: load telemetry for a batch
# ---------------------------------------------------------------------------

def _load_telemetry(batch_id: str) -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM process_telemetry WHERE batch_id=? ORDER BY time_minutes",
        conn, params=(batch_id,)
    )
    conn.close()
    return df


def _get_active_golden_signature() -> str:
    conn = get_connection()
    row = conn.execute(
        "SELECT batch_id FROM golden_signature_history WHERE status='active' ORDER BY version_id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    if row is None:
        raise RuntimeError("No active Golden Signature found. Run Phase 2 first.")
    return row[0]


# ---------------------------------------------------------------------------
# 1. DTW Deviation Scoring
# ---------------------------------------------------------------------------

def compute_dtw_deviation(batch_id: str, golden_sig_id: str | None = None) -> dict:
    """
    Compute per-phase DTW deviation between a batch and the Golden Signature.
    Returns total score + per-phase breakdown.
    PRD validation: self-comparison (batch_id == golden_sig_id) should ≈ 0.
    """
    if golden_sig_id is None:
        golden_sig_id = _get_active_golden_signature()

    telem_live   = _load_telemetry(batch_id)
    telem_golden = _load_telemetry(golden_sig_id)

    if telem_live.empty:
        return {'total_dtw': None, 'per_phase': {}, 'error': 'No telemetry for batch'}
    if telem_golden.empty:
        return {'total_dtw': None, 'per_phase': {}, 'error': 'No telemetry for Golden Signature'}

    phase_scores = {}
    total = 0.0

    for phase in PHASES:
        live_phase   = telem_live[telem_live['phase'] == phase]
        golden_phase = telem_golden[telem_golden['phase'] == phase]

        if live_phase.empty or golden_phase.empty:
            phase_scores[phase] = None
            continue

        channel_dtws = []
        for col in DTW_CHANNELS:
            if col not in live_phase.columns or col not in golden_phase.columns:
                continue
            s1 = live_phase[col].values.astype(np.float64)
            s2 = golden_phase[col].values.astype(np.float64)
            # dtaidistance.dtw returns the raw DTW distance
            d = dtw_lib.distance_fast(s1, s2) if len(s1) > 1 else abs(s1[0] - s2[0])
            channel_dtws.append(d)

        if channel_dtws:
            phase_score = float(np.mean(channel_dtws))
            phase_scores[phase] = round(phase_score, 4)
            total += phase_score

    return {
        'batch_id':       batch_id,
        'golden_sig_id':  golden_sig_id,
        'total_dtw':      round(total, 4),
        'per_phase':      phase_scores,
    }


def validate_dtw_self_comparison(golden_sig_id: str | None = None):
    """PRD validation: self-comparison should score ~0."""
    if golden_sig_id is None:
        golden_sig_id = _get_active_golden_signature()
    result = compute_dtw_deviation(golden_sig_id, golden_sig_id)
    score  = result['total_dtw']
    status = '✓ PASS' if score is not None and score < 1.0 else '✗ FAIL'
    print(f"  DTW self-comparison ({golden_sig_id}↔{golden_sig_id}): score={score}  {status}")
    return result


# ---------------------------------------------------------------------------
# 2. Bayesian Optimization Recommender
# ---------------------------------------------------------------------------

def generate_recommendation(batch_id: str, dtw_score: float | None = None,
                             golden_sig_id: str | None = None) -> dict:
    """
    Use Bayesian Optimization to find parameter adjustments that minimize
    predicted quality deviation from Golden Signature.

    Recommendation scope (per PRD §4, corrected):
      - Motor speed adjustments (primary lever for vibration/power)
      - Phase time reductions (Granulation, Drying)
    NOT: naive compression force → power savings claim (not supported at batch level).
    """
    if golden_sig_id is None:
        golden_sig_id = _get_active_golden_signature()

    # Load batch params
    conn = get_connection()
    batch_row = pd.read_sql_query(
        "SELECT * FROM batches WHERE batch_id=?", conn, params=(batch_id,)
    )
    golden_row = pd.read_sql_query(
        "SELECT * FROM batches WHERE batch_id=?", conn, params=(golden_sig_id,)
    )
    conn.close()

    if batch_row.empty or golden_row.empty:
        return {'error': f'Batch {batch_id} or Golden Sig {golden_sig_id} not found'}

    batch  = batch_row.iloc[0]
    golden = golden_row.iloc[0]

    # Load models
    scaler = joblib.load(os.path.join(MODEL_DIR, 'feature_scaler.joblib'))
    xgb_h  = joblib.load(os.path.join(MODEL_DIR, 'xgb_hardness.joblib'))
    xgb_d  = joblib.load(os.path.join(MODEL_DIR, 'xgb_dissolution_rate.joblib'))

    target_h = float(golden['hardness'])      if pd.notna(golden.get('hardness'))       else 107.0
    target_d = float(golden['dissolution_rate']) if pd.notna(golden.get('dissolution_rate')) else 87.9

    base_params = {f: float(batch[f]) for f in FEATURES if pd.notna(batch.get(f))}

    def _predict_deviation(delta_motor, delta_gran_time, delta_dry_time):
        """Objective: minimize weighted quality gap to Golden Signature."""
        test = base_params.copy()
        test['machine_speed']    = max(0, test.get('machine_speed',    100) + delta_motor)
        test['granulation_time'] = max(0, test.get('granulation_time', 30)  + delta_gran_time)
        test['drying_time']      = max(0, test.get('drying_time',      60)  + delta_dry_time)

        x = np.array([[test.get(f, 0.0) for f in FEATURES]])
        xs = scaler.transform(x)
        pred_h = float(xgb_h.predict(xs)[0])
        pred_d = float(xgb_d.predict(xs)[0])

        gap_h = abs(pred_h - target_h) / max(target_h, 1)
        gap_d = abs(pred_d - target_d) / max(target_d, 1)
        return gap_h + gap_d

    # Bayesian Optimization search over the 3 levers
    space = [
        Real(*RECOMMENDATION_PARAMS['machine_speed'],     name='delta_motor'),
        Real(*RECOMMENDATION_PARAMS['granulation_time'],  name='delta_gran_time'),
        Real(*RECOMMENDATION_PARAMS['drying_time'],       name='delta_dry_time'),
    ]

    result = gp_minimize(
        lambda p: _predict_deviation(p[0], p[1], p[2]),
        space,
        n_calls=25,
        random_state=42,
        verbose=False
    )

    dm, dg, dd = result.x
    final_gap   = result.fun

    # Identify the most impactful lever
    lever_magnitudes = [
        ('motor_speed_rpm',   abs(dm),  dm),
        ('granulation_time',  abs(dg),  dg),
        ('drying_time',       abs(dd),  dd),
    ]
    lever_magnitudes.sort(key=lambda x: x[1], reverse=True)
    primary_lever, _, primary_delta = lever_magnitudes[0]

    # Build human-readable rationale (PRD §4 language)
    rationale_parts = []
    if abs(dm) > 1.0:
        direction = 'reducing' if dm < 0 else 'increasing'
        rationale_parts.append(
            f"Recommend {direction} Motor Speed by {abs(dm):.1f} RPM to "
            f"{'shorten high-vibration duration' if dm < 0 else 'improve mixing uniformity'}"
        )
    if abs(dg) > 0.5:
        direction = 'reducing' if dg < 0 else 'extending'
        rationale_parts.append(f"{direction.capitalize()} Granulation Time by {abs(dg):.1f} min")
    if abs(dd) > 0.5:
        direction = 'reducing' if dd < 0 else 'extending'
        rationale_parts.append(f"{direction.capitalize()} Drying Time by {abs(dd):.1f} min")

    if not rationale_parts:
        rationale_parts.append("Batch parameters are close to Golden Signature — minor tuning only")

    dtw_str = f"DTW deviation score={dtw_score:.2f}" if dtw_score else "DTW score unavailable"
    rationale = f"[{dtw_str}] " + "; ".join(rationale_parts) + \
                f". Projected quality gap reduction: {(1 - final_gap)*100:.1f}%."

    # Save to DB
    now = datetime.utcnow().isoformat()
    conn = get_connection()
    rec_id = conn.execute('''
        INSERT INTO recommendations
        (batch_id, parameter_changed, suggested_delta, rationale_text, dtw_deviation_score, created_at)
        VALUES (?,?,?,?,?,?)
    ''', (batch_id, primary_lever, round(primary_delta, 4), rationale,
          round(dtw_score, 4) if dtw_score else None, now)).lastrowid
    conn.commit()
    conn.close()

    return {
        'recommendation_id':  rec_id,
        'batch_id':           batch_id,
        'parameter_changed':  primary_lever,
        'suggested_delta':    round(primary_delta, 4),
        'rationale_text':     rationale,
        'all_deltas': {
            'motor_speed_rpm':   round(dm, 4),
            'granulation_time':  round(dg, 4),
            'drying_time':       round(dd, 4),
        },
        'projected_gap': round(final_gap, 6),
    }


# ---------------------------------------------------------------------------
# 3. Isolation Forest Anomaly Detector
# ---------------------------------------------------------------------------

ANOMALY_FEATURES = ['temperature_c', 'pressure_bar', 'humidity_percent',
                    'motor_speed_rpm', 'compression_force_kn',
                    'flow_rate_lpm', 'power_consumption_kw', 'vibration_mm_s']


def train_isolation_forest() -> IsolationForest:
    """Train on real 14,526-row historical telemetry — establishes genuine normal baseline."""
    conn = get_connection()
    df = pd.read_sql_query("""
        SELECT pt.* FROM process_telemetry pt
        JOIN batches b ON b.batch_id = pt.batch_id
        WHERE b.source = 'historical'
    """, conn)
    conn.close()

    X = df[ANOMALY_FEATURES].dropna().values
    print(f"  Training Isolation Forest on {len(X):,} real telemetry rows…")

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.05,   # expect ~5% anomaly rate
        random_state=42,
        n_jobs=-1
    )
    iso.fit(X)
    joblib.dump(iso, os.path.join(MODEL_DIR, 'isolation_forest.joblib'))
    print(f"  ✓ Isolation Forest trained + saved.")
    return iso


def detect_anomalies(batch_id: str) -> list[dict]:
    """Flag anomalous readings in a batch's telemetry."""
    iso = joblib.load(os.path.join(MODEL_DIR, 'isolation_forest.joblib'))
    df  = _load_telemetry(batch_id)
    if df.empty:
        return []

    X = df[ANOMALY_FEATURES].fillna(0).values
    scores    = iso.score_samples(X)           # lower = more anomalous
    preds     = iso.predict(X)                 # -1 = anomaly, 1 = normal

    flags = []
    now   = datetime.utcnow().isoformat()
    conn  = get_connection()

    for i, (score, pred) in enumerate(zip(scores, preds)):
        if pred == -1:
            phase = df.iloc[i]['phase']
            flag_id = conn.execute('''
                INSERT INTO anomaly_flags (batch_id, anomaly_score, phase, reviewed, created_at)
                VALUES (?,?,?,0,?)
            ''', (batch_id, round(float(score), 6), phase, now)).lastrowid
            flags.append({
                'flag_id':       flag_id,
                'batch_id':      batch_id,
                'time_minute':   int(df.iloc[i]['time_minutes']) if pd.notna(df.iloc[i]['time_minutes']) else i,
                'phase':         phase,
                'anomaly_score': round(float(score), 6),
            })

    conn.commit()
    conn.close()
    return flags


def evaluate_anomaly_detector() -> dict:
    """
    Evaluate Isolation Forest on simulated batches using is_anomaly_injected ground truth.
    Reports honest precision + recall.
    """
    iso = joblib.load(os.path.join(MODEL_DIR, 'isolation_forest.joblib'))
    conn = get_connection()
    sim_batches = pd.read_sql_query(
        "SELECT batch_id, is_anomaly_injected FROM batches WHERE source='simulated'", conn
    )
    conn.close()

    if sim_batches.empty:
        return {'error': 'No simulated batches in DB. Run Phase 4 first.'}

    y_true_all, y_pred_all = [], []

    for _, row in sim_batches.iterrows():
        bid        = row['batch_id']
        is_anomaly = bool(row['is_anomaly_injected'])
        df_t       = _load_telemetry(bid)
        if df_t.empty:
            continue

        X     = df_t[ANOMALY_FEATURES].fillna(0).values
        preds = iso.predict(X)
        # Batch-level: if ANY reading flagged → batch is anomaly
        batch_pred = any(p == -1 for p in preds)
        y_true_all.append(1 if is_anomaly else 0)
        y_pred_all.append(1 if batch_pred else 0)

    if not y_true_all:
        return {'error': 'No telemetry found for simulated batches.'}

    y_true = np.array(y_true_all)
    y_pred = np.array(y_pred_all)

    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    n_true = int(y_true.sum())
    n_pred = int(y_pred.sum())

    return {
        'n_simulated_batches':  len(y_true_all),
        'n_truly_anomalous':    n_true,
        'n_predicted_anomalous': n_pred,
        'precision': round(prec, 4),
        'recall':    round(rec,  4),
        'f1_score':  round(f1,   4),
    }


# ---------------------------------------------------------------------------
# 4. Pareto Dominance Check (auto-run on every new batch)
# ---------------------------------------------------------------------------

def check_pareto_dominance(batch_id: str) -> dict:
    """
    Check if batch_id Pareto-dominates the current Golden Signature.
    If so, create a 'pending' entry in golden_signature_history.
    Called automatically by the pipeline on every processed batch.
    """
    golden_id = _get_active_golden_signature()

    conn = get_connection()
    batch  = pd.read_sql_query("SELECT * FROM batches WHERE batch_id=?",  conn, params=(batch_id,))
    golden = pd.read_sql_query("SELECT * FROM batches WHERE batch_id=?",  conn, params=(golden_id,))
    conn.close()

    if batch.empty or golden.empty:
        return {'is_candidate': False, 'reason': 'Batch or Golden Signature not found'}

    b = batch.iloc[0]
    g = golden.iloc[0]

    DIMS = [
        ('hardness',             1,  'higher is better'),
        ('dissolution_rate',     1,  'higher is better'),
        ('friability',          -1,  'lower is better'),
        ('moisture_content',    -1,  'lower is better'),
        ('avg_power_consumption',-1, 'lower is better'),
    ]

    comparison = []
    at_least_as_good = True
    strictly_better  = False

    for col, sign, note in DIMS:
        bv = b.get(col)
        gv = g.get(col)
        if bv is None or gv is None or pd.isna(bv) or pd.isna(gv):
            at_least_as_good = False
            comparison.append({'dim': col, 'batch': None, 'golden': float(gv) if gv else None, 'dominates': None})
            continue

        bv, gv = float(bv), float(gv)
        b_wins = (sign * bv) >= (sign * gv)
        b_strict = (sign * bv) > (sign * gv)

        if not b_wins:
            at_least_as_good = False
        if b_strict:
            strictly_better = True

        comparison.append({
            'dim': col, 'batch': round(bv, 4), 'golden': round(gv, 4),
            'batch_wins': b_wins, 'note': note
        })

    is_candidate = at_least_as_good and strictly_better

    if is_candidate:
        # Create pending candidate in golden_signature_history
        now = datetime.utcnow().isoformat()
        conn = get_connection()
        conn.execute('''
            INSERT OR IGNORE INTO golden_signature_history
            (batch_id, pareto_set_json, tiebreaker_rule, approved_at, approved_by, status)
            VALUES (?,?,?,NULL,NULL,'pending')
        ''', (batch_id, json.dumps([batch_id]),
              f"Pareto-dominates {golden_id} on all 5 dimensions"))
        conn.commit()
        conn.close()

    return {
        'batch_id':     batch_id,
        'golden_id':    golden_id,
        'is_candidate': is_candidate,
        'comparison':   comparison,
    }


# ---------------------------------------------------------------------------
# Main — run Phase 5
# ---------------------------------------------------------------------------

def run_phase5():
    golden_id = _get_active_golden_signature()
    print(f"\n[Phase 5] Active Golden Signature: {golden_id}")

    # --- DTW Validation ---
    print("\n[Phase 5] Validating DTW (self-comparison should ≈ 0)…")
    validate_dtw_self_comparison(golden_id)

    # --- DTW on a simulated batch ---
    conn = get_connection()
    sim_ids = pd.read_sql_query(
        "SELECT batch_id FROM batches WHERE source='simulated' LIMIT 3", conn
    )['batch_id'].tolist()
    conn.close()

    print(f"\n[Phase 5] DTW scores for simulated batches vs {golden_id}:")
    dtw_results = {}
    for bid in sim_ids:
        r = compute_dtw_deviation(bid, golden_id)
        dtw_results[bid] = r['total_dtw']
        print(f"  {bid}: total_dtw={r['total_dtw']}  | per-phase: {r['per_phase']}")

    # --- Recommendation ---
    print(f"\n[Phase 5] Generating recommendation for {sim_ids[0] if sim_ids else 'N/A'}…")
    if sim_ids:
        rec = generate_recommendation(sim_ids[0], dtw_score=dtw_results.get(sim_ids[0]))
        print(f"  Parameter: {rec['parameter_changed']}")
        print(f"  Delta:     {rec['suggested_delta']}")
        print(f"  Rationale: {rec['rationale_text'][:100]}…")

    # --- Isolation Forest ---
    print("\n[Phase 5] Training Isolation Forest on real telemetry…")
    train_isolation_forest()

    # --- Evaluate on simulated anomalies ---
    print("\n[Phase 5] Evaluating on simulated batches (is_anomaly_injected ground truth)…")
    eval_result = evaluate_anomaly_detector()
    print(f"  Results: {eval_result}")

    if 'precision' in eval_result:
        print(f"\n  Precision: {eval_result['precision']:.4f} | "
              f"Recall: {eval_result['recall']:.4f} | "
              f"F1: {eval_result['f1_score']:.4f}")

    # --- Pareto dominance check on all simulated batches ---
    print(f"\n[Phase 5] Checking Pareto dominance for all simulated batches…")
    n_candidates = 0
    for bid in sim_ids:
        r = check_pareto_dominance(bid)
        if r['is_candidate']:
            n_candidates += 1
            print(f"  ⭐ {bid} is a Golden Signature CANDIDATE!")
    print(f"  {n_candidates} candidates found from {len(sim_ids)} checked batches")

    print("\n  ✓ Phase 5 complete.")


if __name__ == '__main__':
    run_phase5()
