"""
Phase 1 — Database Schema + Historical Data Loader
Loads both Excel datasets into SQLite.

Actual Excel columns (verified by inspection):
  Production: Batch_ID, Granulation_Time, Binder_Amount, Drying_Temp, Drying_Time,
              Compression_Force, Machine_Speed, Lubricant_Conc, Moisture_Content,
              Tablet_Weight, Hardness, Friability, Disintegration_Time,
              Dissolution_Rate, Content_Uniformity
  Summary:    Batch_ID, Duration_Minutes, Data_Points, Avg_Temperature,
              Max_Temperature, Avg_Pressure, Max_Compression_Force,
              Avg_Power_Consumption, Max_Motor_Speed, Phases
  Telemetry:  Batch_ID, Time_Minutes, Phase, Temperature_C, Pressure_Bar,
              Humidity_Percent, Motor_Speed_RPM, Compression_Force_kN,
              Flow_Rate_LPM, Power_Consumption_kW, Vibration_mm_s
"""

import sqlite3
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime

DB_PATH   = os.path.join(os.path.dirname(__file__), '..', 'db', 'golden_signature.db')
DATA_DIR  = os.path.join(os.path.dirname(__file__), '..', 'data')


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def f(val):
    """Safe float: returns None for NaN / missing values."""
    if val is None:
        return None
    try:
        v = float(val)
        return None if (isinstance(v, float) and np.isnan(v)) else v
    except (TypeError, ValueError):
        return None


def create_schema():
    conn = get_connection()
    conn.executescript('''
    PRAGMA foreign_keys = OFF;

    CREATE TABLE IF NOT EXISTS batches (
        batch_id               TEXT PRIMARY KEY,
        source                 TEXT    NOT NULL DEFAULT "historical",
        granulation_time       REAL,
        binder_amount          REAL,
        drying_temp            REAL,
        drying_time            REAL,
        compression_force      REAL,
        machine_speed          REAL,
        lubricant_conc         REAL,
        moisture_content       REAL,
        tablet_weight          REAL,
        hardness               REAL,
        friability             REAL,
        disintegration_time    REAL,
        dissolution_rate       REAL,
        content_uniformity     REAL,
        duration_minutes       REAL,
        avg_power_consumption  REAL,
        created_at             TEXT,
        is_anomaly_injected    BOOLEAN DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS process_telemetry (
        reading_id            INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id              TEXT NOT NULL,
        time_minutes          INTEGER,
        phase                 TEXT,
        temperature_c         REAL,
        pressure_bar          REAL,
        humidity_percent      REAL,
        motor_speed_rpm       REAL,
        compression_force_kn  REAL,
        flow_rate_lpm         REAL,
        power_consumption_kw  REAL,
        vibration_mm_s        REAL
    );

    CREATE TABLE IF NOT EXISTS golden_signature_history (
        version_id      INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id        TEXT NOT NULL,
        pareto_set_json TEXT,
        tiebreaker_rule TEXT,
        approved_at     TEXT,
        approved_by     TEXT,
        status          TEXT DEFAULT "pending"
    );

    CREATE TABLE IF NOT EXISTS predictions (
        prediction_id              INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id                   TEXT NOT NULL,
        predicted_hardness         REAL,
        predicted_dissolution_rate REAL,
        predicted_friability       REAL,
        model_version              TEXT,
        shap_summary_json          TEXT,
        created_at                 TEXT
    );

    CREATE TABLE IF NOT EXISTS recommendations (
        recommendation_id   INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id            TEXT NOT NULL,
        parameter_changed   TEXT,
        suggested_delta     REAL,
        rationale_text      TEXT,
        dtw_deviation_score REAL,
        created_at          TEXT
    );

    CREATE TABLE IF NOT EXISTS decision_log (
        log_id             INTEGER PRIMARY KEY AUTOINCREMENT,
        recommendation_id  INTEGER NOT NULL,
        action             TEXT,
        operator_note      TEXT,
        logged_at          TEXT
    );

    CREATE TABLE IF NOT EXISTS anomaly_flags (
        flag_id       INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id      TEXT NOT NULL,
        anomaly_score REAL,
        phase         TEXT,
        reviewed      BOOLEAN DEFAULT 0,
        created_at    TEXT
    );
    ''')
    conn.commit()
    conn.close()
    print("  ✓ Schema created.")


def load_production_data(prod_file: str, summary_df: pd.DataFrame) -> int:
    """Load 60-row outcomes + merge duration/power from summary."""
    prod_df = pd.read_excel(prod_file)

    # Merge Duration_Minutes and Avg_Power_Consumption
    merge_cols = summary_df[['Batch_ID', 'Duration_Minutes', 'Avg_Power_Consumption']]
    merged = pd.merge(prod_df, merge_cols, on='Batch_ID', how='left')

    now = datetime.utcnow().isoformat()
    conn = get_connection()
    inserted = 0

    SQL = '''
        INSERT OR REPLACE INTO batches
        (batch_id, source,
         granulation_time, binder_amount, drying_temp, drying_time,
         compression_force, machine_speed, lubricant_conc, moisture_content,
         tablet_weight, hardness, friability, disintegration_time,
         dissolution_rate, content_uniformity,
         duration_minutes, avg_power_consumption,
         created_at, is_anomaly_injected)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    '''

    for _, row in merged.iterrows():
        vals = (
            str(row['Batch_ID']), 'historical',
            f(row.get('Granulation_Time')),
            f(row.get('Binder_Amount')),
            f(row.get('Drying_Temp')),
            f(row.get('Drying_Time')),
            f(row.get('Compression_Force')),
            f(row.get('Machine_Speed')),
            f(row.get('Lubricant_Conc')),
            f(row.get('Moisture_Content')),
            f(row.get('Tablet_Weight')),
            f(row.get('Hardness')),
            f(row.get('Friability')),
            f(row.get('Disintegration_Time')),
            f(row.get('Dissolution_Rate')),
            f(row.get('Content_Uniformity')),
            f(row.get('Duration_Minutes')),
            f(row.get('Avg_Power_Consumption')),
            now, 0
        )
        try:
            conn.execute(SQL, vals)
            inserted += 1
        except Exception as e:
            print(f"    WARNING batch {row.get('Batch_ID')}: {e}")

    conn.commit()
    conn.close()
    return inserted


def load_telemetry_data(telemetry_file: str) -> int:
    """Load minute-level readings from each batch sheet."""
    xl = pd.ExcelFile(telemetry_file)
    batch_sheets = [s for s in xl.sheet_names if s.lower() != 'summary']
    print(f"    Processing {len(batch_sheets)} batch sheets…")

    SQL = '''
        INSERT INTO process_telemetry
        (batch_id, time_minutes, phase,
         temperature_c, pressure_bar, humidity_percent,
         motor_speed_rpm, compression_force_kn, flow_rate_lpm,
         power_consumption_kw, vibration_mm_s)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
    '''

    conn = get_connection()
    total = 0

    for sheet in batch_sheets:
        df = xl.parse(sheet)
        rows = [
            (
                str(r['Batch_ID']),
                int(r['Time_Minutes'])       if pd.notna(r.get('Time_Minutes'))       else None,
                str(r['Phase']).strip()       if pd.notna(r.get('Phase'))              else None,
                f(r.get('Temperature_C')),
                f(r.get('Pressure_Bar')),
                f(r.get('Humidity_Percent')),
                f(r.get('Motor_Speed_RPM')),
                f(r.get('Compression_Force_kN')),
                f(r.get('Flow_Rate_LPM')),
                f(r.get('Power_Consumption_kW')),
                f(r.get('Vibration_mm_s')),
            )
            for _, r in df.iterrows()
        ]
        conn.executemany(SQL, rows)
        total += len(rows)

    conn.commit()
    conn.close()
    return total


def validate_data():
    conn = get_connection()
    n_batches  = conn.execute("SELECT COUNT(*) FROM batches WHERE source='historical'").fetchone()[0]
    n_telem    = conn.execute("SELECT COUNT(*) FROM process_telemetry").fetchone()[0]
    null_power = conn.execute(
        "SELECT COUNT(*) FROM batches WHERE avg_power_consumption IS NULL AND source='historical'"
    ).fetchone()[0]
    # Orphan telemetry (batch_id not in batches)
    orphans = conn.execute('''
        SELECT COUNT(DISTINCT pt.batch_id)
        FROM process_telemetry pt
        WHERE NOT EXISTS (SELECT 1 FROM batches b WHERE b.batch_id = pt.batch_id)
    ''').fetchone()[0]
    conn.close()

    print(f"\n{'='*54}")
    print(f"  Batches loaded:           {n_batches:>5}   (expected: 60)")
    print(f"  Telemetry rows loaded:    {n_telem:>5}   (expected: ~14,526)")
    print(f"  Batches missing power:    {null_power:>5}   (expected: 0)")
    print(f"  Orphan telemetry IDs:     {orphans:>5}   (expected: 0)")
    ok = n_batches == 60 and n_telem >= 14000 and null_power == 0 and orphans == 0
    print(f"  Result: {'✓ PASS — Phase 1 complete!' if ok else '✗ FAIL — see warnings above'}")
    print(f"{'='*54}")
    return ok


def run_phase1():
    prod_file      = os.path.join(DATA_DIR, '_h_batch_production_data.xlsx')
    telemetry_file = os.path.join(DATA_DIR, '_h_batch_process_data.xlsx')

    if not os.path.exists(prod_file):
        print(f"ERROR: {prod_file} not found — place Excel files in data/")
        return False

    print("\n[Phase 1] Creating schema…")
    create_schema()

    print("\n[Phase 1] Loading summary sheet…")
    summary_df = pd.read_excel(telemetry_file, sheet_name='Summary')

    print("\n[Phase 1] Loading production outcomes (batches table)…")
    n = load_production_data(prod_file, summary_df)
    print(f"  → {n} batches inserted")

    print("\n[Phase 1] Loading telemetry (process_telemetry table)…")
    n_t = load_telemetry_data(telemetry_file)
    print(f"  → {n_t} readings inserted")

    return validate_data()


if __name__ == '__main__':
    db_dir = os.path.dirname(DB_PATH)
    os.makedirs(db_dir, exist_ok=True)
    # Fresh run: drop old DB
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print("  (Dropped existing DB for fresh load)")
    ok = run_phase1()
    sys.exit(0 if ok else 1)
