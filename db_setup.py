import sqlite3
import pandas as pd
import os
import json

DB_NAME = 'golden_signature.db'

def setup_database():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # Create batches table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS batches (
        batch_id TEXT PRIMARY KEY,
        source TEXT,
        granulation_time REAL,
        binder_amount REAL,
        drying_temp REAL,
        drying_time REAL,
        compression_force REAL,
        machine_speed REAL,
        lubricant_conc REAL,
        moisture_content REAL,
        tablet_weight REAL,
        hardness REAL,
        friability REAL,
        disintegration_time REAL,
        dissolution_rate REAL,
        content_uniformity REAL,
        duration_minutes REAL,
        avg_power_consumption REAL,
        created_at TEXT,
        is_anomaly_injected BOOLEAN
    )
    ''')

    # Create process_telemetry table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS process_telemetry (
        reading_id INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id TEXT,
        time_minutes INTEGER,
        phase TEXT,
        temperature_c REAL,
        pressure_bar REAL,
        humidity_percent REAL,
        motor_speed_rpm REAL,
        compression_force_kn REAL,
        flow_rate_lpm REAL,
        power_consumption_kw REAL,
        vibration_mm_s REAL,
        FOREIGN KEY (batch_id) REFERENCES batches (batch_id)
    )
    ''')

    # Create golden_signature_history table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS golden_signature_history (
        version_id INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id TEXT,
        pareto_set_json TEXT,
        tiebreaker_rule TEXT,
        approved_at TEXT,
        approved_by TEXT,
        status TEXT,
        FOREIGN KEY (batch_id) REFERENCES batches (batch_id)
    )
    ''')

    # Create predictions table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS predictions (
        prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id TEXT,
        predicted_hardness REAL,
        predicted_dissolution_rate REAL,
        predicted_friability REAL,
        model_version TEXT,
        shap_summary_json TEXT,
        created_at TEXT,
        FOREIGN KEY (batch_id) REFERENCES batches (batch_id)
    )
    ''')

    # Create recommendations table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS recommendations (
        recommendation_id INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id TEXT,
        parameter_changed TEXT,
        suggested_delta REAL,
        rationale_text TEXT,
        dtw_deviation_score REAL,
        created_at TEXT,
        FOREIGN KEY (batch_id) REFERENCES batches (batch_id)
    )
    ''')

    # Create decision_log table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS decision_log (
        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
        recommendation_id INTEGER,
        action TEXT,
        operator_note TEXT,
        logged_at TEXT,
        FOREIGN KEY (recommendation_id) REFERENCES recommendations (recommendation_id)
    )
    ''')

    # Create anomaly_flags table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS anomaly_flags (
        flag_id INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id TEXT,
        anomaly_score REAL,
        phase TEXT,
        reviewed BOOLEAN,
        created_at TEXT,
        FOREIGN KEY (batch_id) REFERENCES batches (batch_id)
    )
    ''')

    conn.commit()
    conn.close()

def load_historical_data():
    conn = sqlite3.connect(DB_NAME)
    
    # Load production outcomes
    production_df = pd.read_excel('_h_batch_production_data.xlsx')
    
    # Rename columns to match db schema where necessary (Assuming exact match from excel headers to db isn't 1:1, we should map them or let pandas do it if it matches)
    # Based on TRD: 
    # Batch_ID -> batch_id
    # We will just iterate and insert for now, assuming standard column names.
    
    # Load process telemetry summary for duration and avg power
    summary_df = pd.read_excel('_h_batch_process_data.xlsx', sheet_name='Summary')
    
    # Merge outcome and summary
    merged_batches = pd.merge(production_df, summary_df, on='Batch_ID', how='inner')
    
    for _, row in merged_batches.iterrows():
        # Map rows carefully (we will inspect the excel files first to get exact columns, so this is a placeholder)
        pass

    conn.close()

if __name__ == '__main__':
    setup_database()
    print("Database schema created successfully.")
