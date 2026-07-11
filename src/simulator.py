"""
Phase 4 — Synthetic Real-Time Batch Simulator
==============================================
Generates synthetic batches + minute-level telemetry in the same schema
as the historical data, with configurable anomaly injection.

Key design points (from PRD §4 Feature 3):
  - Sample from real historical parameter distributions (not assumed)
  - Generation cadence sampled from real Duration_Minutes distribution
  - 3 anomaly types: compression_drift, temp_spike, slow_degradation
  - is_anomaly_injected ground truth flag for Isolation Forest eval
  - Telemetry uses same 8 phases, same 11-column schema as real data
"""

import sqlite3
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timedelta

DB_PATH  = os.path.join(os.path.dirname(__file__), '..', 'db', 'golden_signature.db')

PHASES   = ['Preparation', 'Granulation', 'Drying', 'Milling',
            'Blending', 'Compression', 'Coating', 'Quality_Testing']
FEATURES = [
    'granulation_time', 'binder_amount', 'drying_temp', 'drying_time',
    'compression_force', 'machine_speed', 'lubricant_conc', 'moisture_content'
]
OUTCOMES = ['hardness', 'friability', 'disintegration_time', 'dissolution_rate',
            'content_uniformity', 'tablet_weight', 'moisture_content']


def get_connection():
    return sqlite3.connect(DB_PATH)


# ---------------------------------------------------------------------------
# Learn distributions from real historical data
# ---------------------------------------------------------------------------

def _get_historical_stats() -> dict:
    """Compute mean/std for all process params + outcomes from real batches."""
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM batches WHERE source='historical'", conn)

    # Telemetry per-phase means for realistic phase-level signals
    telem = pd.read_sql_query("""
        SELECT phase,
               AVG(temperature_c)         AS avg_temp,      STDDEV_POP(temperature_c)     AS std_temp,
               AVG(pressure_bar)          AS avg_pres,      STDDEV_POP(pressure_bar)       AS std_pres,
               AVG(humidity_percent)      AS avg_hum,       STDDEV_POP(humidity_percent)   AS std_hum,
               AVG(motor_speed_rpm)       AS avg_motor,     STDDEV_POP(motor_speed_rpm)    AS std_motor,
               AVG(compression_force_kn)  AS avg_comp,      STDDEV_POP(compression_force_kn) AS std_comp,
               AVG(flow_rate_lpm)         AS avg_flow,      STDDEV_POP(flow_rate_lpm)      AS std_flow,
               AVG(power_consumption_kw)  AS avg_power,     STDDEV_POP(power_consumption_kw) AS std_power,
               AVG(vibration_mm_s)        AS avg_vib,       STDDEV_POP(vibration_mm_s)     AS std_vib
        FROM process_telemetry
        GROUP BY phase
    """, conn)
    conn.close()

    stats = {
        'batch_params': {},
        'duration': {
            'mean': float(df['duration_minutes'].mean()),
            'std':  float(df['duration_minutes'].std()),
            'min':  float(df['duration_minutes'].min()),
            'max':  float(df['duration_minutes'].max()),
            'values': df['duration_minutes'].dropna().tolist()
        },
        'phase_telem': {}
    }

    for col in FEATURES + OUTCOMES:
        if col in df.columns:
            stats['batch_params'][col] = {
                'mean': float(df[col].mean()),
                'std':  float(df[col].std()),
                'min':  float(df[col].min()),
                'max':  float(df[col].max()),
            }

    for _, row in telem.iterrows():
        phase = row['phase']
        stats['phase_telem'][phase] = {
            'temperature_c':        (row['avg_temp'],  max(row['std_temp'],  0.01)),
            'pressure_bar':         (row['avg_pres'],  max(row['std_pres'],  0.01)),
            'humidity_percent':     (row['avg_hum'],   max(row['std_hum'],   0.01)),
            'motor_speed_rpm':      (row['avg_motor'], max(row['std_motor'], 0.01)),
            'compression_force_kn': (row['avg_comp'],  max(row['std_comp'],  0.01)),
            'flow_rate_lpm':        (row['avg_flow'],  max(row['std_flow'],  0.01)),
            'power_consumption_kw': (row['avg_power'], max(row['std_power'], 0.01)),
            'vibration_mm_s':       (row['avg_vib'],   max(row['std_vib'],   0.01)),
        }

    return stats


# SQLite doesn't have STDDEV_POP built in — we'll compute manually
def _get_historical_stats() -> dict:  # noqa: F811
    conn = get_connection()
    df    = pd.read_sql_query("SELECT * FROM batches WHERE source='historical'", conn)
    telem = pd.read_sql_query("SELECT * FROM process_telemetry", conn)
    conn.close()

    stats = {
        'batch_params': {},
        'duration': {
            'mean':   float(df['duration_minutes'].mean()),
            'std':    float(df['duration_minutes'].std()),
            'values': df['duration_minutes'].dropna().tolist()
        },
        'phase_telem': {}
    }

    for col in FEATURES + OUTCOMES:
        if col in df.columns:
            s = df[col].dropna()
            stats['batch_params'][col] = {
                'mean': float(s.mean()), 'std': float(s.std()),
                'min':  float(s.min()),  'max': float(s.max()),
            }

    telem_cols = ['temperature_c', 'pressure_bar', 'humidity_percent',
                  'motor_speed_rpm', 'compression_force_kn', 'flow_rate_lpm',
                  'power_consumption_kw', 'vibration_mm_s']

    for phase, grp in telem.groupby('phase'):
        stats['phase_telem'][phase] = {}
        for col in telem_cols:
            if col in grp.columns:
                s = grp[col].dropna()
                stats['phase_telem'][phase][col] = (
                    float(s.mean()), max(float(s.std()), 0.01)
                )

    return stats


# ---------------------------------------------------------------------------
# Unique Batch ID Generator
# ---------------------------------------------------------------------------

_sim_counter = [0]

def _next_sim_id() -> str:
    """Return next unique simulated batch ID, using DB count as base."""
    conn = get_connection()
    base = conn.execute(
        "SELECT COUNT(*) FROM batches WHERE source='simulated'"
    ).fetchone()[0]
    conn.close()
    _sim_counter[0] += 1
    return f"SIM{(base + _sim_counter[0]):05d}"


# ---------------------------------------------------------------------------
# Telemetry Generator
# ---------------------------------------------------------------------------

def _generate_telemetry(batch_id: str, duration_minutes: int,
                        stats: dict, anomaly_type: str | None) -> list[tuple]:
    """
    Generate minute-level telemetry for one batch.
    Distributes duration across 8 phases proportionally.
    """
    phase_fractions = [0.06, 0.18, 0.20, 0.10, 0.14, 0.16, 0.10, 0.06]
    phase_durations = [max(1, round(duration_minutes * f)) for f in phase_fractions]

    rows = []
    t = 0

    for phase, phase_dur in zip(PHASES, phase_durations):
        pt = stats['phase_telem'].get(phase, {})

        for minute in range(phase_dur):
            def sample(col, scale=1.0):
                mu, sigma = pt.get(col, (1.0, 0.1))
                return max(0.0, np.random.normal(mu, sigma * scale))

            temp  = sample('temperature_c')
            pres  = sample('pressure_bar')
            hum   = sample('humidity_percent')
            motor = sample('motor_speed_rpm')
            comp  = sample('compression_force_kn')
            flow  = sample('flow_rate_lpm')
            power = sample('power_consumption_kw')
            vib   = sample('vibration_mm_s')

            # ─── Anomaly injection ─────────────────────────────────────
            if anomaly_type == 'compression_drift' and phase == 'Compression':
                # Gradual upward drift in compression force + vibration
                drift = 1.0 + 0.5 * (minute / max(phase_dur, 1))
                comp  *= drift
                vib   *= (1.0 + 0.8 * (minute / max(phase_dur, 1)))
                power *= (1.0 + 0.3 * (minute / max(phase_dur, 1)))

            elif anomaly_type == 'temp_spike' and phase == 'Drying':
                # Sudden temperature spike in the middle of drying
                if phase_dur // 3 <= minute <= phase_dur // 2:
                    temp  *= 1.4
                    power *= 1.2

            elif anomaly_type == 'slow_degradation':
                # Slow increase in vibration + power across all phases
                progress = t / max(duration_minutes, 1)
                vib   *= (1.0 + 0.6 * progress)
                power *= (1.0 + 0.4 * progress)

            rows.append((
                batch_id, t, phase,
                round(temp, 4), round(pres, 4), round(hum, 4),
                round(motor, 4), round(comp, 4), round(flow, 4),
                round(power, 4), round(vib, 4)
            ))
            t += 1

    return rows


# ---------------------------------------------------------------------------
# Batch Generator
# ---------------------------------------------------------------------------

def generate_batch(stats: dict, anomaly_type: str | None = None,
                   speed_multiplier: float = 1.0) -> dict:
    """
    Generate one synthetic batch record + its telemetry.
    Returns dict with batch metadata + telemetry rows.
    """
    batch_id = _next_sim_id()
    now = datetime.utcnow().isoformat()

    # Sample process params from historical distributions
    bp = stats['batch_params']
    def sp(col):
        s = bp.get(col, {'mean': 1.0, 'std': 0.1, 'min': 0.0, 'max': 999.0})
        val = np.random.normal(s['mean'], s['std'])
        return round(float(np.clip(val, s['min'], s['max'])), 4)

    # Sample duration from real distribution (with demo-speed multiplier)
    raw_dur = float(np.random.choice(stats['duration']['values']))
    duration = max(10, int(raw_dur / speed_multiplier))

    batch_record = (
        batch_id, 'simulated',
        sp('granulation_time'), sp('binder_amount'), sp('drying_temp'),
        sp('drying_time'), sp('compression_force'), sp('machine_speed'),
        sp('lubricant_conc'), sp('moisture_content'),
        sp('tablet_weight'),
        None, None, None, None, None,  # quality outcomes: null until measured
        float(duration), None,         # duration_minutes, avg_power (computed after)
        now, 1 if anomaly_type else 0
    )

    telem_rows = _generate_telemetry(batch_id, duration, stats, anomaly_type)

    # Compute avg_power from generated telemetry
    if telem_rows:
        avg_power = round(np.mean([r[9] for r in telem_rows]), 4)
    else:
        avg_power = None

    return {
        'batch_id': batch_id,
        'batch_record': batch_record,
        'avg_power': avg_power,
        'telem_rows': telem_rows,
        'anomaly_type': anomaly_type,
        'is_anomaly': bool(anomaly_type),
    }


# ---------------------------------------------------------------------------
# Insert into DB
# ---------------------------------------------------------------------------

def _insert_batch(batch_data: dict, conn):
    rec = list(batch_data['batch_record'])
    rec[17] = batch_data['avg_power']  # fill in avg_power_consumption

    conn.execute('''
        INSERT OR REPLACE INTO batches
        (batch_id, source,
         granulation_time, binder_amount, drying_temp, drying_time,
         compression_force, machine_speed, lubricant_conc, moisture_content,
         tablet_weight, hardness, friability, disintegration_time,
         dissolution_rate, content_uniformity,
         duration_minutes, avg_power_consumption,
         created_at, is_anomaly_injected)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    ''', rec)

    conn.executemany('''
        INSERT INTO process_telemetry
        (batch_id, time_minutes, phase,
         temperature_c, pressure_bar, humidity_percent,
         motor_speed_rpm, compression_force_kn, flow_rate_lpm,
         power_consumption_kw, vibration_mm_s)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
    ''', batch_data['telem_rows'])


def emit_batches(count: int = 5, anomaly_rate: float = 0.2,
                 speed_multiplier: float = 10.0) -> list[str]:
    """
    Generate `count` synthetic batches, insert into DB.
    anomaly_rate: fraction of batches with injected anomalies.
    Returns list of created batch_ids.
    """
    ANOMALY_TYPES = ['compression_drift', 'temp_spike', 'slow_degradation']

    print(f"\n[Simulator] Learning distributions from historical data…")
    stats = _get_historical_stats()
    print(f"  Duration stats: mean={stats['duration']['mean']:.1f}min, "
          f"std={stats['duration']['std']:.1f}min "
          f"(sampled from {len(stats['duration']['values'])} real batches)")

    conn = get_connection()
    batch_ids = []
    n_anomaly = 0

    for i in range(count):
        inject = None
        if np.random.random() < anomaly_rate:
            inject = np.random.choice(ANOMALY_TYPES)
            n_anomaly += 1

        bd = generate_batch(stats, anomaly_type=inject, speed_multiplier=speed_multiplier)
        _insert_batch(bd, conn)
        batch_ids.append(bd['batch_id'])

        if (i + 1) % 5 == 0 or count <= 10:
            anom_str = f" [ANOMALY: {inject}]" if inject else ""
            print(f"  Generated {bd['batch_id']}: duration={len(bd['telem_rows'])}min, "
                  f"avg_power={bd['avg_power']:.2f}kW{anom_str}")

    conn.commit()
    conn.close()

    print(f"\n  ✓ {count} batches emitted ({n_anomaly} with injected anomalies)")
    return batch_ids


def run_phase4(count: int = 10, anomaly_rate: float = 0.3) -> list[str]:
    print("\n[Phase 4] Starting Synthetic Batch Simulator…")
    ids = emit_batches(count=count, anomaly_rate=anomaly_rate, speed_multiplier=10.0)

    # Verify they landed in the DB
    conn = get_connection()
    n_sim = conn.execute("SELECT COUNT(*) FROM batches WHERE source='simulated'").fetchone()[0]
    n_sim_telem = conn.execute(
        "SELECT COUNT(*) FROM process_telemetry pt "
        "JOIN batches b ON b.batch_id=pt.batch_id WHERE b.source='simulated'"
    ).fetchone()[0]
    conn.close()

    print(f"\n  DB state after Phase 4:")
    print(f"  Simulated batches:  {n_sim}")
    print(f"  Simulated telemetry rows: {n_sim_telem}")
    print(f"\n  ✓ Phase 4 complete.")
    return ids


if __name__ == '__main__':
    np.random.seed(42)
    run_phase4(count=10, anomaly_rate=0.3)
