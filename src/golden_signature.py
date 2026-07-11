"""
Phase 2 — Golden Signature Discovery
=====================================
Steps:
  1. Load merged batch data from SQLite (outcomes + summary stats)
  2. K-Means clustering on 8 process parameters (normalized)
  3. Full Pareto-front computation on 5 dimensions:
       Hardness↑, Dissolution_Rate↑, Friability↓ (inverted),
       Moisture_Content↓ (inverted), Avg_Power_Consumption↓ (inverted)
  4. Transparent tiebreaker within Pareto set → select Golden Signature
  5. Store result in golden_signature_history with full pareto_set_json

PRD constraint: Pareto front expected ~25/60 batches.
                Tiebreaker rule must be stored, never implicit.
"""

import sqlite3
import pandas as pd
import numpy as np
import json
import os
import sys
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

DB_PATH   = os.path.join(os.path.dirname(__file__), '..', 'db', 'golden_signature.db')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def load_batch_data() -> pd.DataFrame:
    """Load all historical batches with quality outcomes + energy data."""
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM batches WHERE source='historical'",
        conn
    )
    conn.close()
    return df


# ---------------------------------------------------------------------------
# K-Means Clustering
# ---------------------------------------------------------------------------

PROCESS_PARAMS = [
    'granulation_time', 'binder_amount', 'drying_temp', 'drying_time',
    'compression_force', 'machine_speed', 'lubricant_conc', 'moisture_content'
]

def cluster_batches(df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """
    K-Means clustering on 8 normalized process parameters.
    Returns df with a 'cluster' column added.
    """
    X = df[PROCESS_PARAMS].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    df = df.copy()
    df.loc[X.index, 'cluster'] = labels.astype(int)

    # Print cluster summary
    print(f"\n  K-Means ({n_clusters} clusters):")
    for c in range(n_clusters):
        members = df[df['cluster'] == c]
        print(f"    Cluster {c}: {len(members)} batches | "
              f"avg_hardness={members['hardness'].mean():.2f} | "
              f"avg_power={members['avg_power_consumption'].mean():.2f}")

    return df


# ---------------------------------------------------------------------------
# Pareto-Front Computation
# ---------------------------------------------------------------------------

# Objectives: maximise Hardness and Dissolution_Rate; minimise the rest
PARETO_COLS    = ['hardness', 'dissolution_rate', 'friability', 'moisture_content', 'avg_power_consumption']
PARETO_SIGNS   = [1, 1, -1, -1, -1]   # +1 = higher is better, -1 = lower is better


def is_dominated(a: np.ndarray, b: np.ndarray) -> bool:
    """
    Returns True if solution `b` dominates `a`.
    b dominates a iff:
      - b is at least as good on all objectives
      - b is strictly better on at least one
    (values already sign-flipped so higher is always better)
    """
    return np.all(b >= a) and np.any(b > a)


def compute_pareto_front(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full pairwise Pareto dominance check.
    Returns the subset of `df` that is on the Pareto front.
    """
    subset = df[['batch_id'] + PARETO_COLS].dropna()
    vals = subset[PARETO_COLS].values.copy()

    # Apply sign convention: multiply negated objectives by -1 so higher = better
    for i, sign in enumerate(PARETO_SIGNS):
        vals[:, i] *= sign

    n = len(subset)
    on_front = np.ones(n, dtype=bool)

    for i in range(n):
        if not on_front[i]:
            continue
        for j in range(n):
            if i == j or not on_front[j]:
                continue
            if is_dominated(vals[i], vals[j]):
                on_front[i] = False
                break

    pareto_df = subset.iloc[on_front].copy()
    pareto_df['is_pareto'] = True
    return pareto_df


# ---------------------------------------------------------------------------
# Tiebreaker: Select one Golden Signature from the Pareto set
# ---------------------------------------------------------------------------

def select_golden_signature(
    df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    rule: str = 'weighted_score',
    energy_weight: float = 0.5,
    quality_weight: float = 0.5
) -> tuple[str, str]:
    """
    Pick one batch from the Pareto set using a transparent, documented rule.

    Rules:
      - 'weighted_score': normalise objectives, compute weighted sum.
        energy_weight governs avg_power_consumption (lower→better),
        quality_weight governs mean of hardness + dissolution_rate (higher→better).
      - 'cluster_centroid': pick the Pareto batch closest to the centroid of the
        best-quality cluster.

    Returns (winning_batch_id, rule_description_string)
    """
    merged = pd.merge(pareto_df[['batch_id'] + PARETO_COLS], df[['batch_id', 'cluster']], on='batch_id', how='left')

    if rule == 'weighted_score':
        rule_desc = (
            f"weighted_score(energy_weight={energy_weight}, quality_weight={quality_weight}): "
            f"score = quality_weight * norm_mean(Hardness, Dissolution_Rate) "
            f"+ energy_weight * norm(1 - Avg_Power) across Pareto set"
        )

        # Normalise within the Pareto set
        def norm_col(series):
            mn, mx = series.min(), series.max()
            return (series - mn) / (mx - mn + 1e-9)

        merged['norm_hardness']    = norm_col(merged['hardness'])
        merged['norm_dissolution'] = norm_col(merged['dissolution_rate'])
        merged['norm_power']       = 1 - norm_col(merged['avg_power_consumption'])  # lower power → higher score
        merged['quality_score']    = (merged['norm_hardness'] + merged['norm_dissolution']) / 2
        merged['total_score']      = (quality_weight * merged['quality_score'] +
                                      energy_weight  * merged['norm_power'])

        best = merged.loc[merged['total_score'].idxmax()]
        winner = str(best['batch_id'])

    elif rule == 'cluster_centroid':
        rule_desc = "cluster_centroid: Pareto batch closest (Euclidean) to centroid of the best-quality cluster"
        # Best cluster = highest mean hardness
        best_cluster = df.groupby('cluster')['hardness'].mean().idxmax()
        cluster_batches = df[df['cluster'] == best_cluster][['batch_id'] + PROCESS_PARAMS].dropna()
        centroid = cluster_batches[PROCESS_PARAMS].mean().values

        pareto_ids = pareto_df['batch_id'].tolist()
        cands = df[df['batch_id'].isin(pareto_ids)][['batch_id'] + PROCESS_PARAMS].dropna()
        cands = cands.copy()
        cands['dist'] = cands[PROCESS_PARAMS].apply(
            lambda row: np.linalg.norm(row.values - centroid), axis=1
        )
        winner = str(cands.loc[cands['dist'].idxmin(), 'batch_id'])
    else:
        raise ValueError(f"Unknown rule: {rule}")

    return winner, rule_desc


# ---------------------------------------------------------------------------
# Store + Display
# ---------------------------------------------------------------------------

def store_golden_signature(batch_id: str, pareto_df: pd.DataFrame, rule_desc: str) -> int:
    """
    Write winning batch to golden_signature_history with status='active'.
    Archive any previously active signature.
    """
    conn = get_connection()
    now  = datetime.utcnow().isoformat()

    # Archive previous active record
    conn.execute(
        "UPDATE golden_signature_history SET status='archived' WHERE status='active'"
    )

    pareto_ids = pareto_df['batch_id'].tolist()
    version_id = conn.execute(
        '''INSERT INTO golden_signature_history
           (batch_id, pareto_set_json, tiebreaker_rule, approved_at, approved_by, status)
           VALUES (?,?,?,?,?,?)''',
        (batch_id, json.dumps(pareto_ids), rule_desc, now, 'system_phase2', 'active')
    ).lastrowid

    conn.commit()
    conn.close()
    return version_id


def print_golden_signature_summary(batch_id: str, pareto_df: pd.DataFrame, df: pd.DataFrame):
    row = df[df['batch_id'] == batch_id].iloc[0]
    print(f"\n{'='*60}")
    print(f"  🥇 GOLDEN SIGNATURE: {batch_id}")
    print(f"{'='*60}")
    print(f"  Hardness:            {row['hardness']:.3f}")
    print(f"  Dissolution Rate:    {row['dissolution_rate']:.3f}%")
    print(f"  Friability:          {row['friability']:.3f}%")
    print(f"  Moisture Content:    {row['moisture_content']:.3f}%")
    print(f"  Avg Power (real):    {row['avg_power_consumption']:.3f} kW")
    print(f"\n  Pareto front size:   {len(pareto_df)} / 60 batches")
    print(f"{'='*60}")

    # Also show the runner-up mentioned in the PRD (T048)
    if 'T048' in pareto_df['batch_id'].values and batch_id != 'T048':
        t048 = df[df['batch_id'] == 'T048'].iloc[0]
        print(f"\n  ⚡ PRD note — T048 also on Pareto front (lower energy but lower dissolution):")
        print(f"     Dissolution={t048['dissolution_rate']:.3f}% | Power={t048['avg_power_consumption']:.3f} kW")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_phase2(rule: str = 'weighted_score', n_clusters: int = 4) -> dict:
    """Run full Phase 2 pipeline. Returns result dict."""
    print("\n[Phase 2] Loading batch data from SQLite…")
    df = load_batch_data()
    print(f"  Loaded {len(df)} historical batches")

    print("\n[Phase 2] Clustering batches…")
    df = cluster_batches(df, n_clusters=n_clusters)

    print("\n[Phase 2] Computing Pareto front…")
    pareto_df = compute_pareto_front(df)
    print(f"  Pareto front: {len(pareto_df)} batches — {sorted(pareto_df['batch_id'].tolist())}")

    print(f"\n[Phase 2] Selecting Golden Signature (rule='{rule}')…")
    winner, rule_desc = select_golden_signature(df, pareto_df, rule=rule)
    print(f"  → Winner: {winner}")
    print(f"  → Rule: {rule_desc}")

    print("\n[Phase 2] Storing Golden Signature…")
    version_id = store_golden_signature(winner, pareto_df, rule_desc)
    print(f"  → Stored as version_id={version_id}, status='active'")

    print_golden_signature_summary(winner, pareto_df, df)

    return {
        'golden_signature_batch_id': winner,
        'pareto_front_size': len(pareto_df),
        'pareto_ids': sorted(pareto_df['batch_id'].tolist()),
        'tiebreaker_rule': rule_desc,
        'version_id': version_id,
    }


if __name__ == '__main__':
    result = run_phase2(rule='weighted_score', n_clusters=4)
    print(f"\n  ✓ Phase 2 complete.")
