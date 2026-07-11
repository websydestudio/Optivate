"""
startup.py — Project entrypoint
Runs Phase 1-5 initialization if the DB is empty, then launches both services.
Used by Render and Streamlit Cloud deployment scripts.
"""
import os
import sys
import subprocess

DB_PATH = os.path.join(os.path.dirname(__file__), 'db', 'golden_signature.db')
SRC     = os.path.join(os.path.dirname(__file__), 'src')

def db_is_ready() -> bool:
    import sqlite3
    if not os.path.exists(DB_PATH):
        return False
    try:
        conn = sqlite3.connect(DB_PATH)
        n = conn.execute("SELECT COUNT(*) FROM batches WHERE source='historical'").fetchone()[0]
        gs = conn.execute("SELECT COUNT(*) FROM golden_signature_history WHERE status='active'").fetchone()[0]
        conn.close()
        return n >= 60 and gs >= 1
    except Exception:
        return False

def run_init():
    print("=== Initializing Golden Signature Engine ===")
    os.makedirs('db', exist_ok=True)
    sys.path.insert(0, SRC)

    print("\n[1/3] Setting up database + loading historical data…")
    import importlib.util as ilu
    def load(name):
        spec = ilu.spec_from_file_location(name, os.path.join(SRC, f'{name}.py'))
        mod  = ilu.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    db  = load('db_setup')
    db.run_phase1()

    print("\n[2/3] Discovering Golden Signature…")
    gs = load('golden_signature')
    gs.run_phase2()

    print("\n[3/3] Training prediction models…")
    m = load('models')
    m.run_phase3()

    print("\n[4/4] Training Isolation Forest…")
    r = load('recommender')
    r.train_isolation_forest()

    print("\n=== Initialization complete ===\n")

if __name__ == '__main__':
    if not db_is_ready():
        run_init()
    else:
        print("DB already initialized — skipping setup.")

    print("Starting Streamlit dashboard on :8501…")
    subprocess.Popen([
        sys.executable, '-m', 'streamlit', 'run',
        'dashboard/app.py',
        '--server.port', '8501',
        '--server.headless', 'true',
    ])

    print("Starting FastAPI on :8000…")
    import uvicorn
    uvicorn.run('api.main:app', host='0.0.0.0', port=8000)
