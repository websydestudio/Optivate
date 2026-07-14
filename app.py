# Root-level app.py — Hugging Face Spaces entry point
# HF requires the Streamlit app entry point to be named app.py at the project root.
# This file simply re-executes the actual dashboard.

import os
import sys

# Add directories to path so imports work correctly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Patch DB and MODEL paths to be relative to repo root
os.environ.setdefault('HF_SPACE_ROOT', os.path.dirname(__file__))

exec(open(os.path.join(os.path.dirname(__file__), 'dashboard', 'app.py')).read())
