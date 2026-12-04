"""Entrypoint for Streamlit Community Cloud (main file path: deploy/streamlit-cloud/streamlit_app.py).

Community Cloud looks for a requirements file next to the entrypoint first, so this folder's
requirements.txt (CPU-only torch) is used instead of the root one. The app itself is ../../app.py.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app import main  # noqa: E402

main()
