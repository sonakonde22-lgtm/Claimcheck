#!/usr/bin/env bash
# Mac / Linux: install everything and run the project once.   Usage: bash setup_and_run.sh
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
python run_pipeline.py
python -m pytest -q
echo ""
echo "Done. Start the app:  source .venv/bin/activate && streamlit run app.py"
