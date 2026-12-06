#!/usr/bin/env bash
# One-click launcher for macOS / Linux.
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Install Python 3.10+ from https://www.python.org/downloads/"; exit 1; }
[ -d .venv ] || { echo "Setting up for the first time..."; python3 -m venv .venv; }
source .venv/bin/activate
python -m pip install -q -r requirements.txt || exit 1
[ -f .env ] || echo "NOTE: no .env file. Paste a Gemini key in the sidebar or choose 'NLP only'. Free key: https://aistudio.google.com/apikey"
python -m streamlit run app.py
