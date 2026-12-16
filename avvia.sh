#!/usr/bin/env bash
# Avvio rapido su macOS / Linux (serve Python 3.10+)
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
else
  source .venv/bin/activate
fi
streamlit run app.py
