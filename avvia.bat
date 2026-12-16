@echo off
REM Avvio rapido su Windows (serve Python 3.10+ installato)
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv
  call .venv\Scripts\activate
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
streamlit run app.py
pause
