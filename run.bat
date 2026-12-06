@echo off
REM One-click launcher for Windows: creates a virtual environment, installs dependencies, starts the app.
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python is not installed. Install Python 3.10+ from https://www.python.org/downloads/ ^(tick "Add Python to PATH"^) and run this again.
  pause
  exit /b 1
)
if not exist .venv (
  echo Setting up for the first time - this takes a minute or two...
  python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install -q -r requirements.txt
if errorlevel 1 (
  echo Installing packages failed. Check your internet connection and try again.
  pause
  exit /b 1
)
if not exist .env (
  echo.
  echo NOTE: no .env file found. You can paste a Gemini API key in the app sidebar, or choose "NLP only" mode.
  echo       Free key: https://aistudio.google.com/apikey
  echo.
)
python -m streamlit run app.py
pause
