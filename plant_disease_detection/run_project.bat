@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Install Python 3.11 or 3.12 and enable Add Python to PATH.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv
  if errorlevel 1 py -3.12 -m venv .venv
  if errorlevel 1 goto :failed
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 goto :failed
python -m pip install -r requirements.txt
if errorlevel 1 goto :failed
if not exist "models\best_model.keras" (
  echo Train in notebooks\plant_disease_detection.ipynb before starting the app.
  start "" "https://colab.research.google.com/"
  pause
  exit /b 0
)
python -m streamlit run app.py
if errorlevel 1 goto :failed
exit /b 0
:failed
echo Setup or launch failed. Review the error above.
pause
exit /b 1
