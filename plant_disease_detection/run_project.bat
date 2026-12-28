@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python 3.11 or 3.12 is required for TensorFlow. Install it and enable Add Python to PATH.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    py -3.11 -m venv .venv
  ) else (
    py -3.12 -c "import sys" >nul 2>nul
    if errorlevel 1 (
      echo Install Python 3.11 or 3.12. TensorFlow does not support the installed Python 3.14 runtime here.
      goto :failed
    )
    py -3.12 -m venv .venv
  )
  if errorlevel 1 goto :failed
)
call ".venv\Scripts\activate.bat"
python -c "import sys; assert sys.version_info[:2] in ((3, 11), (3, 12)), 'Use Python 3.11 or 3.12'"
if errorlevel 1 goto :failed
python -c "import tensorflow, streamlit, nbconvert" >nul 2>nul
if errorlevel 1 (
  python -m pip install --upgrade pip
  if errorlevel 1 goto :failed
  python -m pip install -r requirements.txt
  if errorlevel 1 goto :failed
)
if /I not "%~1"=="--retrain" if exist "models\best_model.keras" if exist "models\class_names.json" goto :launch
if not exist "..\PlantVillage" (
  echo Dataset folder not found. Place PlantVillage beside this project folder.
  goto :failed
)
echo Training SmallCNN, MobileNetV2, and EfficientNetB0. This can take a while.
python -m jupyter nbconvert --to notebook --execute "notebooks\plant_disease_detection.ipynb" --output "training_run.ipynb" --output-dir "outputs" --ExecutePreprocessor.timeout=-1
if errorlevel 1 goto :failed
if not exist "models\best_model.keras" (
  echo Training finished without exporting models\best_model.keras.
  goto :failed
)
if not exist "models\class_names.json" (
  echo Training finished without exporting models\class_names.json.
  goto :failed
)
:launch
echo Starting the Streamlit app. Close this window to stop it.
python -m streamlit run app.py
if errorlevel 1 goto :failed
exit /b 0
:failed
echo Setup or launch failed. Review the error above.
pause
exit /b 1
