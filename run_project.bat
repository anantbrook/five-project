@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "VENV_PY=%CD%\.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo Creating a project-local Python environment...
    where py >nul 2>nul
    if not errorlevel 1 py -3 -m venv .venv
    if not exist "%VENV_PY%" (
        where python >nul 2>nul
        if errorlevel 1 (
            echo Python 3.10 or newer was not found. Install Python, then run this file again.
            pause
            exit /b 1
        )
        python -m venv .venv
    )
    if not exist "%VENV_PY%" goto :failed
)

"%VENV_PY%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 (
    echo This project requires Python 3.10 or newer.
    pause
    exit /b 1
)

if not exist "%CD%\online_retail.csv" (
    echo online_retail.csv was not found beside run_project.bat.
    echo Put the project data file in this folder, then run this launcher again.
    pause
    exit /b 1
)

echo Checking project dependencies...
"%VENV_PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :failed

echo.
echo Shopper Spectrum
echo Preparing segmentation and recommendation models when needed...
"%VENV_PY%" train_models.py --ensure
if errorlevel 1 goto :failed
echo.
echo Starting the Shopper Spectrum dashboard. Keep this window open while using the app.
"%VENV_PY%" -m streamlit run app.py
if errorlevel 1 goto :failed
endlocal
exit /b 0

:failed
echo.
echo The command did not complete. Check the message above and confirm you have an internet connection for package installation.
pause
exit /b 1
