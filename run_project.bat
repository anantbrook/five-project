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

echo Checking project dependencies...
"%VENV_PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :failed

:menu
echo.
echo Shopper Spectrum
echo [1] Launch dashboard
echo [2] Train or refresh model artifacts
echo [3] Open analysis notebook
echo [4] Exit
choice /c 1234 /n /m "Choose an option: "
if errorlevel 4 goto :done
if errorlevel 3 goto :notebook
if errorlevel 2 goto :train
if errorlevel 1 goto :dashboard

:dashboard
"%VENV_PY%" train_models.py --ensure
if errorlevel 1 goto :failed
"%VENV_PY%" -m streamlit run app.py
if errorlevel 1 goto :failed
goto :menu

:train
"%VENV_PY%" train_models.py
if errorlevel 1 goto :failed
pause
goto :menu

:notebook
"%VENV_PY%" -m notebook output\jupyter-notebook\shopper_spectrum_analysis.ipynb
if errorlevel 1 goto :failed
goto :menu

:failed
echo.
echo The command did not complete. Check the message above and confirm you have an internet connection for package installation.
pause
exit /b 1

:done
endlocal
exit /b 0

