@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Users\Public\gesture-venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [x] Python not found: %PY%
    echo     See README.md section 1, or edit PY in this file.
    pause
    exit /b 1
)
"%PY%" -B main.py --demo %*
if errorlevel 1 pause
