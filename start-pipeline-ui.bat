@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if exist ".venv\Scripts\python.exe" (
    call ".venv\Scripts\activate.bat"
    ".venv\Scripts\python.exe" cli.py serve-ui %*
) else (
    python cli.py serve-ui %*
)
if errorlevel 1 pause
