@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo   remove-commerce-overlays  -  perf workbench
echo ==================================================
echo.

rem ---- locate a Python 3 interpreter -------------------------------
set "PY="
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if not defined PY (
  python -c "import sys" >nul 2>nul
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo [ERROR] Python 3 not found in PATH.
  echo         Install Python 3.10+ and make sure "python" or "py" works.
  pause
  exit /b 1
)

for /f "delims=" %%v in ('%PY% -c "import platform;print(platform.python_version())"') do set "PYVER=%%v"
echo [ OK ] Python %PYVER%

rem ---- required package -------------------------------------------
%PY% -c "import psutil" >nul 2>nul
if errorlevel 1 (
  echo [FAIL] Python package "psutil" is missing.
  echo        Run:  %PY% -m pip install -r requirements.txt
  pause
  exit /b 1
)
echo [ OK ] psutil

rem ---- optional package -------------------------------------------
%PY% -c "import matplotlib" >nul 2>nul
if errorlevel 1 (
  echo [WARN] matplotlib missing - charts.png will be skipped.
  echo        Optional:  %PY% -m pip install matplotlib
) else (
  echo [ OK ] matplotlib
)

rem ---- ffmpeg -----------------------------------------------------
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo [WARN] ffmpeg not found in PATH - probe/cut stages will fail.
) else (
  echo [ OK ] ffmpeg
)

rem ---- skill directory --------------------------------------------
set "SKILL_OK="
if defined RCO_SKILL_DIR if exist "%RCO_SKILL_DIR%\scripts\cut.py" set "SKILL_OK=1"
if exist "%USERPROFILE%\.gemini\config\skills\remove-commerce-overlays\scripts\cut.py" set "SKILL_OK=1"
if exist "%USERPROFILE%\.codex\skills\remove-commerce-overlays\scripts\cut.py" set "SKILL_OK=1"
if exist "%USERPROFILE%\.workbuddy\skills\remove-commerce-overlays\scripts\cut.py" set "SKILL_OK=1"

if not defined SKILL_OK (
  echo [WARN] remove-commerce-overlays skill not found.
  echo        Set it before starting, then run this file again:
  echo          set RCO_SKILL_DIR=D:\path\to\remove-commerce-overlays
) else (
  echo [ OK ] skill directory
)

rem ---- workspace videos -------------------------------------------
if not exist *.mp4 (
  echo [WARN] No .mp4 in this folder - the video list stays empty.
)

echo.
echo [START] launching web workbench ... (Ctrl+C to quit)
echo.
%PY% bench\workbench.py %*
if errorlevel 1 pause
