@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PY=%HFUT_B_PYTHON%"
if not defined PY if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "%~dp0wxc-HFUT-B\.venv\Scripts\python.exe" set "PY=%~dp0wxc-HFUT-B\.venv\Scripts\python.exe"
if not defined PY if exist "%~dp0..\.venv\Scripts\python.exe" set "PY=%~dp0..\.venv\Scripts\python.exe"
if not defined PY set "PY=python"
pushd "%~dp0wxc-HFUT-B" || exit /b 1
"%PY%" -B "challenge\app.py" %*
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" (
    echo Launch failed. Check Python 3.11 and framework_B\README.md.
    if "%~1"=="" pause
)
exit /b %RC%
