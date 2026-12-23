@echo off
chcp 65001 > nul
cd /d "%~dp0"

set "PY_EXE="
if exist "%~dp0venv\Scripts\pythonw.exe" (
    set "PY_EXE=%~dp0venv\Scripts\pythonw.exe"
) else if exist "%~dp0.venv\Scripts\pythonw.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\pythonw.exe"
) else (
    where pythonw.exe > nul 2>&1
    if not errorlevel 1 (
        set "PY_EXE=pythonw.exe"
    ) else if exist "%~dp0venv\Scripts\python.exe" (
        set "PY_EXE=%~dp0venv\Scripts\python.exe"
    ) else if exist "%~dp0.venv\Scripts\python.exe" (
        set "PY_EXE=%~dp0.venv\Scripts\python.exe"
    ) else (
        set "PY_EXE=python.exe"
    )
)

start "" "%PY_EXE%" "%~dp0desktop_app.py"
exit /b 0
