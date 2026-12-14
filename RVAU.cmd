@echo off
rem Double-click to start RVAU.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo RVAU is not installed yet. Double-click setup_windows.cmd first.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" main.py
