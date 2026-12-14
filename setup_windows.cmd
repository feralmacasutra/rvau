@echo off
rem Double-click this file (or run it from cmd) to set up RVAU on Windows.
rem Pass -InstallPrereqs to also install Python 3.12, Git and FFmpeg via winget.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_windows.ps1" %*
echo.
pause
