@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title doit
if not exist ".venv\Scripts\python.exe" (
    echo Set up the Python environment first. See agent.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -u server.py --open-browser %*
if errorlevel 1 (
    pause
    exit /b 1
)
