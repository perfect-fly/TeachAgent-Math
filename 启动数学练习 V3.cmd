@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv - see README.md
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -B -X utf8 scripts\start_v3.py
if errorlevel 1 pause
