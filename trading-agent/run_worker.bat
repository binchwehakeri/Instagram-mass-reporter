@echo off
rem Starts the trading worker and restarts it if it ever stops. Double-click to run.
title Trading Worker
cd /d "%~dp0"
call .venv\Scripts\activate.bat
:loop
python -m agent.worker
if %errorlevel%==3 (
  echo This window will close in 10 seconds.
  timeout /t 10 /nobreak >nul
  exit /b
)
echo Worker stopped. Restarting in 30 seconds. Close this window to quit.
timeout /t 30 /nobreak >nul
goto loop
