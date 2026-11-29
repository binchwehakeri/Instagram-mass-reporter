@echo off
rem Starts the trading worker and restarts it if it ever stops. Double-click to run.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
:loop
python -m agent.worker
echo Worker stopped. Restarting in 30 seconds. Close this window to quit.
timeout /t 30 /nobreak >nul
goto loop
