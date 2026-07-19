@echo off
setlocal
cd /d "%~dp0.."
".venv\Scripts\python.exe" "scripts\run_virtual_5g_fault_campaign.py" %*
exit /b %errorlevel%
