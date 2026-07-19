@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop_virtual_camera.ps1" %*
