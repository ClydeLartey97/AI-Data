@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0measure_pc.ps1"
exit /b %ERRORLEVEL%
