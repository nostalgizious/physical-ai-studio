@echo off
setlocal
cd /d "%~dp0..\.."
set "PY=%USERPROFILE%\anaconda3\envs\hackathon\python.exe"
if not exist "%PY%" set "PY=python"
set "PYTHONPATH=%CD%\Tom\src;%PYTHONPATH%"
"%PY%" -m Tom.duplo_auto.gui %*
if errorlevel 1 pause
