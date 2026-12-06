@echo off
setlocal
set "PY=%USERPROFILE%\anaconda3\envs\hackathon\python.exe"
if not exist "%PY%" set "PY=python"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
"%PY%" -m perception.inspection.app %*
if errorlevel 1 pause
