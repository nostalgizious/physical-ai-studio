@echo off
setlocal
set "PY=%USERPROFILE%\anaconda3\envs\hackathon\python.exe"
if not exist "%PY%" set "PY=python"
set "PYTHONPATH=%~dp0src;%~dp0..;%PYTHONPATH%"
"%PY%" -m Tom.held_inspection.viewer %*
if errorlevel 1 pause
