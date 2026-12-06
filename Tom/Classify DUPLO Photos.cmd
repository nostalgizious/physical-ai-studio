@echo off
setlocal
set "PY=%USERPROFILE%\anaconda3\envs\hackathon\python.exe"
if not exist "%PY%" set "PY=python"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
"%PY%" -m perception.datasets.review_views %*
if errorlevel 1 pause
