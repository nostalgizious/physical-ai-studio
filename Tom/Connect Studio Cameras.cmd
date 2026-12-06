@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0src\motion\studio_usb.ps1" -Family Cameras %*
if errorlevel 1 pause
