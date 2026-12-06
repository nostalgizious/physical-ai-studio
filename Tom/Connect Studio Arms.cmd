@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0src\motion\studio_usb.ps1" %*
if errorlevel 1 pause
