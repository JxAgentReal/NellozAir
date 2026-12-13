@echo off
setlocal EnableExtensions
set "PYTHONUTF8=1"
if /i "%~1"=="setup-context" (
  if not exist "%~dp0.venv\Scripts\python.exe" py -3.13 -m venv "%~dp0.venv"
  if not exist "%~dp0.venv\Scripts\python.exe" exit /b 1
  "%~dp0.venv\Scripts\python.exe" -m pip install -r "%~dp0requirements-context.txt"
  exit /b
)
if /i "%~1"=="setup-lfm" (
  call "%~dp0nelloz.cmd" %*
  exit /b
)
if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" -B "%~dp0start.py" %*
  exit /b
)
call "%~dp0nelloz.cmd" %*
