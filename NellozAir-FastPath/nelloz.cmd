@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=0"
if /i "%~1"=="setup" (
  py -3 -m pip install --target "%~dp0.deps" -r "%~dp0requirements.txt"
  exit /b
)
if /i "%~1"=="setup-lfm" (
  py -3 -B "%~dp0model_setup.py"
  exit /b
)
if /i "%~1"=="setup-stt" (
  py -3 -m pip install --target "%~dp0.deps" -r "%~dp0requirements-stt.txt"
  if errorlevel 1 exit /b 1
  py -3 -B "%~dp0speech_setup.py"
  exit /b
)
py -3 -B "%~dp0start.py" %*
