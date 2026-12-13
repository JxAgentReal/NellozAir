@echo off
setlocal
set "PYTHONUTF8=1"
set "NLPY=%~dp0personal-13\.venv\Scripts\python.exe"
if /I "%~1"=="setup" (
    powershell.exe -NoProfile -File "%~dp0setup.ps1"
    exit /b
)
if not exist "%NLPY%" (
    echo Run setup.ps1 first.
    exit /b 1
)
if /I "%~1"=="studio" (
    "%NLPY%" -B "%~dp0studio\studio.py" --local-config "%~dp0studio\studio.example.json" --no-browser
    exit /b
)
if /I "%~1"=="setup-stt" (
    "%NLPY%" -m pip install -r "%~dp0NellozAir-FastPath\requirements-stt.txt"
    if errorlevel 1 exit /b 1
    "%NLPY%" -B "%~dp0NellozAir-FastPath\speech_setup.py"
    exit /b
)
if /I "%~1"=="setup-lfm" (
    "%NLPY%" -B "%~dp0NellozAir-FastPath\model_setup.py"
    exit /b
)
"%NLPY%" -B "%~dp0NellozAir-FastPath\start.py" %*

