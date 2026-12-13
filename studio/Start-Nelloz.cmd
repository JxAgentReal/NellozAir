@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "NELLOZ_PYTHON="
set "NELLOZ_PY_ARGS="
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=0"
set "PYLAUNCHER_ALLOW_INSTALL="
set "PYLAUNCHER_ALWAYS_INSTALL="
set "PYLAUNCHER_DRYRUN="
set "PYLAUNCHER_DEBUG="
pushd "%~dp0" || goto folder_error
if not exist "nelloz.py" goto incomplete

where.exe py.exe >nul 2>&1
if not errorlevel 1 (
    py.exe -3 -I -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>&1
    if not errorlevel 1 goto use_launcher
)
for /f "delims=" %%P in ('where.exe python.exe 2^>nul') do (
    call :probe "%%P"
    if defined NELLOZ_PYTHON goto menu
)
echo Kein installiertes Python 3.10 oder neuer gefunden.
echo Installiere Python bei Bedarf selbst oder nutze ein vorhandenes python.exe.
echo PowerShell im entpackten Ordner: ^& 'C:\Pfad\zu\python.exe' -X utf8 .\nelloz.py
set "RESULT=2"
goto close

:probe
rem Skip the Windows Store fallback alias when no real interpreter was found.
if /i "%~1"=="%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe" exit /b 1
"%~1" -I -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>&1
if errorlevel 1 exit /b 1
set "NELLOZ_PYTHON=%~1"
exit /b 0

:use_launcher
set "NELLOZ_PYTHON=py.exe"
set "NELLOZ_PY_ARGS=-3"
:menu
echo.
echo Nelloz Neural Language
echo 1  Tastatur starten
echo 2  Offline-Demo
echo 3  Selbsttest
echo 4  Trainingsstudio
echo 5  Ende
echo 6  Neural Flow
choice /c 123456 /n /m "Auswahl [1-6]: "
if errorlevel 255 goto choice_error
if errorlevel 6 goto flow
if errorlevel 5 goto done
if errorlevel 4 goto studio
if errorlevel 3 goto tests
if errorlevel 2 goto demo
if errorlevel 1 goto keyboard
goto done

:keyboard
"%NELLOZ_PYTHON%" %NELLOZ_PY_ARGS% -B -X utf8 "nelloz.py"
goto result
:demo
"%NELLOZ_PYTHON%" %NELLOZ_PY_ARGS% -B -X utf8 "adapter.py" --demo
goto result
:studio
if exist "studio.local.json" (
    "%NELLOZ_PYTHON%" %NELLOZ_PY_ARGS% -B -X utf8 "studio.py" --local-config "studio.local.json"
    goto result
)
"%NELLOZ_PYTHON%" %NELLOZ_PY_ARGS% -B -X utf8 "studio.py"
goto result
:flow
"%NELLOZ_PYTHON%" %NELLOZ_PY_ARGS% -B -X utf8 -m nelloz_flow.server
goto result
:tests
"%NELLOZ_PYTHON%" %NELLOZ_PY_ARGS% -B -X utf8 -m unittest -v
:result
if not errorlevel 1 goto menu
set "RESULT=%ERRORLEVEL%"
echo Nelloz ist mit Fehlercode %RESULT% beendet. Siehe Meldung oben.
goto close

:choice_error
echo Auswahl konnte nicht gelesen werden. PowerShell: py -3 -X utf8 .\nelloz.py
set "RESULT=2"
goto close

:incomplete
echo nelloz.py fehlt. Bitte das ZIP vollstaendig in einen Ordner entpacken.
set "RESULT=2"
goto close

:done
popd
exit /b 0

:close
pause
popd
exit /b %RESULT%

:folder_error
echo Der Programmordner konnte nicht geoeffnet werden.
pause
exit /b 2
