@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo MusicFestival Posters - start application
echo ============================================

where py >nul 2>nul
if errorlevel 1 (
    echo ERROR: Python launcher 'py' was not found.
    echo Install Python 3.11 or newer from https://www.python.org/downloads/
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3 -m venv .venv
    if errorlevel 1 goto error
)

echo Installing or checking dependencies...
.venv\Scripts\python.exe -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto error

echo Starting app. Open http://127.0.0.1:7860 in your browser.
.venv\Scripts\python.exe app.py
if errorlevel 1 goto error

goto end

:error
echo.
echo Startup failed. Read the error message above.
pause
exit /b 1

:end
endlocal
