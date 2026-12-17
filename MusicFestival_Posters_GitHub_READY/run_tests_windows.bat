@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run start_windows.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe -m unittest test_search -v
pause
endlocal
