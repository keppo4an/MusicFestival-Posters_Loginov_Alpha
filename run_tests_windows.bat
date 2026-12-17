@echo off
setlocal
set "PROJECT_DIR=%~dp0MusicFestival_Posters_GitHub_READY"
if not exist "%PROJECT_DIR%\run_tests_windows.bat" (
  echo ERROR: project folder was not found:
  echo %PROJECT_DIR%
  pause
  exit /b 1
)
call "%PROJECT_DIR%\run_tests_windows.bat"
endlocal
