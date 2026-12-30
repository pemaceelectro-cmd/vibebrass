@echo off
rem Starts the window of VibeBrass, and installs it first if needed.
setlocal
cd /d "%~dp0"
title VibeBrass

if exist ".venv\Scripts\python.exe" goto start
echo VibeBrass is not installed yet.
call .\install.bat nopause
if errorlevel 1 goto stop

:start
".venv\Scripts\python.exe" -m vibebrass.gui %*
if not errorlevel 1 exit /b 0
echo.
echo VibeBrass stopped with an error: see the message above. If a module is missing, run install.bat.

:stop
pause
exit /b 1
