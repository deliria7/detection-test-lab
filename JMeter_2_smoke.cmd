@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -X utf8 "scripts\jmeter_lab.py" --mode smoke
set "jmeterExit=%ERRORLEVEL%"
echo.
echo JMeter launcher exit code: %jmeterExit%
pause
exit /b %jmeterExit%
