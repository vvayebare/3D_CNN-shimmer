@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher was not found. Install Python 3.11 or 3.12 from https://www.python.org/downloads/windows/
  echo During installation, tick "Add python.exe to PATH".
  pause
  exit /b 1
)
py -3 -m venv .venv
if errorlevel 1 goto failed
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto failed
python -m pip install -r requirements.txt
if errorlevel 1 goto failed
python -m pytest -q
if errorlevel 1 goto failed
echo.
echo Setup complete. Double-click run_dashboard.bat to launch the workbench.
pause
exit /b 0
:failed
echo.
echo Setup did not complete. Read the error above and check your internet connection and Python installation.
pause
exit /b 1
