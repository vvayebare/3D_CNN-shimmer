@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Base environment not found. Run setup_windows.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -c "import torch" >nul 2>&1
if errorlevel 1 (
  echo PyTorch is not installed. Installing the optional CNN dependency now...
  .venv\Scripts\python.exe -m pip install -r requirements-cnn.txt
  if errorlevel 1 goto failed
)
echo Generating direct tray-and-magnet design dataset. This may take several minutes.
.venv\Scripts\python.exe scripts\generate_direct_design_dataset.py --samples 120
if errorlevel 1 goto failed
echo Training direct 3D-CNN design model.
.venv\Scripts\python.exe scripts\train_direct_design_cnn.py --epochs 100
if errorlevel 1 goto failed
echo Evaluating direct designs. If Magpylib is not installed, only design checks will run.
.venv\Scripts\python.exe scripts\evaluate_direct_design_cnn.py
if errorlevel 1 goto failed
echo.
echo Pipeline complete. Review cnn\direct_design_artifacts and cnn\direct_design_evaluation.
pause
exit /b 0
:failed
echo Direct design CNN pipeline failed. Read the error above.
pause
exit /b 1
