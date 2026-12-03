@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Base environment not found. Run setup_windows.bat first.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" exit /b 1
.venv\Scripts\python.exe -c "import torch" >nul 2>&1
if errorlevel 1 (
  echo PyTorch is not installed. Run: .venv\Scripts\python.exe -m pip install -r requirements-cnn.txt
  pause
  exit /b 1
)
.venv\Scripts\python.exe scripts\generate_cnn_dataset.py --samples 320
if errorlevel 1 goto failed
.venv\Scripts\python.exe scripts\train_3d_cnn.py --epochs 50
if errorlevel 1 goto failed
.venv\Scripts\python.exe scripts\evaluate_3d_cnn.py
if errorlevel 1 goto failed
echo.
echo CNN pipeline completed. Review cnn\artifacts\training_report.json and cnn\artifacts\cnn_evaluation.csv.
pause
exit /b 0
:failed
echo CNN pipeline failed. Read the error printed above.
pause
exit /b 1
