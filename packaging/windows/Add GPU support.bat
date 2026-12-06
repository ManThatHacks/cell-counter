@echo off
rem ---------------------------------------------------------------------------
rem  Optional: lets cell outlines use an NVIDIA graphics card (about 50x faster).
rem  Needs an internet connection once and about 3 GB of disk space.
rem  Organoid counting does not need this.
rem ---------------------------------------------------------------------------
title Cell Counter - add GPU support
cd /d "%~dp0"
set "PY=%~dp0_runtime\python\python.exe"
set "PYTHONNOUSERSITE=1"
if not exist "%PY%" (
  echo   The _runtime folder is missing next to this file.
  pause
  exit /b 1
)

where nvidia-smi >nul 2>nul
if errorlevel 1 if not exist "C:\Windows\System32\nvidia-smi.exe" (
  echo.
  echo   No NVIDIA graphics card driver was found on this computer.
  echo   GPU support only works with NVIDIA cards. The app runs fine without it.
  echo.
  pause
  exit /b 1
)

echo.
echo   Close Cell Counter first if it is running.
echo   This downloads the graphics-card version of PyTorch (about 2.5 GB).
echo.
pause
rem _runtime\gpu-requirements.txt pins the same PyTorch version as the processor build.
"%PY%" -m pip install --no-warn-script-location --upgrade --force-reinstall --no-deps -r "%~dp0_runtime\gpu-requirements.txt" --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
  echo.
  echo   The download failed. Check the internet connection and try again.
  pause
  exit /b 1
)
"%PY%" -c "import torch;ok=torch.cuda.is_available();print();print('  GPU ready: ' + torch.cuda.get_device_name(0) if ok else '  Installed, but the card is not usable. Update the NVIDIA driver and restart the computer.')"
echo.
echo   Done. Start Cell Counter again; choose "GPU" at the top right.
pause
