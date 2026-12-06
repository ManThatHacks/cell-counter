@echo off
rem ---------------------------------------------------------------------------
rem  Cell Counter: double-click to start. Your browser opens on the app.
rem  Keep this black window open while you work; close it to stop the app.
rem ---------------------------------------------------------------------------
title Cell Counter
cd /d "%~dp0"
set "PY=%~dp0_runtime\python\python.exe"
if not exist "%PY%" (
  echo.
  echo   The _runtime folder is missing next to this file.
  echo   Unzip the whole download first, then start the app from the unzipped folder.
  echo.
  pause
  exit /b 1
)

rem Your images and results go to Documents\Cell Counter, so a newer version of the app keeps them.
set "DOCS="
for /f "usebackq delims=" %%D in (`powershell -NoProfile -Command "[Environment]::GetFolderPath('MyDocuments')" 2^>nul`) do set "DOCS=%%D"
if "%DOCS%"=="" set "DOCS=%USERPROFILE%\Documents"
set "DATA=%DOCS%\Cell Counter"

set "CELLPOSE_LOCAL_MODELS_PATH=%~dp0_runtime\models"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="

echo.
echo   Starting Cell Counter... your browser will open in a few seconds.
echo   Keep this window open while you work. Close it to stop the app.
echo.
"%PY%" -m ifseg.app --data "%DATA%" %*
if errorlevel 1 (
  echo.
  echo   The app stopped with an error ^(see the message above^).
  pause
)
