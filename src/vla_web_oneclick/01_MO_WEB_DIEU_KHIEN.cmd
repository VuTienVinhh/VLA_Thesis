@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "VLA_PY=%USERPROFILE%\Downloads\LightNav_Local_PC_v1\.ai_venv\Scripts\python.exe"
if not exist "%VLA_PY%" (
  echo Khong tim thay Python LightNav.
  pause
  exit /b 1
)
"%VLA_PY%" -X utf8 install_view.py
if errorlevel 1 (
  pause
  exit /b 1
)
"%VLA_PY%" -X utf8 -u control_web.py %*
pause
