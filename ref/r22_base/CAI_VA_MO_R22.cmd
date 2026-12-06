@echo off
setlocal
set "vla_web=%USERPROFILE%\Downloads\VLA_VELOCITY_STREAM_V1\vla_web_oneclick"
set "vla_python=%USERPROFILE%\Downloads\LightNav_Local_PC_v1\.ai_venv\Scripts\python.exe"
if not exist "%vla_python%" (
    echo Khong tim thay Python tai "%vla_python%".
    goto failed
)
if not exist "%vla_web%\01_MO_WEB_DIEU_KHIEN.cmd" (
    echo Khong tim thay thu muc web tai "%vla_web%".
    goto failed
)
"%vla_python%" -X utf8 "%~dp0cai_r22.py" "%vla_web%"
if errorlevel 1 goto failed
pushd "%vla_web%" || goto failed
call ".\01_MO_WEB_DIEU_KHIEN.cmd"
set "vla_result=%errorlevel%"
popd
if not "%vla_result%"=="0" goto failed
exit /b 0
:failed
echo Xem thong bao ngay phia tren. Nhan phim bat ky de dong.
pause >nul
exit /b 1
