@echo off
title DECS C2 Tactical Launcher
color 0b
cd /d "%~dp0"
echo ===================================================
echo     LAUNCHING DECS C2 TACTICAL DRONE SYSTEM
echo ===================================================

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Run setup_decs.bat first.
    pause
    exit /b 1
)
set "VENV_PY=%CD%\.venv\Scripts\python.exe"
"%VENV_PY%" -c "import cv2, fastapi, uvicorn, ultralytics, torch" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Core packages missing in .venv. Run setup_decs.bat again.
    pause
    exit /b 1
)

echo [*] Cleaning stale processes from previous runs...
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R /C:":8000 .*LISTENING"') do taskkill /PID %%P /T /F >nul 2>&1
taskkill /IM scrcpy.exe /T /F >nul 2>&1
taskkill /IM ffmpeg.exe /T /F >nul 2>&1
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='adb.exe'\" | Where-Object { $_.CommandLine -match 'screenrecord|screencap' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" >nul 2>&1

if not exist "mediamtx.exe" (
    echo [WARN] mediamtx.exe not found - wireless RTMP/RTSP relay disabled. USB-C still works.
) else (
    tasklist /FI "IMAGENAME eq mediamtx.exe" | find /I "mediamtx.exe" >nul
    if errorlevel 1 (
        echo [*] Starting MediaMTX ^(RTMP:1935 -^> RTSP:8554^)...
        start "DECS - MediaMTX Server" /d "%CD%" cmd /k "mediamtx.exe"
        timeout /t 2 /nobreak >nul
    ) else (
        echo [*] MediaMTX already running.
    )
)

echo [*] Starting FastAPI Tactical C2 Hub on :8000 ...
start "DECS - Telemetry Backend" /d "%CD%" cmd /k ""%VENV_PY%" -m uvicorn api.main:app --host 0.0.0.0 --port 8000"
timeout /t 6 /nobreak >nul
start http://localhost:8000
echo.
echo USB-C: pick "WIRED USB-C" (needs adb; ffmpeg recommended). No scrcpy window is opened.
echo Wireless RTMP target: rtmp://THIS-PC-IP:1935/live/drone1
pause
