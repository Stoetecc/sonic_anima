@echo off
setlocal
title Sonic Anima - Launcher
echo ===============================================================
echo   Sonic Anima (DSP / MERT / CLAP + Lyrics RAG + 3D Galaxy)
echo ===============================================================

if not exist "%~dp0backend\.venv\Scripts\python.exe" (
    echo [Setup] Creando entorno virtual Python en backend\.venv ...
    python -m venv "%~dp0backend\.venv"
    echo [Setup] Instalando dependencias de backend\requirements.txt ...
    "%~dp0backend\.venv\Scripts\pip.exe" install --upgrade pip
    "%~dp0backend\.venv\Scripts\pip.exe" install -r "%~dp0backend\requirements.txt"
)

if not exist "%~dp0SonicAnima.exe" if exist "%~dp0build_launcher.bat" (
    echo [Setup] Compilando lanzador Windows SonicAnima.exe ...
    call "%~dp0build_launcher.bat"
)

echo [1/2] Iniciando Backend FastAPI en http://127.0.0.1:8000 ...
start "SonicAnima-Backend" cmd /k "cd /d %~dp0backend && .venv\Scripts\python.exe main.py"

echo Esperando a que el backend este listo en el puerto 8000...
powershell -NoProfile -Command "for ($i=0; $i -lt 30; $i++) { try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 8000); $c.Close(); exit 0 } catch { Start-Sleep -Milliseconds 400 } }; exit 0"

echo [2/2] Iniciando Frontend React + Three.js en http://localhost:5173 ...
start "SonicAnima-Frontend" cmd /k "cd /d %~dp0frontend && npm run dev"

set LAN_IP=127.0.0.1
for /f "delims=" %%I in ('"%~dp0backend\.venv\Scripts\python.exe" -c "import socket; s=socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('8.8.8.8', 80)); print(s.getsockname()[0]); s.close()" 2^>nul') do set LAN_IP=%%I

set PUBLIC_URL=%SONIC_ANIMA_PUBLIC_URL%
if "%PUBLIC_URL%"=="" if exist "%~dp0.env" (
    for /f "usebackq tokens=1,* delims==" %%A in (`findstr /b /i "SONIC_ANIMA_PUBLIC_URL=" "%~dp0.env"`) do set PUBLIC_URL=%%B
)

echo.
echo ===============================================================
echo   Servidores en marcha:
echo   - Local PC:   http://localhost:5173
echo   - Red Local:  http://%LAN_IP%:5173
echo   - Backend:    http://%LAN_IP%:8000
if not "%PUBLIC_URL%"=="" echo   - HTTPS/VPN:  %PUBLIC_URL%
echo ===============================================================
pause
endlocal
