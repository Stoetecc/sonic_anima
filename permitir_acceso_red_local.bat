@echo off
title Habilitar Acceso de Red Local - Sonic Anima
echo ===============================================================
echo   Configurando Firewall de Windows para Sonic Anima
echo ===============================================================
echo.

:: Verificar si se ejecuta con permisos de administrador
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo [Info] Solicitando permisos de administrador...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

echo Creando reglas en el Firewall de Windows para los puertos 8000 y 5173...
echo.

netsh advfirewall firewall add rule name="Sonic Anima (Backend 8000)" dir=in action=allow protocol=TCP localport=8000 profile=private,public
netsh advfirewall firewall add rule name="Sonic Anima (Frontend 5173)" dir=in action=allow protocol=TCP localport=5173 profile=private,public

echo.
echo ===============================================================
echo   Reglas del firewall creadas con exito.
echo.
echo   Tu direccion IP local en la red es:
for /f "delims=" %%I in ('powershell -NoProfile -Command "(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { ($_.InterfaceAlias -like '*Ethernet*' -or $_.InterfaceAlias -like '*Wi-Fi*') -and $_.IPAddress -notlike '169.254*' }).IPAddress | Select-Object -First 1"') do (
    echo   - Produccion / Bandeja: http://%%I:8000
    echo   - Desarrollo Vite:      http://%%I:5173
)
echo ===============================================================
echo.
pause
