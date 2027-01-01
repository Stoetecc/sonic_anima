@echo off
setlocal
title Sonic Anima - Compilar Lanzador Windows
echo ===============================================================
echo   Compilando SonicAnima.exe desde Launcher.cs (sin PDB)
echo ===============================================================

set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" set "CSC=%WINDIR%\Microsoft.NET\Framework\v4.0.30319\csc.exe"

if not exist "%CSC%" (
    echo [ERROR] No se encontro csc.exe (.NET Framework 4.x^).
    exit /b 1
)

set "ICON_ARG="
if exist "%~dp0backend\sonic_anima_icon.ico" (
    set "ICON_ARG=/win32icon:%~dp0backend\sonic_anima_icon.ico"
)

"%CSC%" /nologo /target:winexe /optimize+ /debug- %ICON_ARG% /out:"%~dp0SonicAnima.exe" "%~dp0Launcher.cs"
if errorlevel 1 (
    echo [ERROR] Fallo la compilacion de SonicAnima.exe.
    exit /b 1
)

echo [OK] SonicAnima.exe compilado correctamente en la raiz del proyecto.
endlocal
