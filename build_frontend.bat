@echo off
title Sonic Anima - Compilar Frontend
echo ===============================================================
echo   Compilando Frontend (React + Vite + Three.js) a produccion
echo ===============================================================
cd /d "%~dp0frontend"
npm run build
echo.
echo ===============================================================
echo   Compilacion finalizada con exito en frontend\dist
echo   El servidor backend servira automaticamente la nueva version.
echo ===============================================================
pause
