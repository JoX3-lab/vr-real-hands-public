@echo off
cd /d "%~dp0"
rem Crea dist\VRRealHands\VRRealHands.exe (version para repartir) con el Python de la carpeta de pruebas.
"..\venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean vrhands.spec
if errorlevel 1 (
  echo.
  echo Ha fallado el empaquetado. Mira los mensajes de arriba.
  pause
  exit /b 1
)
echo.
echo Listo: dist\VRRealHands\VRRealHands.exe
pause
