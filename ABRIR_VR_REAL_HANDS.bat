@echo off
cd /d "%~dp0"
rem VR Real Hands (version ligera). Orden: 1) SteamVR  2) Rectus cerrado  3) este programa  4) el juego
rem Usa el Python ya instalado en la carpeta de pruebas (..\venv). Todo queda anotado en diagnostico.txt.
if exist "..\venv\Scripts\pythonw.exe" (
  start "" "..\venv\Scripts\pythonw.exe" vrhands.py
) else (
  echo No encuentro ..\venv. Esta carpeta tiene que estar dentro de VR_Real_Hands_Prueba.
  pause
)
exit
