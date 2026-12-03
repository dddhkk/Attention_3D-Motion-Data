@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" scripts\view_blazepose.py --open
) else if exist "..\..\work\course_venv\Scripts\python.exe" (
  "..\..\work\course_venv\Scripts\python.exe" scripts\view_blazepose.py --open
) else (
  python -m venv .venv
  if errorlevel 1 goto failed
  ".venv\Scripts\python.exe" -m pip install -r requirements-viewer.txt
  if errorlevel 1 goto failed
  ".venv\Scripts\python.exe" scripts\view_blazepose.py --open
)
:failed
pause
