@echo off
cd /d "%~dp0"
set "PY=simlab\runs\ops-env\Scripts\python.exe"
if exist python.exe set "PY=python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -I -B simlab\local_lab.py --open
pause
