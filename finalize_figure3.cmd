@echo off
rem Cloture apres la file d'entrainement : eval A3, re-selection, cartes, figure a contours.
cd /d D:\ODWR-UNet
set TMPDIR=D:\tmp
set TEMP=D:\tmp
set TMP=D:\tmp
set PYTHONIOENCODING=utf-8
if not exist runs\logs mkdir runs\logs
echo ============================================================ >> runs\logs\finalize.log
echo [%DATE% %TIME%] FINALIZE debut >> runs\logs\finalize.log
D:\ODWR-UNet\.venv\Scripts\python.exe scripts\finalize_figure3.py >> runs\logs\finalize.log 2>&1
echo [%DATE% %TIME%] FINALIZE fin code %ERRORLEVEL% >> runs\logs\finalize.log
