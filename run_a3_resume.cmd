@echo off
rem Reprise de A3 depuis son dernier checkpoint (le reste de la file est deja termine).
cd /d D:\ODWR-UNet
set TMPDIR=D:\tmp
set TEMP=D:\tmp
set TMP=D:\tmp
set PYTHONIOENCODING=utf-8
if not exist runs\logs mkdir runs\logs
set CK=D:\ODWR-UNet\runs\NUDT\ODWR_A3_NUDT-SIRST_s42\ODWR_A3_aligned_NUDT-SIRST_cfull_b2_s42\last.pt
echo ============================================================ >> runs\logs\queue.log
echo [%DATE% %TIME%] REPRISE A3 depuis %CK% >> runs\logs\queue.log
D:\ODWR-UNet\.venv\Scripts\python.exe odwr_pipeline.py run --stage A3 --dataset NUDT-SIRST ^
  --epochs 200 --batch 2 --workers 4 --out runs\NUDT --resume "%CK%" >> runs\logs\A3_resume.log 2>&1
echo [%DATE% %TIME%] fin reprise A3 (code %ERRORLEVEL%) >> runs\logs\queue.log
