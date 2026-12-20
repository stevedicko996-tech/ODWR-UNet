@echo off
rem ===========================================================================
rem  ODWR-UNet — echelle d'ablation complete sur NUDT-SIRST (protocole du papier)
rem  A0 -> A4, 200 epochs chacune, puis export des cartes de probabilite et
rem  figure 3 avec contours de prediction.
rem
rem  A lancer par le Planificateur de taches Windows (ou directement).
rem  Journal : runs\logs\queue.log  +  un fichier par etage.
rem ===========================================================================
setlocal
cd /d D:\ODWR-UNet
set TMPDIR=D:\tmp
set TEMP=D:\tmp
set TMP=D:\tmp
set PYTHONIOENCODING=utf-8
set PY=D:\ODWR-UNet\.venv\Scripts\python.exe
set LOG=D:\ODWR-UNet\runs\logs
if not exist "%LOG%" mkdir "%LOG%"

echo ============================================================ >> "%LOG%\queue.log"
echo [%DATE% %TIME%] DEBUT de la file >> "%LOG%\queue.log"

call :run A0 4 ""
call :run A1 4 ""
call :run A2 4 ""
call :run A4 2 ""
call :run A3 2 ""

echo [%DATE% %TIME%] export des cartes de probabilite >> "%LOG%\queue.log"
"%PY%" scripts\dump_probs.py --runs runs\NUDT --dataset NUDT-SIRST ^
  --stems 000353,000732,000936,000906,000832,000710 ^
  --out preds --csv preds\selection.csv > "%LOG%\dump_probs.log" 2>&1

echo [%DATE% %TIME%] figure 3 avec contours >> "%LOG%\queue.log"
"%PY%" scripts\build_figure3_preds.py --images datasets\NUDT-SIRST\images ^
  --masks datasets\NUDT-SIRST\masks --preds preds ^
  --list preds\selection.csv --out deliveries\figures\fig3_incremental_contours.png ^
  > "%LOG%\figure3_contours.log" 2>&1

echo [%DATE% %TIME%] TERMINE >> "%LOG%\queue.log"
exit /b 0

:run
echo [%DATE% %TIME%] debut etage %~1 (batch %~2) %~3 >> "%LOG%\queue.log"
"%PY%" odwr_pipeline.py run --stage %~1 --dataset NUDT-SIRST --epochs 200 ^
  --batch %~2 --workers 4 --out runs\NUDT %~3 > "%LOG%\%~1.log" 2>&1
echo [%DATE% %TIME%] fin etage %~1 (code %ERRORLEVEL%) >> "%LOG%\queue.log"
exit /b 0
