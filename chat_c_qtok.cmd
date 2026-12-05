@echo off
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PQODE_CHAT_PYTHON=D:\PQode\M2Data\eval_envs\codebench\Scripts\python.exe"
cd /d "%~dp0"
if not exist "%PQODE_CHAT_PYTHON%" set "PQODE_CHAT_PYTHON=python"
"%PQODE_CHAT_PYTHON%" scripts\chat_pqode.py --model c_qtok %*
if errorlevel 1 pause
