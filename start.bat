@echo off
:: SOFA_AI Branch Launcher - even/ Python only

cd /d "%~dp0"

set SCRIPT_PATH=%~dp0webUI.py
set PYTHON_EXE=%~dp0even\python.exe

if not exist "%SCRIPT_PATH%" (
    echo [ERROR] webUI.py not found: %SCRIPT_PATH%
    pause
    exit /b
)

if not exist "%PYTHON_EXE%" (
    echo [ERROR] even\python.exe not found!
    pause
    exit /b
)

echo ====================================
echo  SOFA_AI Branch
echo  Using even/ Python 3.10
echo  torch cu129 + RTX 5060 GPU
echo ====================================

"%PYTHON_EXE%" "%SCRIPT_PATH%"
pause
