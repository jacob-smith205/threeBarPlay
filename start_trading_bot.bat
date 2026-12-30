@echo off
cd /d "%~dp0" || exit /b 1

if not exist logs mkdir logs

echo ======================================== >> logs\bot_startup_log.txt
echo Starting trading bot at %date% %time% >> logs\bot_startup_log.txt
echo Project folder: %cd% >> logs\bot_startup_log.txt

if "%EXPECTED_IBKR_PAPER_ACCOUNT%"=="" (
    echo WARNING: EXPECTED_IBKR_PAPER_ACCOUNT is not set. Broker orders will be blocked. >> logs\bot_startup_log.txt
)

call .venv\Scripts\activate

python main.py --schedule >> logs\bot_console_output.txt 2>&1

echo Bot stopped at %date% %time% >> logs\bot_startup_log.txt
echo ======================================== >> logs\bot_startup_log.txt

pause
