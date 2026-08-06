@echo off
cd /d "c:\Users\moses\Desktop\AI Projects\regime-trader"

echo ============================================
echo  REGIME TRADER — Morning Setup
echo ============================================

:: 1. Clear all cached bytecode
echo [1/5] Cleaning stale cache...
FOR /d /r . %%d IN (__pycache__) DO @IF EXIST "%%d" rd /s /q "%%d"
echo Done.

:: 2. Remove lock file if exists
echo [2/5] Removing lock file...
if exist trading_halted.lock del trading_halted.lock
echo Done.

:: 3. Install yfinance
echo [3/5] Installing yfinance fallback...
call .venv\Scripts\activate
pip install yfinance -q
echo Done.

:: 4. Train HMM model first
echo [4/5] Pre-training HMM model...
python main.py --train-only --symbols SPY
echo Done.

:: 5. Start dry run
echo [5/5] Starting paper trading (dry run)...
echo Press Ctrl+C to stop when done.
echo.
python main.py --dry-run --symbols SPY QQQ AAPL MSFT NVDA

pause
