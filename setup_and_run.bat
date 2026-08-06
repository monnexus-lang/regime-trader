@echo off
echo ============================================
echo  REGIME TRADER — FULL SETUP + RUN
echo ============================================
echo.

cd /d "%~dp0"

:: ── 1. Virtual Environment ──
if not exist .venv\Scripts\python.exe (
    echo [1/5] Creating virtual environment...
    python -m venv .venv
) else (
    echo [1/5] Virtual environment ready.
)

:: ── 2. Install Dependencies ──
echo [2/5] Installing dependencies (2-3 mins, be patient)...
call .venv\Scripts\activate
pip install hmmlearn alpaca-py alpaca-trade-api pandas numpy scipy ta scikit-learn pyyaml python-dotenv websocket-client schedule rich streamlit plotly requests pytest -q
echo [2/5] Dependencies installed.

:: ── 3. Check .env ──
if not exist .env (
    echo [3/5] Creating .env from your existing keys...
    echo ALPACA_API_KEY=PKUMBSXPMGX2OXOSAX7T7FFRZS> .env
    echo ALPACA_SECRET_KEY=4EvtVpu1SWieFcCgRbNCBxzWEBnwKFXAusLvRQykPoS4>> .env
    echo ALPACA_PAPER=true>> .env
    echo ALPACA_BASE_URL=https://paper-api.alpaca.markets>> .env
    echo [3/5] .env created with your Alpaca paper keys.
) else (
    echo [3/5] .env file found.
)

:: ── 4. Menu ──
:menu
cls
echo.
echo ============================================
echo  WHAT DO YOU WANT TO DO?
echo ============================================
echo.
echo  [1] BACKTEST on SPY (fast — 2-3 mins)
echo  [2] BACKTEST on SPY, QQQ, AAPL, MSFT (full — 5-10 mins)
echo  [3] TRAIN HMM only (quick test)
echo  [4] LAUNCH DASHBOARD (opens browser)
echo  [5] DRY RUN (paper trading, press Ctrl+C to stop)
echo  [Q] Quit
echo.
set /p choice="Enter number: "

if "%choice%"=="1" goto backtest_fast
if "%choice%"=="2" goto backtest_full
if "%choice%"=="3" goto train
if "%choice%"=="4" goto dashboard
if "%choice%"=="5" goto dryrun
if /i "%choice%"=="Q" goto end
goto menu

:backtest_fast
cls
echo.
echo ============================================
echo  RUNNING BACKTEST — SPY only
echo ============================================
echo  Training HMM on 6 years of SPY data...
echo  Testing across walk-forward windows...
echo  Comparing vs Buy & Hold, SMA 50/200
echo  Running stress tests...
echo ============================================
echo.
call .venv\Scripts\activate
python main.py --backtest --symbols SPY
echo.
echo Results exported to: backtest_results/
pause
goto end

:backtest_full
cls
echo.
echo ============================================
echo  RUNNING BACKTEST — SPY, QQQ, AAPL, MSFT
echo ============================================
echo  This takes 5-10 minutes...
echo ============================================
echo.
call .venv\Scripts\activate
python main.py --backtest --symbols SPY QQQ AAPL MSFT
echo.
echo Results exported to: backtest_results/
pause
goto end

:train
cls
echo.
echo ============================================
echo  TRAINING HMM MODEL
echo ============================================
echo.
call .venv\Scripts\activate
python main.py --train-only --symbols SPY
echo.
echo Model saved to: models/hmm_SPY.pkl
pause
goto end

:dashboard
cls
echo.
echo ============================================
echo  LAUNCHING DASHBOARD
echo ============================================
echo  Opens in your browser. Press Ctrl+C to stop.
echo ============================================
echo.
call .venv\Scripts\activate
python -m streamlit run app/dashboard.py -- --config config/settings.yaml
pause
goto end

:dryrun
cls
echo.
echo ============================================
echo  DRY RUN MODE (no real orders)
echo ============================================
echo  Checks Alpaca connection, fetches data,
echo  detects regimes, generates signals.
echo  Press Ctrl+C to stop safely.
echo ============================================
echo.
call .venv\Scripts\activate
python main.py --dry-run --symbols SPY QQQ
pause

:end
echo.
echo Thanks for using Regime Trader!
pause
