# Regime Trader — HMM-Based Automated Trading System

An experimental automated trading research system that uses **Hidden Markov Models (HMMs)** to detect market volatility regimes and dynamically adjust portfolio allocation. 

## How It Works

1. **Brain (HMM Engine)**: Classifies the market into volatility regimes (crash/bear/neutral/bull/euphoria) using Gaussian HMMs with automatic model selection
2. **Allocation**: Adjusts portfolio allocation based on the detected regime (95% in calm markets, 60% in volatile)
3. **Safety**: Independent circuit breakers at 2%/3%/5%/7%/10% drawdown levels
4. **Broker**: Connects to Alpaca for paper/live trading
5. **Dashboard**: Streamlit web dashboard for real-time monitoring

## Key Features

- **No look-ahead bias**: Uses forward algorithm instead of Viterbi for filtered inference
- **Automatic model selection**: Tests 3-7 regimes, selects lowest BIC
- **Regime stability filter**: Prevents whipsaw from flickering regime signals
- **Walk-forward backtesting**: Rolling train/test windows with realistic slippage
- **Benchmark comparison**: vs buy & hold, SMA crossover, random allocation
- **Stress testing**: Crash injection, gap risk, regime misclassification
- **Circuit breakers**: Independent of HMM, based on actual P&L

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set up Alpaca credentials
cp .env.example .env
# Edit .env with your Alpaca API keys

# Run backtest
python main.py --backtest --symbols SPY

# Run dry run (no orders placed)
python main.py --dry-run

# Launch dashboard
python main.py --dashboard
```

## Project Structure

```
regime-trader/
├── config/           # Settings and credentials
├── core/             # HMM engine, strategies, risk manager
├── broker/           # Alpaca client, order execution, position tracker
├── data/             # Market data, feature engineering
├── backtest/         # Walk-forward backtester, performance, stress tests
├── monitoring/       # Logging, terminal dashboard, alerts
├── app/              # Streamlit web dashboard
├── tests/            # Comprehensive test suite
└── main.py           # Entry point
```

## ⚠️ Disclaimer

**Not financial advice.** This is for research and paper trading only.
Trading involves real risk and can lose some or all of your money. Backtested
results are hypothetical, can overfit, and do not guarantee future
performance. Test extensively on a paper account first, keep live trading
disabled unless you fully understand the code and risks, and never commit real
credentials — use a local, git-ignored `.env`. Any credential that has been
committed publicly should be revoked and rotated.

## References

See `docs/REFERENCES.md` for the academic papers this project draws on.
Paper PDFs are not redistributed in this repository.

## License

MIT
