# Go-Live Criteria — Manual Decision Gate

> **WARNING:** Live trading involves real financial risk. This document defines
> the minimum conditions that must be met before any live capital is connected.
> These conditions are CHECKPOINTS, not guarantees. Passing them does not
> guarantee future performance.

---

## Pre-Flight Checklist (ALL must pass)

### 1. Dry-Run Duration

- [ ] Minimum **1 month** of continuous dry-run operation with Jump Model (λ=50) as primary regime classifier
- [ ] Minimum **1 full market cycle** observed (at least one drawdown >5% and one rally >5%)
- [ ] At least **20 trading days** of logged regime calls, confidence flags, and position sizing

### 2. Drift Monitoring

- [ ] No unexplained drift alerts from `monitoring/alerts.py` drift check during the observation period
- [ ] Jump/HMM agreement rate within ±15% of backtest calibration baseline (calibration period: 2015-2017)
- [ ] No consecutive drift exceeding `max_consecutive_drift_days` (default: 10 trading days)

### 3. Backtest Validation (already complete)

- [ ] Jump Model (λ=50) validation: 5/6 crisis windows with positive alpha vs 1.0x BH
- [ ] All 6 windows ran on identical date ranges for both models
- [ ] Calibration performed on 2015-2017 data (independent of all test windows)
- [ ] No look-ahead bias: test_look_ahead.py passes with Jump Model

### 4. Forward Test (post-dry-run, pre-live)

- [ ] 2 additional weeks of dry-run with all systems nominal
- [ ] No errors in order_executor, position_tracker, or risk_manager
- [ ] Telegram/email alerts delivering correctly (if configured)

### 5. Risk Acceptance

- [ ] Maximum acceptable drawdown defined and configured in `config/settings.yaml`
- [ ] Circuit breakers tested and confirmed operational
- [ ] `trading_halted.lock` mechanism verified (manual recovery required)
- [ ] **Capital at risk acknowledged.** You can lose your entire deposit.

---

## Manual Decision Gate

**No auto-enable.** Even if all checkboxes above are checked, the final decision
to connect live capital requires a **manual review** by the operator. This is
intentional — no automated system should be able to flip the live switch.

To go live:

1. Satisfy all pre-flight conditions above
2. Announce intention to go live (at minimum: log an entry)
3. Confirm risk settings one final time
4. Change `ALPACA_PAPER` from `true` to `false` in `.env`
5. Run: `python main.py` (no `--dry-run` flag)

---

## After Going Live

- Monitor daily P&L for the first 2 weeks
- If peak drawdown exceeds `max_dd_from_peak` in config, the bot will halt itself
  (lock file written). Do NOT delete the lock file without understanding what went wrong.
- After 1 month of live operation, re-run the backtester with the same settings
  to check for drift between live and backtest performance.
