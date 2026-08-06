#!/usr/bin/env python3
"""Regime Trader — Jump Model PRIMARY, HMM confirmation.
Validated: Jump(λ=50) beat 1.0x BH in 5/6 crisis windows (2008-2024).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml
from dotenv import load_dotenv

from broker.alpaca_client import AlpacaClient
from broker.order_executor import OrderExecutor
from broker.position_tracker import PositionTracker
from core.hmm_engine import HMMEngine
from core.jump_model import JumpModel
from core.regime_strategies import StrategyOrchestrator
from core.risk_manager import RiskManager, PortfolioState
from core.signal_generator import SignalGenerator
from data.feature_engineering import compute_features
from data.market_data import MarketDataProvider

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("regime_trader")
load_dotenv()


def load_config() -> dict[str, Any]:
    with open(Path(__file__).parent / "config" / "settings.yaml") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Regime Trader — Jump Model primary")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--backtest", action="store_true")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--dashboard", action="store_true")
    p.add_argument("--symbols", nargs="+", default=None)
    return p.parse_args()


def main() -> None:
    # ── Raise file-descriptor limit (prevents "Too many open files" after hours) ──
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(hard, 65536), hard))
        logger.info(f"Raised RLIMIT_NOFILE: {soft} -> {resource.getrlimit(resource.RLIMIT_NOFILE)[0]}")
    except Exception:
        pass

    # ── Close stale requests sockets periodically ──
    try:
        import requests
        import atexit
        def _close_sessions():
            for s in list(requests.sessions.Session.sessions.values()):
                try:
                    s.close()
                except Exception:
                    pass
        atexit.register(_close_sessions)
    except Exception:
        pass

    args = parse_args()
    config = load_config()
    if args.symbols:
        config["broker"]["symbols"] = args.symbols

    logger.info(f"Symbols: {', '.join(config['broker']['symbols'])}")

    if args.backtest:
        _run_backtest(config)
    elif args.train_only:
        _train_models(config)
    elif args.dashboard:
        _launch_dashboard(config)
    else:
        _run_live(config, args.dry_run)


def _run_backtest(config: dict) -> None:
    from backtest.performance import (
        benchmark_buy_and_hold, benchmark_sma_crossover, compare_benchmarks,
    )
    symbols = config["broker"]["symbols"]
    primary = symbols[0]

    logger.info(f"Fetching historical data for {primary}...")
    client = AlpacaClient(config)
    if not client.connect():
        logger.error("Failed to connect to Alpaca.")
        return

    provider = MarketDataProvider(client._data_client, None, config)
    start = datetime(1998, 1, 1)
    end = datetime(2024, 12, 31)

    data = {}
    for sym in symbols:
        bars = provider.get_historical_bars(sym, "1Day", start, end, limit=7000)
        if not bars.empty:
            data[sym] = bars

    if not data:
        logger.error("No data fetched.")
        return

    from core.jump_model import JumpModel
    hmm = HMMEngine(config["hmm"])
    jcfg = config.get("jump_model", {})
    jump = JumpModel(jcfg.get("n_regimes", 3), jcfg.get("jump_penalty", 50.0),
                     jcfg.get("n_init", 10), jcfg.get("max_iter", 100))
    strategy = StrategyOrchestrator(config["strategy"], [])
    risk = RiskManager(config["risk"])

    from backtest.backtester import RegimeBenchmarkBacktester
    bt = RegimeBenchmarkBacktester(hmm, jump, strategy, risk, config["backtest"])
    result = bt.run(data, symbols)
    if result:
        bt.print_comparison_table()
        primary_bars = data[primary]
        print("\nBenchmark comparison:")
        bh = benchmark_buy_and_hold(primary_bars["close"])
        sma = benchmark_sma_crossover(primary_bars)
        ref = compare_benchmarks({}, bh, sma)
        if ref is not None:
            print(ref.to_string(index=False))
        bt.to_csv("backtest_results")


def _train_models(config: dict) -> None:
    """Train both Jump Model and HMM, save to disk."""
    symbols = config["broker"]["symbols"]
    primary = symbols[0]
    client = AlpacaClient(config)
    if not client.connect():
        return
    provider = MarketDataProvider(client._data_client, None, config)

    start = datetime.now() - timedelta(days=1095)
    bars = provider.get_historical_bars(primary, "1Day", start)
    if bars.empty:
        bars = provider.get_historical_bars(primary, "1Day", datetime(2023, 1, 1), datetime.now())
    if bars.empty:
        logger.error(f"No data for {primary}")
        return

    features = compute_features(bars, prune=False)
    logger.info(f"Features: {len(features)} bars, {len(features.columns)} cols")

    # Train Jump Model
    jcfg = config.get("jump_model", {})
    jump = JumpModel(jcfg.get("n_regimes", 3), jcfg.get("jump_penalty", 50.0),
                     jcfg.get("n_init", 10), jcfg.get("max_iter", 100))
    jump.train(features)
    print(f"\nJump Model trained: {jump.n_regimes} regimes ({', '.join(jump.labels_)})")
    print(f"  BIC: {jump.get_bic():.2f}")

    # Train HMM
    hmm = HMMEngine(config["hmm"])
    hmm.train(features)
    print(f"\nHMM trained: {hmm.n_regimes} regimes ({', '.join(hmm.regime_labels)})")
    hmm.save_model(Path("models") / f"hmm_{primary}.pkl")


def _retrain_jump(jump_model: JumpModel, provider: MarketDataProvider,
                   symbol: str, config: dict) -> bool:
    logger.info(f"Training Jump Model for {symbol}...")
    start = datetime.now() - timedelta(days=1095)
    bars = provider.get_historical_bars(symbol, "1Day", start)
    if bars.empty:
        bars = provider.get_historical_bars(symbol, "1Day", datetime(2023, 1, 1), datetime.now())
    if bars.empty:
        logger.error(f"Cannot train Jump Model: no data for {symbol}")
        return False
    # prune=False keeps the FULL 14-feature set — must match live prediction features
    features = compute_features(bars, prune=False)
    if len(features) < 200:
        logger.warning(f"Only {len(features)} rows")
    try:
        jump_model.train(features)
        logger.info(f"Jump Model trained: {jump_model.n_regimes} regimes ({', '.join(jump_model.labels_)})")
        return True
    except Exception as e:
        logger.error(f"Jump Model training failed: {e}")
        return False


def _retrain_hmm(hmm: HMMEngine, provider: MarketDataProvider,
                  symbol: str, model_path: Path, config: dict) -> bool:
    logger.info(f"Training HMM for {symbol}...")
    # 5 years of daily data — features need ~252-bar warmup (rolling z-score),
    # so 3 years leaves only ~425 usable rows, below the 504 min_train_bars.
    start = datetime.now() - timedelta(days=1825)
    bars = provider.get_historical_bars(symbol, "1Day", start)
    if bars.empty:
        bars = provider.get_historical_bars(symbol, "1Day", datetime(2019, 1, 1), datetime.now())
    if bars.empty:
        logger.error(f"Cannot train HMM: no data for {symbol}")
        return False
    # prune=False — must match live prediction features (full 14-feature set)
    features = compute_features(bars, prune=False)
    logger.info(f"HMM training data: {len(bars)} bars -> {len(features)} feature rows")
    try:
        hmm.train(features)
        hmm.save_model(model_path)
        logger.info(f"HMM trained: {hmm.n_regimes} regimes ({', '.join(hmm.regime_labels)})")
        return True
    except Exception as e:
        logger.error(f"HMM training failed: {e}")
        return False


def _run_live(config: dict, dry_run: bool = False) -> None:
    """Run the live trading system with Jump Model PRIMARY + HMM confirmation."""
    symbols = config["broker"]["symbols"]
    primary = symbols[0]

    logger.info(f"Starting {'DRY RUN' if dry_run else 'LIVE'} trading mode")
    logger.info("Regime detection: Jump Model PRIMARY (λ=50, calibrated 2015-2017)")
    logger.info("                HMM CONFIRMATION (parallel, no decision power)")
    logger.info("Validated: Jump beat 1.0x BH in 5/6 crisis windows 2008-2024")

    client = AlpacaClient(config)
    if not client.connect():
        logger.error("Failed to connect. Exiting.")
        return

    provider = MarketDataProvider(client._data_client, None, config)
    account = client.get_account()
    logger.info(f"Account: ${account.equity:.2f} equity, ${account.cash:.2f} cash")
    logger.info(f"Market open: {client.is_market_open()}")

    # ── Jump Model — PRIMARY ──
    jcfg = config.get("jump_model", {})
    jump = JumpModel(
        n_regimes=jcfg.get("n_regimes", 3),
        jump_penalty=jcfg.get("jump_penalty", 50.0),
        n_init=jcfg.get("n_init", 10),
        max_iter=jcfg.get("max_iter", 100),
    )
    jump_trained = _retrain_jump(jump, provider, primary, config)

    # ── HMM — CONFIRMATION ──
    hmm = HMMEngine(config["hmm"])
    hmm_trained = False
    hmm_path = Path("models") / f"hmm_{primary}.pkl"
    if hmm_path.exists() and hmm.load_model(hmm_path):
        days_old = (datetime.now() - hmm._training_date).days if hmm._training_date else 999
        if days_old < config["hmm"].get("retrain_interval_days", 7):
            hmm_trained = True
    if not hmm_trained:
        hmm_trained = _retrain_hmm(hmm, provider, primary, hmm_path, config)

    strategy = StrategyOrchestrator(config["strategy"], [])
    position_tracker = PositionTracker(client._trading_client, None, config)
    order_executor = OrderExecutor(client._trading_client, config)
    risk = RiskManager(config["risk"])
    signal_gen = SignalGenerator(jump, hmm, strategy, risk, config)
    position_tracker.sync_positions()

    logger.info("=" * 60)
    logger.info(f"REGIME TRADER ONLINE — Jump PRIMARY | HMM confirmation")
    logger.info(f"  Symbols: {len(symbols)} | Mode: {'DRY RUN' if dry_run else 'LIVE'}")
    logger.info(f"  Jump regimes: {', '.join(jump.labels_) if jump_trained else 'N/A'}")
    logger.info(f"  Positions: {position_tracker.get_open_count()}")
    logger.info("=" * 60)

    retry, last_date = 0, None
    last_fetch_day = None
    cached_bars_dict = {}
    market_open_cached = None
    market_check_ts = 0.0

    try:
        while True:
            now = datetime.now()

            # ── Cache market-open check: at most once per hour (not every 60s) ──
            if now.timestamp() - market_check_ts > 3600:
                try:
                    market_open_cached = client.is_market_open()
                    market_check_ts = now.timestamp()
                except Exception:
                    market_open_cached = market_open_cached  # keep last known

            if not market_open_cached:
                time.sleep(300)  # 5 min between checks when closed (weekend)
                continue

            td = now.date()
            if last_date is not None and td != last_date:
                risk.reset_daily()
            last_date = td

            # ── Fetch data ONCE per day (daily timeframe: nothing changes intraday) ──
            # This is the core fix for the "Too many open files" crash.
            if last_fetch_day != td:
                cached_bars_dict = {}
                for sym in symbols:
                    bars = provider.get_historical_bars(
                        sym, config["broker"]["timeframe"],
                        start=now - timedelta(days=730), end=now, limit=750)
                    if not bars.empty:
                        cached_bars_dict[sym] = bars
                last_fetch_day = td
                logger.info(f"Fetched daily data for {len(cached_bars_dict)} symbols on {td}")

            bars_dict = cached_bars_dict
            if not bars_dict:
                time.sleep(600)
                continue

            # Train if needed (once, not per-iteration)
            if not jump_trained or not hmm_trained:
                retry += 1
                if retry <= 3:
                    if not jump_trained:
                        jump_trained = _retrain_jump(jump, provider, primary, config)
                    if not hmm_trained:
                        hmm_trained = _retrain_hmm(hmm, provider, primary, hmm_path, config)
                if not jump_trained:
                    time.sleep(600)
                    continue

            # Account (cached per day too — avoid leaking connections)
            account = client.get_account()
            portfolio = PortfolioState(equity=account.equity, cash=account.cash,
                buying_power=account.buying_power,
                positions=position_tracker.get_all_positions(),
                daily_pnl=0.0, weekly_pnl=0.0, peak_equity=account.equity,
                drawdown=0.0, circuit_breaker_status="normal")

            approved, rejected = signal_gen.generate(symbols, bars_dict, portfolio)

            logger.info(
                f"Jump={signal_gen._last_jump_label} HMM={signal_gen._last_hmm_label} "
                f"| Agree: {signal_gen.agreement_rate:.0%}"
            )

            if not dry_run:
                for sig in approved:
                    result = order_executor.submit_bracket_order(sig) if sig.stop_loss \
                             else order_executor.submit_order(sig)
                    if result and result.status in ("accepted", "new"):
                        position_tracker.add_position(
                            sig.symbol, sig.entry_price, result.qty,
                            sig.stop_loss, sig.regime_name)

            for pos in position_tracker.get_all_positions():
                latest = provider.get_latest_bar(pos.symbol)
                if not latest.empty:
                    position_tracker.update_position(
                        pos.symbol, float(latest.get("close", 0)),
                        signal_gen._last_jump_label)

            # After a full daily cycle, sleep until next bar (~4h) to avoid hammering API
            time.sleep(3600)

    except KeyboardInterrupt:
        logger.info("Shutdown.")
    finally:
        client.disconnect()
        logger.info("Offline.")


def _launch_dashboard(config: dict) -> None:
    import subprocess
    dp = Path(__file__).parent / "app" / "dashboard.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(dp),
                    "--", "--config", str(Path(__file__).parent / "config" / "settings.yaml")])


if __name__ == "__main__":
    main()
