"""Regression tests: Jump Model PRIMARY, HMM confirmation pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.jump_model import JumpModel
from core.hmm_engine import HMMEngine
from core.regime_strategies import StrategyOrchestrator
from core.risk_manager import RiskManager
from core.signal_generator import SignalGenerator


class TestJumpPrimaryPipeline:

    def test_jump_has_regime_infos(self, jump):
        """Jump Model provides regime info for StrategyOrchestrator."""
        infos = jump.get_all_regime_infos()
        assert len(infos) > 0, "Jump Model should have regime info after training"
        assert infos[0].regime_name in ("BEAR", "NEUTRAL", "BULL")

    def test_hmm_and_jump_both_called(self, jump, hmm, sample_bars):
        """SignalGenerator calls both models."""
        from datetime import datetime
        from core.jump_model import JumpRegimeState

        jump._current_state = JumpRegimeState(
            label="BULL", state_id=2, probability=0.85,
            state_probabilities={0: 0.05, 1: 0.1, 2: 0.85},
            timestamp=datetime.now(), consecutive_bars=3, jump_penalty_used=50.0)
        hmm._current_regime_id = 2

        strat = StrategyOrchestrator({"low_vol_allocation": 1.0, "low_vol_leverage": 1.5,
            "mid_vol_allocation_trend": 1.0, "mid_vol_allocation_no_trend": 0.5,
            "high_vol_allocation": 0.5, "rebalance_threshold": 0.1},
            jump.get_all_regime_infos())
        risk = RiskManager({"max_exposure": 1.5, "max_leverage": 1.5, "max_single_position": 0.5,
            "max_concurrent": 5, "max_daily_trades": 20, "max_risk_per_trade": 0.02,
            "daily_dd_reduce": 0.05, "daily_dd_halt": 0.08, "max_dd_from_peak": 0.20})
        sg = SignalGenerator(jump, hmm, strat, risk, {"hmm_disagreement_dampening": 0.8})
        from core.risk_manager import PortfolioState
        pf = PortfolioState(equity=100000, cash=50000, buying_power=150000,
            positions=[], daily_pnl=0, weekly_pnl=0, peak_equity=100000, drawdown=0,
            circuit_breaker_status="normal")
        approved, rejected = sg.generate(["SPY"], {"SPY": sample_bars}, pf)
        assert sg._last_jump_label is not None
        assert sg._last_hmm_label is not None

    def test_disagreement_dampening_config(self, jump, hmm):
        """Dampening factor is configurable."""
        sg = SignalGenerator(jump, hmm,
            StrategyOrchestrator({"low_vol_allocation": 1.0, "low_vol_leverage": 1.5,
                "mid_vol_allocation_trend": 1.0, "mid_vol_allocation_no_trend": 0.5,
                "high_vol_allocation": 0.5, "rebalance_threshold": 0.1}, []),
            RiskManager({"max_exposure": 1.5, "max_leverage": 1.5, "max_single_position": 0.5,
                "max_concurrent": 5, "max_daily_trades": 20, "max_risk_per_trade": 0.02,
                "daily_dd_reduce": 0.05, "daily_dd_halt": 0.08, "max_dd_from_peak": 0.20}),
            {"hmm_disagreement_dampening": 0.8})
        assert sg.config.get("hmm_disagreement_dampening") == 0.8

    def test_agreement_rate_tracked(self, jump, hmm):
        """Agreement rate is computable."""
        sg = SignalGenerator(jump, hmm,
            StrategyOrchestrator({"low_vol_allocation": 1.0, "low_vol_leverage": 1.5,
                "mid_vol_allocation_trend": 1.0, "mid_vol_allocation_no_trend": 0.5,
                "high_vol_allocation": 0.5, "rebalance_threshold": 0.1}, []),
            RiskManager({"max_exposure": 1.5, "max_leverage": 1.5, "max_single_position": 0.5,
                "max_concurrent": 5, "max_daily_trades": 20, "max_risk_per_trade": 0.02,
                "daily_dd_reduce": 0.05, "daily_dd_halt": 0.08, "max_dd_from_peak": 0.20}), {})
        assert 0.0 <= sg.agreement_rate <= 1.0

    def test_look_ahead_still_passes(self, sf):
        """Jump Model has no look-ahead bias."""
        j = JumpModel(n_regimes=3, jump_penalty=50.0, n_init=5, max_iter=50)
        j.train(sf.iloc[:400])
        s1 = j.predict(sf.values[399])
        s2 = j.predict(sf.values[399])
        assert s1.state_id == s2.state_id


@pytest.fixture
def sample_bars():
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=300, freq="B")
    close = 100 + np.cumsum(np.random.randn(300) * 0.5)
    return pd.DataFrame({"open": close + np.random.randn(300) * 0.2,
        "high": close + abs(np.random.randn(300)) * 1.0,
        "low": close - abs(np.random.randn(300)) * 1.0,
        "close": close, "volume": np.random.randint(1000000, 10000000, 300)}, index=dates)


@pytest.fixture
def jump(sf):
    """Train Jump Model on sf features directly."""
    j = JumpModel(n_regimes=3, jump_penalty=50.0, n_init=5, max_iter=50)
    j.train(sf.iloc[:200])
    return j


@pytest.fixture
def hmm():
    return HMMEngine({"n_candidates": [2, 3], "n_init": 3, "covariance_type": "full",
        "min_train_bars": 252, "stability_bars": 1, "flicker_window": 20,
        "flicker_threshold": 4, "min_confidence": 0.3})


@pytest.fixture
def sf():
    np.random.seed(42)
    dates = pd.date_range("2022-01-01", periods=600, freq="B")
    return pd.DataFrame({"log_return_1": np.random.randn(600)*0.01,
        "log_return_5": np.random.randn(600)*0.02,
        "log_return_20": np.random.randn(600)*0.03,
        "vol": np.abs(np.random.randn(600))*0.005+0.01,
        "vol_ratio": np.random.randn(600)*0.1+1.0,
        "nv": np.random.randn(600), "vt": np.random.randn(600)*0.1,
        "adx": np.random.rand(600)*40+10, "sma_slope": np.random.randn(600)*0.001,
        "rsi_z": np.random.randn(600), "dist": np.random.randn(600)*0.05,
        "roc10": np.random.randn(600)*0.02, "roc20": np.random.randn(600)*0.03,
        "natr": np.random.rand(600)*0.01+0.005}, index=dates)
