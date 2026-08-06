"""Volatility-Based Allocation Strategies.

DESIGN INSIGHT: The HMM excels at detecting VOLATILITY ENVIRONMENTS, not
market direction. Stocks trend upward roughly 70% of the time in
low-volatility periods. The worst drawdowns cluster in high-volatility
spikes. So the strategy is simple:

    Low vol  → be fully invested (calm markets trend up)
    Mid vol  → stay invested if trend intact, reduce if not
    High vol → reduce but stay partially invested (catch V-shaped rebounds)

ALWAYS LONG. NEVER SHORT.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd

from core.hmm_engine import RegimeInfo, RegimeState

from data.feature_engineering import _atr, _ema


@dataclass
class Signal:
    """Trading signal produced by a strategy."""
    symbol: str
    direction: str  # "LONG" or "FLAT"
    confidence: float
    entry_price: float
    stop_loss: float
    take_profit: Optional[float] = None
    position_size_pct: float = 0.60  # 0.60 to 0.95
    leverage: float = 1.0  # 1.0 or 1.25
    regime_id: int = 0
    regime_name: str = ""
    regime_probability: float = 0.0
    timestamp: Any = None
    reasoning: str = ""
    strategy_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ── Base Strategy ────────────────────────────────────────────────────

class BaseStrategy(ABC):
    """Abstract base for all regime-based strategies."""

    def __init__(self, config: dict) -> None:
        self.config = config

    @abstractmethod
    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
    ) -> Optional[Signal]:
        """Generate a trading signal for the given symbol and regime."""
        ...

    def _compute_atr(self, bars: pd.DataFrame, period: int = 14) -> float:
        """Compute current ATR value from bars."""
        return float(_atr(bars["high"], bars["low"], bars["close"], period).iloc[-1])

    def _compute_ema(self, bars: pd.DataFrame, period: int) -> float:
        """Compute current EMA value from bars."""
        return float(_ema(bars["close"], period).iloc[-1])

    def _get_current_price(self, bars: pd.DataFrame) -> float:
        """Get the most recent closing price."""
        return float(bars["close"].iloc[-1])


# ── Strategy Implementations ─────────────────────────────────────────

class LowVolBullStrategy(BaseStrategy):
    """Fully invested in calm, low-volatility conditions.

    - Direction: LONG
    - Allocation: 95% of portfolio
    - Leverage: 1.25x (modest leverage in calm conditions)
    - Stop: max(price - 3 ATR, 50 EMA - 0.5 ATR)
    """

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
    ) -> Optional[Signal]:
        price = self._get_current_price(bars)
        atr = self._compute_atr(bars)
        ema_50 = self._compute_ema(bars, 50)

        # Stop: max(price - 3 ATR, 50 EMA - 0.5 ATR)
        stop_atr = price - 3 * atr
        stop_ema = ema_50 - 0.5 * atr
        stop_loss = max(stop_atr, stop_ema)

        # Take profit: 2x ATR target (standard 1:2 risk-reward)
        take_profit = price + 2 * (price - stop_loss)

        allocation = self.config.get("low_vol_allocation", 0.95)
        leverage = self.config.get("low_vol_leverage", 1.25)

        return Signal(
            symbol=symbol,
            direction="LONG",
            confidence=regime_state.probability,
            entry_price=price,
            stop_loss=round(stop_loss, 2),
            take_profit=round(take_profit, 2),
            position_size_pct=allocation,
            leverage=leverage,
            regime_id=regime_state.state_id,
            regime_name=regime_state.label,
            regime_probability=regime_state.probability,
            timestamp=datetime.now(),
            reasoning=(
                f"LowVolBull: {regime_state.label} ({regime_state.probability:.0%}) — "
                f"fully invested {allocation:.0%} @ {leverage:.2f}x, "
                f"stop={stop_loss:.2f} (ATR={atr:.2f})"
            ),
            strategy_name="LowVolBull",
        )


class MidVolCautiousStrategy(BaseStrategy):
    """Stay invested if trend intact, reduce if not.

    - Direction: LONG
    - If price > 50 EMA: allocation 95%, leverage 1.0x
    - If price <= 50 EMA: allocation 60%, leverage 1.0x
    - Stop: 50 EMA - 0.5 ATR
    """

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
    ) -> Optional[Signal]:
        price = self._get_current_price(bars)
        atr = self._compute_atr(bars)
        ema_50 = self._compute_ema(bars, 50)

        # Check trend: price > 50 EMA?
        trend_intact = price > ema_50

        if trend_intact:
            allocation = self.config.get("mid_vol_allocation_trend", 0.95)
            stop_loss = ema_50 - 0.5 * atr
            reason = f"trend intact (price ${price:.2f} > EMA50 ${ema_50:.2f})"
        else:
            allocation = self.config.get("mid_vol_allocation_no_trend", 0.60)
            stop_loss = ema_50 - 0.5 * atr
            reason = f"trend broken (price ${price:.2f} <= EMA50 ${ema_50:.2f})"

        take_profit = price + 2 * (price - stop_loss)

        return Signal(
            symbol=symbol,
            direction="LONG",
            confidence=regime_state.probability,
            entry_price=price,
            stop_loss=round(stop_loss, 2),
            take_profit=round(take_profit, 2),
            position_size_pct=allocation,
            leverage=1.0,
            regime_id=regime_state.state_id,
            regime_name=regime_state.label,
            regime_probability=regime_state.probability,
            timestamp=datetime.now(),
            reasoning=(
                f"MidVolCautious: {regime_state.label} ({regime_state.probability:.0%}) — "
                f"{reason}, allocation {allocation:.0%}"
            ),
            strategy_name="MidVolCautious",
        )


class HighVolDefensiveStrategy(BaseStrategy):
    """Reduce but stay partially invested to catch V-shaped rebounds.

    - Direction: LONG (NOT short)
    - Allocation: 60% of portfolio
    - Leverage: 1.0x
    - Stop: 50 EMA - 1.0 ATR (wider for volatile conditions)
    """

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
    ) -> Optional[Signal]:
        price = self._get_current_price(bars)
        atr = self._compute_atr(bars)
        ema_50 = self._compute_ema(bars, 50)

        # Wider stop loss for volatile conditions
        stop_loss = ema_50 - 1.0 * atr
        take_profit = price + 2 * (price - stop_loss)

        allocation = self.config.get("high_vol_allocation", 0.60)

        return Signal(
            symbol=symbol,
            direction="LONG",
            confidence=regime_state.probability,
            entry_price=price,
            stop_loss=round(stop_loss, 2),
            take_profit=round(take_profit, 2),
            position_size_pct=allocation,
            leverage=1.0,
            regime_id=regime_state.state_id,
            regime_name=regime_state.label,
            regime_probability=regime_state.probability,
            timestamp=datetime.now(),
            reasoning=(
                f"HighVolDefensive: {regime_state.label} ({regime_state.probability:.0%}) — "
                f"reduced allocation {allocation:.0%}, wide stop "
                f"(EMA50 - {atr:.2f} = {stop_loss:.2f})"
            ),
            strategy_name="HighVolDefensive",
        )


# ── Strategy Orchestrator ────────────────────────────────────────────

class StrategyOrchestrator:
    """Maps detected regimes to appropriate strategies based on volatility rank."""

    def __init__(self, config: dict, regime_infos: list[RegimeInfo]) -> None:
        self.config = config
        self._strategies: dict[int, BaseStrategy] = {}
        self._regime_vol_ranks: dict[int, float] = {}
        self._build_mapping(regime_infos)

    def _build_mapping(self, regime_infos: list[RegimeInfo]) -> None:
        """Sort regimes by expected_volatility and map to strategy classes.

        NOTE: This sort is INDEPENDENT of the label sort (which is by return).
        "BULL" label does NOT mean low vol. The orchestrator ignores labels.
        """
        if not regime_infos:
            return

        n_regimes = len(regime_infos)

        # Sort by expected volatility (ascending)
        sorted_by_vol = sorted(regime_infos, key=lambda r: r.expected_volatility)

        # Assign vol rank (0.0 = lowest vol, 1.0 = highest vol)
        for i, info in enumerate(sorted_by_vol):
            position = i / (n_regimes - 1) if n_regimes > 1 else 0.5
            self._regime_vol_ranks[info.regime_id] = position

            # Map to strategy based on vol position
            if position <= 0.33:
                strategy = LowVolBullStrategy(self.config)
                logger_name = "LowVolBull"
            elif position >= 0.67:
                strategy = HighVolDefensiveStrategy(self.config)
                logger_name = "HighVolDefensive"
            else:
                strategy = MidVolCautiousStrategy(self.config)
                logger_name = "MidVolCautious"

            self._strategies[info.regime_id] = strategy

    def generate_signals(
        self,
        symbols: list[str],
        bars_dict: dict[str, pd.DataFrame],
        regime_state: RegimeState,
        is_flickering: bool,
    ) -> list[Signal]:
        """Generate signals for all symbols based on current regime."""
        if regime_state.state_id not in self._strategies:
            # No strategy for this regime — return neutral signals
            return []

        strategy = self._strategies[regime_state.state_id]
        signals: list[Signal] = []

        # Check uncertainty mode
        uncertainty = (
            is_flickering
            or regime_state.probability < self.config.get("min_confidence", 0.55)
        )
        size_mult = self.config.get("uncertainty_size_mult", 0.50) if uncertainty else 1.0

        for symbol in symbols:
            if symbol not in bars_dict:
                continue

            bars = bars_dict[symbol]
            if len(bars) < 50:  # Need enough bars for indicators
                continue

            signal = strategy.generate_signal(symbol, bars, regime_state)
            if signal is None:
                continue

            # Apply uncertainty adjustment
            if uncertainty:
                signal.position_size_pct *= size_mult
                signal.leverage = min(signal.leverage, 1.0)
                signal.reasoning += " [UNCERTAINTY — size halved]"
                signal.metadata["uncertainty"] = True

            signals.append(signal)

        return signals

    def update_regime_infos(self, regime_infos: list[RegimeInfo]) -> None:
        """Rebuild strategy mapping after HMM retrain."""
        self._strategies.clear()
        self._regime_vol_ranks.clear()
        self._build_mapping(regime_infos)


# ── Backward-Compatible Aliases ──────────────────────────────────────

CrashDefensiveStrategy = HighVolDefensiveStrategy
BearTrendStrategy = HighVolDefensiveStrategy
MeanReversionStrategy = MidVolCautiousStrategy
BullTrendStrategy = LowVolBullStrategy
EuphoriaCautiousStrategy = LowVolBullStrategy

LABEL_TO_STRATEGY: dict[str, type[BaseStrategy]] = {
    "CRASH": HighVolDefensiveStrategy,
    "STRONG_BEAR": HighVolDefensiveStrategy,
    "BEAR": HighVolDefensiveStrategy,
    "WEAK_BEAR": MidVolCautiousStrategy,
    "NEUTRAL": MidVolCautiousStrategy,
    "WEAK_BULL": LowVolBullStrategy,
    "BULL": LowVolBullStrategy,
    "STRONG_BULL": LowVolBullStrategy,
    "EUPHORIA": LowVolBullStrategy,
}
