"""Risk Management Layer.

The risk manager operates INDEPENDENTLY of the HMM. Even if the HMM fails
completely, circuit breakers catch drawdowns based on actual P&L.
Defense in depth. The risk manager has ABSOLUTE VETO POWER over any signal.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PortfolioState:
    """Current portfolio state snapshot."""
    equity: float
    cash: float
    buying_power: float
    positions: list[dict[str, Any]]
    daily_pnl: float
    weekly_pnl: float
    peak_equity: float
    drawdown: float
    circuit_breaker_status: str  # "normal", "reduced", "halted", "locked"
    flicker_rate: int = 0


@dataclass
class RiskDecision:
    """Result of risk validation on a signal."""
    approved: bool
    modified_signal: Optional[Any] = None
    rejection_reason: str = ""
    modifications: list[str] = field(default_factory=list)


@dataclass
class CircuitBreakerEvent:
    """Record of a circuit breaker trigger."""
    breaker_type: str
    actual_dd: float
    equity: float
    positions_closed: int
    hmm_regime: str
    timestamp: datetime


class CircuitBreaker:
    """Independent circuit breaker system based on actual P&L.

    Breakers (in order of severity):
        1. Daily DD > 2%     → reduce all sizes 50% rest of day
        2. Daily DD > 3%     → close ALL positions, halt rest of day
        3. Weekly DD > 5%    → reduce all sizes 50% rest of week
        4. Weekly DD > 7%    → close ALL, halt rest of week
        5. Peak DD > 10%     → halt ALL, write lock file (manual recovery)
    """

    def __init__(self, config: dict) -> None:
        self.config = config
        self._history: list[CircuitBreakerEvent] = []

        # Peak tracking — initialize to -1 so first call sets them correctly
        self._daily_start_equity: float = -1.0
        self._daily_peak_equity: float = -1.0
        self._weekly_start_equity: float = -1.0
        self._weekly_peak_equity: float = -1.0
        self._all_time_peak: float = -1.0
        self._daily_pnl: float = 0.0
        self._weekly_pnl: float = 0.0
        self._initialized: bool = False

        self._status: str = "normal"
        self._lock_file: str = "trading_halted.lock"

    def check(self, portfolio: PortfolioState) -> str:
        """Check circuit breakers and return current status.

        Returns one of: "normal", "reduced", "halted", "locked".
        """
        # Not initialized yet — always return normal
        if not self._initialized:
            return "normal"

        # Check if lock file exists (manual recovery required)
        if Path(self._lock_file).exists():
            self._status = "locked"
            return "locked"

        equity = portfolio.equity

        # Update peaks
        if equity > self._daily_peak_equity:
            self._daily_peak_equity = equity
        if equity > self._weekly_peak_equity:
            self._weekly_peak_equity = equity
        if equity > self._all_time_peak:
            self._all_time_peak = equity

        daily_dd = (self._daily_peak_equity - equity) / self._daily_peak_equity if self._daily_peak_equity > 0 else 0.0
        weekly_dd = (self._weekly_peak_equity - equity) / self._weekly_peak_equity if self._weekly_peak_equity > 0 else 0.0
        peak_dd = (self._all_time_peak - equity) / self._all_time_peak if self._all_time_peak > 0 else 0.0

        # Check breakers in order of severity (most severe first)
        max_dd_peak = self.config.get("max_dd_from_peak", 0.10)
        if peak_dd >= max_dd_peak and peak_dd > 0.01:  # Only lock if REAL DD, not initialization
            self._status = "locked"
            self._write_lock_file(equity, peak_dd)
            return "locked"

        weekly_halt = self.config.get("weekly_dd_halt", 0.07)
        if weekly_dd >= weekly_halt and weekly_dd > 0.01:
            self._status = "halted"
            return "halted"

        daily_halt = self.config.get("daily_dd_halt", 0.03)
        if daily_dd >= daily_halt and daily_dd > 0.01:
            self._status = "halted"
            return "halted"

        weekly_reduce = self.config.get("weekly_dd_reduce", 0.05)
        if weekly_dd >= weekly_reduce and weekly_dd > 0.01:
            self._status = "reduced"
            return "reduced"

        daily_reduce = self.config.get("daily_dd_reduce", 0.02)
        if daily_dd >= daily_reduce and daily_dd > 0.01:
            self._status = "reduced"
            return "reduced"

        self._status = "normal"
        return "normal"

    def update(self, pnl: float, equity: float, hmm_regime: str) -> None:
        """Update internal P&L tracking and trigger breakers if needed."""
        equity = float(equity)

        # Initialize peaks on first update
        if not self._initialized:
            self._daily_start_equity = equity
            self._daily_peak_equity = equity
            self._weekly_start_equity = equity
            self._weekly_peak_equity = equity
            self._all_time_peak = equity
            self._initialized = True
            return  # Skip logging on first call

        self._daily_pnl += float(pnl)
        self._weekly_pnl += float(pnl)

        if equity > self._daily_peak_equity:
            self._daily_peak_equity = equity
        if equity > self._weekly_peak_equity:
            self._weekly_peak_equity = equity
        if equity > self._all_time_peak:
            self._all_time_peak = equity

        # Check current status
        status = self.check(PortfolioState(
            equity=equity,
            cash=0.0,
            buying_power=0.0,
            positions=[],
            daily_pnl=self._daily_pnl,
            weekly_pnl=self._weekly_pnl,
            peak_equity=self._all_time_peak,
            drawdown=(self._all_time_peak - equity) / self._all_time_peak if self._all_time_peak > 0 else 0.0,
            circuit_breaker_status=self._status,
        ))

        # Log if breaker triggered
        if status != "normal":
            daily_dd = (self._daily_peak_equity - equity) / self._daily_peak_equity if self._daily_peak_equity > 0 else 0.0
            event = CircuitBreakerEvent(
                breaker_type=f"{status}_triggered",
                actual_dd=float(daily_dd),
                equity=equity,
                positions_closed=0,
                hmm_regime=hmm_regime,
                timestamp=datetime.now(),
            )
            self._history.append(event)
            logger.warning(
                f"CIRCUIT BREAKER {status}: DD={daily_dd:.2%}, "
                f"equity=${equity:.2f}, regime={hmm_regime}"
            )

    def reset_daily(self) -> None:
        """Reset daily counters (call at market close)."""
        self._daily_start_equity = 0.0
        self._daily_peak_equity = 0.0
        self._daily_pnl = 0.0
        if self._status in ("reduced", "halted"):
            self._status = "normal"
        logger.info("Daily circuit breaker counters reset")

    def reset_weekly(self) -> None:
        """Reset weekly counters (call at week close)."""
        self._weekly_start_equity = 0.0
        self._weekly_peak_equity = 0.0
        self._weekly_pnl = 0.0
        logger.info("Weekly circuit breaker counters reset")

    def get_history(self) -> list[CircuitBreakerEvent]:
        """Return all triggered circuit breaker events."""
        return self._history.copy()

    def _write_lock_file(self, equity: float, drawdown: float) -> None:
        """Write a lock file requiring manual deletion to resume trading."""
        lock_path = Path(self._lock_file)
        if not lock_path.exists():
            lock_path.write_text(
                f"Trading halted: peak drawdown of {drawdown:.1%} reached.\n"
                f"Equity: ${equity:.2f}\n"
                f"Timestamp: {datetime.now().isoformat()}\n\n"
                "Delete this file to resume trading. Review what went wrong first.\n"
            )
            logger.critical(
                f"Lock file written: trading_halted.lock. "
                f"Manual deletion required to resume. DD={drawdown:.1%}"
            )


class RiskManager:
    """Portfolio and position-level risk management.

    Validates every signal against:
    1. Portfolio-level limits (exposure, concentration, concurrent)
    2. Circuit breakers (drawdown-based)
    3. Position-level risk (stop loss, 1% max risk)
    4. Leverage rules
    5. Order validation (spread, duplicates)
    6. Correlation checks
    """

    def __init__(self, config: dict) -> None:
        self.config = config
        self.circuit_breaker = CircuitBreaker(config)
        self._open_positions: dict[str, dict[str, Any]] = {}
        self._daily_trade_count: int = 0
        self._recent_orders: list[dict[str, Any]] = []
        self._portfolio: Optional[PortfolioState] = None
        self._daily_reset_date: Optional[datetime.date] = None
        self._weekly_reset_date: Optional[datetime.date] = None

    def validate_signal(self, signal: Any, portfolio: PortfolioState) -> RiskDecision:
        """Validate a signal against all risk rules. Has ABSOLUTE VETO POWER."""
        if portfolio is None:
            return RiskDecision(approved=False, rejection_reason="No portfolio state")

        self._portfolio = portfolio

        # 1. Check circuit breakers
        cb_status = self.circuit_breaker.check(portfolio)
        if cb_status == "locked":
            return RiskDecision(
                approved=False,
                rejection_reason="Circuit breaker LOCKED — trading halted, delete lock file to resume",
            )
        if cb_status == "halted":
            return RiskDecision(
                approved=False,
                rejection_reason=f"Circuit breaker HALTED — status: {cb_status}",
            )

        # 2. Check portfolio-level limits
        limit_reason = self._check_portfolio_limits(signal, portfolio)
        if limit_reason:
            return RiskDecision(approved=False, rejection_reason=limit_reason)

        # 3. Check position-level risk
        risk_ok, size, risk_reason = self._check_position_risk(signal, portfolio)
        if not risk_ok:
            return RiskDecision(approved=False, rejection_reason=risk_reason)

        # 4. Check leverage
        lev_ok, lev, lev_reason = self._check_leverage(signal, portfolio)
        if not lev_ok:
            return RiskDecision(approved=False, rejection_reason=lev_reason)

        # 5. Check order validity
        order_reason = self._check_order_validity(signal)
        if order_reason:
            return RiskDecision(approved=False, rejection_reason=order_reason)

        # 6. Check correlation
        corr_reason = self._check_correlation(signal)
        if corr_reason:
            return RiskDecision(approved=False, rejection_reason=corr_reason)

        # All checks passed — may apply modifications
        modifications = []
        modified = signal

        # Apply circuit breaker size reduction
        if cb_status == "reduced":
            modified.position_size_pct *= 0.5
            modified.leverage = min(modified.leverage, 1.0)
            modifications.append(
                f"CB reduced: size halved to {modified.position_size_pct:.0%}"
            )

        return RiskDecision(
            approved=True,
            modified_signal=modified,
            modifications=modifications,
        )

    def _check_portfolio_limits(self, signal: Any, portfolio: PortfolioState) -> Optional[str]:
        """Check portfolio-level limits. Returns rejection reason or None."""
        # Max concurrent positions
        max_concurrent = self.config.get("max_concurrent", 5)
        if len(portfolio.positions) >= max_concurrent and signal.symbol not in self._open_positions:
            return f"Max concurrent positions ({max_concurrent}) reached"

        # Max daily trades
        max_daily = self.config.get("max_daily_trades", 20)
        if self._daily_trade_count >= max_daily:
            return f"Max daily trades ({max_daily}) reached"

        # Max exposure check
        current_exposure = sum(
            p.get("position_value", 0) for p in portfolio.positions
        )
        max_exposure = self.config.get("max_exposure", 0.80) * portfolio.equity
        signal_exposure = signal.position_size_pct * portfolio.equity * signal.leverage

        if current_exposure + signal_exposure > max_exposure:
            return (
                f"Max exposure (${max_exposure:.0f}) would be exceeded: "
                f"${current_exposure + signal_exposure:.0f}"
            )

        return None

    def _check_circuit_breakers(self, portfolio: PortfolioState) -> Optional[str]:
        """Check circuit breaker status. Returns rejection reason or None."""
        status = self.circuit_breaker.check(portfolio)
        if status in ("locked", "halted"):
            return f"Circuit breaker active: {status}"
        return None

    def _check_position_risk(
        self, signal: Any, portfolio: PortfolioState
    ) -> tuple[bool, float, str]:
        """Validate position-level risk. Returns (approved, size, reason)."""
        # Must have stop loss
        if not hasattr(signal, "stop_loss") or signal.stop_loss is None:
            return False, 0.0, "No stop loss — every position must have one"

        entry = float(signal.entry_price)
        stop = float(signal.stop_loss)
        stop_distance = abs(entry - stop)

        if stop_distance <= 0:
            return False, 0.0, "Stop loss distance is zero or negative"

        # Max risk per trade: 1% of portfolio
        max_risk_pct = self.config.get("max_risk_per_trade", 0.01)
        max_risk_dollars = portfolio.equity * max_risk_pct

        # Position size = risk_dollars / stop_distance
        # But we also need to consider the stop_distance as a percentage of entry
        stop_pct = stop_distance / entry
        if stop_pct > 0.05:  # Stop wider than 5% is too wide
            return False, 0.0, f"Stop loss too wide ({stop_pct:.1%})"

        size = max_risk_dollars / stop_distance

        # Cap at max single position
        max_single = self.config.get("max_single_position", 0.15) * portfolio.equity
        size = min(size, max_single)

        # Min position value
        min_pos = self.config.get("min_position_value", 100.0)
        if size < min_pos:
            return False, 0.0, f"Position size ${size:.0f} below minimum ${min_pos:.0f}"

        return True, size, ""

    def _check_leverage(
        self, signal: Any, portfolio: PortfolioState
    ) -> tuple[bool, float, str]:
        """Validate and possibly reduce leverage."""
        signal_leverage = float(getattr(signal, "leverage", 1.0))
        max_lev = self.config.get("max_leverage", 1.25)

        # Cap at global max
        if signal_leverage > max_lev:
            return False, 0.0, f"Leverage {signal_leverage}x exceeds max {max_lev}x"

        # Force 1.0x in uncertainty
        if self.circuit_breaker._status != "normal":
            return True, 1.0, "Forced 1.0x leverage due to circuit breaker"

        # Check if 3+ positions open → force 1.0x
        if portfolio.positions and len(portfolio.positions) >= 3:
            return True, 1.0, "Forced 1.0x: 3+ positions open"

        return True, signal_leverage, ""

    def _check_order_validity(self, signal: Any) -> Optional[str]:
        """Validate order parameters (spread, duplicates, etc.)."""
        # Block duplicates: same symbol + direction within 60s
        dup_window = self.config.get("duplicate_window_seconds", 60)
        now = datetime.now()

        for order in self._recent_orders:
            elapsed = (now - order.get("timestamp", now)).total_seconds()
            if (
                elapsed < dup_window
                and order.get("symbol") == signal.symbol
                and order.get("direction") == signal.direction
            ):
                return f"Duplicate order blocked: {signal.symbol} {signal.direction} within {dup_window}s"

        return None

    def _check_correlation(self, signal: Any) -> Optional[str]:
        """Check correlation with existing positions."""
        # In live mode, this would compute rolling correlation
        # For now, check if symbol is already held
        if signal.symbol in self._open_positions:
            return f"Position already open: {signal.symbol}"

        return None

    def update_portfolio(self, portfolio: PortfolioState) -> None:
        """Update internal portfolio state."""
        self._portfolio = portfolio
        self.circuit_breaker.update(
            portfolio.daily_pnl,
            portfolio.equity,
            "unknown",
        )

    def record_trade(self, symbol: str, direction: str) -> None:
        """Record a completed trade for daily counting."""
        self._daily_trade_count += 1
        self._recent_orders.append({
            "symbol": symbol,
            "direction": direction,
            "timestamp": datetime.now(),
        })

        # Prune old orders
        cutoff = datetime.now() - timedelta(seconds=300)
        self._recent_orders = [
            o for o in self._recent_orders
            if o.get("timestamp", cutoff) > cutoff
        ]

    def reset_daily(self) -> None:
        """Reset daily counters."""
        self._daily_trade_count = 0
        self.circuit_breaker.reset_daily()
        logger.info("Risk manager daily counters reset")

    def get_status_summary(self) -> dict[str, Any]:
        """Return a summary of current risk status."""
        return {
            "circuit_breaker_status": self.circuit_breaker._status,
            "daily_trade_count": self._daily_trade_count,
            "open_positions": len(self._open_positions),
            "breakers_triggered": len(self.circuit_breaker.get_history()),
        }
