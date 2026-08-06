"""Structured JSON logging with rotation."""

from __future__ import annotations

import json
import logging
import logging.handlers
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


class StructuredLogger:
    """Structured JSON logger with rotating file handlers.

    Maintains separate log files:
        - main.log: General system events
        - trades.log: All trade executions
        - alerts.log: Alert events
        - regime.log: Regime change events

    Every log entry includes: timestamp, regime, probability, equity,
    positions, daily_pnl (where applicable).
    """

    def __init__(self, log_dir: str = "logs", retention_days: int = 30, max_size_mb: int = 10) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self.max_size_bytes = max_size_mb * 1024 * 1024

        self._main_logger = self._create_logger("regime_trader.main", "main.log")
        self._trade_logger = self._create_logger("regime_trader.trades", "trades.log")
        self._alert_logger = self._create_logger("regime_trader.alerts", "alerts.log")
        self._regime_logger = self._create_logger("regime_trader.regime", "regime.log")

    def _create_logger(self, name: str, filename: str) -> logging.Logger:
        """Create a rotating file logger for a specific category."""
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.handlers.clear()

        handler = logging.handlers.RotatingFileHandler(
            self.log_dir / filename,
            maxBytes=self.max_size_bytes,
            backupCount=5,
        )
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(message)s"
        ))
        logger.addHandler(handler)
        return logger

    def log_system(self, level: str, message: str, **extra: Any) -> None:
        """Log a system event."""
        entry = self._build_entry(level, "system", message, **extra)
        self._log_json(self._main_logger, entry)
        getattr(logging.getLogger("regime_trader.main"), level.lower(), logging.INFO)(message)

    def log_trade(
        self,
        symbol: str,
        action: str,
        price: float,
        size: float,
        pnl: Optional[float] = None,
        **extra: Any,
    ) -> None:
        """Log a trade execution."""
        entry = self._build_entry(
            "INFO", "trade",
            f"{action} {symbol} {size} @ ${price:.2f}",
            symbol=symbol,
            action=action,
            price=price,
            size=size,
            pnl=pnl,
            **extra,
        )
        self._log_json(self._trade_logger, entry)

    def log_alert(self, severity: str, title: str, message: str, **extra: Any) -> None:
        """Log an alert event."""
        entry = self._build_entry(severity, "alert", message, title=title, **extra)
        self._log_json(self._alert_logger, entry)

    def log_regime_change(
        self,
        old_regime: str,
        new_regime: str,
        probability: float,
        equity: float,
        **extra: Any,
    ) -> None:
        """Log a regime change event."""
        entry = self._build_entry(
            "INFO", "regime_change",
            f"{old_regime} → {new_regime} (prob={probability:.2%})",
            old_regime=old_regime,
            new_regime=new_regime,
            probability=probability,
            equity=equity,
            **extra,
        )
        self._log_json(self._regime_logger, entry)

    def _build_entry(self, level: str, category: str, message: str, **extra: Any) -> dict[str, Any]:
        """Build a structured log entry."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "level": level,
            "category": category,
            "message": message,
        }
        entry.update(extra)
        return entry

    def _log_json(self, logger: logging.Logger, entry: dict[str, Any]) -> None:
        """Format and write a structured JSON log entry."""
        logger.info(json.dumps(entry, default=str))

    def cleanup_old_logs(self) -> None:
        """Remove log files older than retention_days."""
        from datetime import timedelta

        cutoff = datetime.now() - timedelta(days=self.retention_days)
        for f in self.log_dir.glob("*.log*"):
            if f.stat().st_mtime < cutoff.timestamp():
                f.unlink()
                logging.getLogger(__name__).info(f"Removed old log: {f}")
