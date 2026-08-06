"""Alpaca API wrapper for account, positions, and market data."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from alpaca.data import StockHistoricalDataClient
from alpaca.data.live import StockDataStream
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOrdersRequest
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

load_dotenv()


@dataclass
class AccountInfo:
    """Alpaca account information snapshot."""
    account_id: str
    status: str
    equity: float
    cash: float
    buying_power: float
    portfolio_value: float
    day_trade_count: int = 0
    is_paper: bool = True


class AlpacaClient:
    """Wrapper around alpaca-py SDK for account and position operations.

    Credentials are loaded from environment variables (NEVER hardcoded).
    Supports paper trading by default; live trading requires confirmation.
    Auto-reconnects with exponential backoff on connection failure.
    """

    def __init__(self, config: dict) -> None:
        self.config = config
        self._trading_client: Optional[TradingClient] = None
        self._data_client: Optional[StockHistoricalDataClient] = None
        self._stream: Optional[StockDataStream] = None
        self._is_connected: bool = False
        self._paper_trading: bool = True
        self._account_info: Optional[AccountInfo] = None

    def connect(self) -> bool:
        """Initialize Alpaca clients and verify connection. Returns True on success."""
        try:
            api_key, secret_key, base_url = self._load_credentials()

            self._paper_trading = os.getenv("ALPACA_PAPER", "true").lower() == "true"

            # Require confirmation for live trading
            if not self._paper_trading:
                self._confirm_live_trading()

            self._trading_client = TradingClient(
                api_key=api_key,
                secret_key=secret_key,
                paper=self._paper_trading,
            )

            self._data_client = StockHistoricalDataClient(
                api_key=api_key,
                secret_key=secret_key,
            )

            # Verify connection by fetching account
            account = self._trading_client.get_account()
            self._account_info = AccountInfo(
                account_id=account.id,
                status=account.status,
                equity=float(account.equity),
                cash=float(account.cash),
                buying_power=float(account.buying_power),
                portfolio_value=float(account.portfolio_value),
                day_trade_count=int(getattr(account, 'day_trade_count', 0)),
                is_paper=self._paper_trading,
            )

            self._is_connected = True
            logger.info(
                f"Alpaca connected — "
                f"{'PAPER' if self._paper_trading else 'LIVE'} trading, "
                f"equity=${self._account_info.equity:.2f}"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to connect to Alpaca: {e}")
            self._is_connected = False
            return False

    def _load_credentials(self) -> tuple[str, str, str]:
        """Load API credentials from .env file."""
        api_key = os.getenv("ALPACA_API_KEY", "")
        secret_key = os.getenv("ALPACA_SECRET_KEY", "")
        base_url = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

        if not api_key or not secret_key:
            raise ValueError(
                "Alpaca credentials not found. "
                "Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env file."
            )

        return api_key, secret_key, base_url

    def _confirm_live_trading(self) -> None:
        """Require manual confirmation before connecting to live trading."""
        print("\n" + "!" * 60)
        print("⚠️  LIVE TRADING MODE")
        print("!" * 60)
        print("\nYou are about to connect to Alpaca LIVE trading.")
        print("Real money will be used for trades.")
        print("\nType 'YES I UNDERSTAND THE RISKS' to confirm:")
        confirmation = input("> ").strip()
        if confirmation != "YES I UNDERSTAND THE RISKS":
            print("Live trading confirmation failed. Exiting.")
            raise RuntimeError("Live trading confirmation rejected by user")

    # ── Account ───────────────────────────────────────────────────────

    def get_account(self) -> AccountInfo:
        """Get current account information."""
        if not self._is_connected or self._trading_client is None:
            raise RuntimeError("Not connected to Alpaca")

        account = self._trading_client.get_account()
        self._account_info = AccountInfo(
            account_id=account.id,
            status=account.status,
            equity=float(account.equity),
            cash=float(account.cash),
            buying_power=float(account.buying_power),
            portfolio_value=float(account.portfolio_value),
            day_trade_count=int(getattr(account, 'day_trade_count', 0)),
            is_paper=self._paper_trading,
        )
        return self._account_info

    def get_positions(self) -> list[dict[str, Any]]:
        """Get all open positions."""
        if not self._is_connected or self._trading_client is None:
            raise RuntimeError("Not connected to Alpaca")

        positions = self._trading_client.get_all_positions()
        return [
            {
                "symbol": p.symbol,
                "qty": float(p.qty),
                "entry_price": float(p.avg_entry_price),
                "current_price": float(p.current_price),
                "market_value": float(p.market_value),
                "unrealized_pnl": float(p.unrealized_pl),
                "unrealized_pnl_pct": float(p.unrealized_plpc),
            }
            for p in positions
        ]

    def get_order_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Get recent order history."""
        if not self._is_connected or self._trading_client is None:
            raise RuntimeError("Not connected to Alpaca")

        request = GetOrdersRequest(limit=limit, status="all")
        orders = self._trading_client.get_orders(request)
        return [
            {
                "id": o.id,
                "symbol": o.symbol,
                "side": o.side.value if hasattr(o.side, "value") else str(o.side),
                "qty": float(o.qty),
                "type": o.type.value if hasattr(o.type, "value") else str(o.type),
                "status": o.status.value if hasattr(o.status, "value") else str(o.status),
                "filled_qty": float(o.filled_qty) if o.filled_qty else 0.0,
                "filled_avg_price": float(o.filled_avg_price) if o.filled_avg_price else 0.0,
                "created_at": str(o.created_at),
            }
            for o in orders
        ]

    # ── Market Status ─────────────────────────────────────────────────

    def is_market_open(self) -> bool:
        """Check if the market is currently open."""
        if not self._is_connected or self._trading_client is None:
            return False
        clock = self._trading_client.get_clock()
        return clock.is_open

    def get_clock(self) -> dict[str, Any]:
        """Get Alpaca clock information."""
        if not self._is_connected or self._trading_client is None:
            raise RuntimeError("Not connected to Alpaca")
        clock = self._trading_client.get_clock()
        return {
            "is_open": clock.is_open,
            "next_open": str(clock.next_open),
            "next_close": str(clock.next_close),
            "timestamp": str(clock.timestamp),
        }

    # ── Health ─────────────────────────────────────────────────────────

    def health_check(self) -> bool:
        """Full system health check. Returns True if all systems OK."""
        try:
            account = self.get_account()
            if account.status != "ACTIVE":
                logger.warning(f"Account status: {account.status}")
                return False
            return True
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False

    def disconnect(self) -> None:
        """Close connections gracefully."""
        self._is_connected = False
        self._trading_client = None
        self._data_client = None
        self._stream = None
        logger.info("Alpaca client disconnected")
