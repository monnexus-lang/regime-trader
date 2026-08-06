"""Real-time and historical market data fetching via Alpaca + yfinance fallback."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

import pandas as pd
from alpaca.data import StockHistoricalDataClient
from alpaca.data.live import StockDataStream
from alpaca.data.requests import StockBarsRequest, StockLatestBarRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame

logger = logging.getLogger(__name__)


class MarketDataProvider:
    """Provides historical and real-time market data with yfinance fallback."""

    def __init__(self, data_client: StockHistoricalDataClient, stream: StockDataStream, config: dict) -> None:
        self._data_client = data_client
        self._stream = stream
        self.config = config
        self._bar_callbacks: list[Callable] = []

    def get_historical_bars(
        self,
        symbol: str,
        timeframe: str = "1Day",
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: int = 7000,
    ) -> pd.DataFrame:
        if start is None:
            start = datetime.now() - timedelta(days=730)
        if end is None:
            end = datetime.now()

        tf = self._parse_timeframe(timeframe)
        request = StockBarsRequest(symbol_or_symbols=symbol, timeframe=tf, start=start, end=end, limit=limit)

        try:
            bars = self._data_client.get_stock_bars(request)
            if symbol in bars.data:
                df = pd.DataFrame([
                    {"open": bar.open, "high": bar.high, "low": bar.low,
                     "close": bar.close, "volume": bar.volume}
                    for bar in bars.data[symbol]
                ])
                timestamps = [bar.timestamp for bar in bars.data[symbol]]
                df.index = pd.DatetimeIndex(timestamps)
                df.index.name = "timestamp"

                n_days_req = (end - start).days if start and end else 0
                n_days_ret = (df.index[-1] - df.index[0]).days if len(df) > 1 else 0
                # If requested far more than returned, fall back to yfinance
                if n_days_req > 500 and n_days_ret < n_days_req * 0.5:
                    logger.warning(f"Alpaca returned {n_days_ret}d vs {n_days_req}d requested. Using yfinance...")
                    yf_df = self._fetch_yfinance(symbol, start, end)
                    if not yf_df.empty:
                        return yf_df
                return df
            return pd.DataFrame()
        except Exception as e:
            logger.warning(f"Alpaca failed for {symbol}: {e}. Fallback to yfinance...")
            return self._fetch_yfinance(symbol, start, end)

    def _fetch_yfinance(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        try:
            import yfinance as yf
            df = yf.download(symbol, start=start, end=end, interval="1d",
                           auto_adjust=True, progress=False, multi_level_index=False)
            if df.empty:
                return pd.DataFrame()
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.rename(columns={"Open": "open", "High": "high", "Low": "low",
                                    "Close": "close", "Volume": "volume"})
            keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
            df.index.name = "timestamp"
            logger.info(f"Fetched {len(df)} bars for {symbol} via yfinance")
            return df[keep].ffill().bfill()
        except ImportError:
            logger.error("yfinance not installed.")
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"yfinance failed for {symbol}: {e}")
            return pd.DataFrame()

    def get_historical_bars_multi(self, symbols, timeframe="1Day", start=None, end=None):
        result = {}
        for symbol in symbols:
            bars = self.get_historical_bars(symbol, timeframe, start, end)
            if not bars.empty:
                result[symbol] = bars
        return result

    def subscribe_bars(self, symbols, callback): pass
    def subscribe_quotes(self, symbols, callback): pass

    def get_latest_bar(self, symbol):
        try:
            request = StockLatestBarRequest(symbol_or_symbols=symbol)
            bars = self._data_client.get_stock_latest_bar(request)
            if symbol in bars.data:
                bar = bars.data[symbol]
                return pd.Series({"open": bar.open, "high": bar.high, "low": bar.low,
                                  "close": bar.close, "volume": bar.volume})
        except: pass
        return pd.Series()

    def get_latest_quote(self, symbol):
        try:
            request = StockLatestQuoteRequest(symbol_or_symbols=symbol)
            quotes = self._data_client.get_stock_latest_quote(request)
            if symbol in quotes.data:
                q = quotes.data[symbol]
                return float(q.bid_price), float(q.ask_price)
        except: pass
        return 0.0, 0.0

    def get_snapshot(self, symbol):
        bar = self.get_latest_bar(symbol)
        bid, ask = self.get_latest_quote(symbol)
        return {"symbol": symbol, "latest_price": float(bar.get("close", 0)) if not bar.empty else 0.0,
                "bid": bid, "ask": ask, "volume": int(bar.get("volume", 0)) if not bar.empty else 0,
                "timestamp": datetime.now()}

    def register_bar_callback(self, callback): self._bar_callbacks.append(callback)
    def close(self): pass

    def _parse_timeframe(self, tf_str):
        mapping = {"1Min": TimeFrame.Minute, "5Min": TimeFrame(5, TimeFrame.Minute),
                   "15Min": TimeFrame(15, TimeFrame.Minute), "1Hour": TimeFrame.Hour,
                   "1Day": TimeFrame.Day, "1Week": TimeFrame.Week, "1Month": TimeFrame.Month}
        return mapping.get(tf_str, TimeFrame.Day)
