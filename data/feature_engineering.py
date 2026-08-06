"""Technical indicators and feature computation for HMM input.

All features are computed from OHLCV data and standardized with
rolling z-scores before being fed to the HMM.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def prune_correlated_features(features: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
    """Drop features with |correlation| > threshold to another retained feature.

    Uses a greedy algorithm: computes the correlation matrix, identifies the
    feature pair with the highest correlation, drops the one with higher
    mean absolute correlation to all other features, repeats until no
    |corr| > threshold pairs remain.

    Args:
        features: Standardized feature DataFrame.
        threshold: Correlation threshold (default 0.8).

    Returns:
        DataFrame with reduced feature set (target: 6-9 features).
    """
    remaining = list(features.columns)
    dropped = []

    while True:
        corr = features[remaining].corr().abs()
        corr_arr = corr.values.copy()
        np.fill_diagonal(corr_arr, 0)
        max_corr = float(corr_arr.max())

        if max_corr <= threshold:
            break

        # Find the pair with max correlation
        idx = np.unravel_index(np.argmax(corr_arr), corr_arr.shape)
        col1 = remaining[idx[0]]
        col2 = remaining[idx[1]]

        # Drop the one with higher mean correlation
        mean_corr1 = float(corr_arr[idx[0]].mean())
        mean_corr2 = float(corr_arr[idx[1]].mean())

        if mean_corr1 >= mean_corr2:
            drop_col = col1
        else:
            drop_col = col2

        dropped.append((drop_col, float(max_corr), f"correlated with {col1 if drop_col == col2 else col2} at r={max_corr:.3f}"))
        remaining.remove(drop_col)

    if dropped:
        logger.info("Pruned correlated features:")
        for name, r, reason in dropped:
            logger.info(f"  DROPPED {name} (r={r:.3f}) — {reason}")
    logger.info(f"Features: {len(features.columns)} -> {len(remaining)} retained: {remaining}")

    return features[remaining]


def compute_features(bars: pd.DataFrame, prune: bool = True) -> pd.DataFrame:
    """Compute all HMM input features from OHLCV data.

    Features computed:
        - Returns: log returns (1, 5, 20 periods)
        - Volatility: realized vol (20-period rolling std), vol ratio (5/20)
        - Volume: normalized volume (z-score vs 50-period mean), volume trend
        - Trend: ADX (14-period), slope of 50-period SMA
        - Mean reversion: RSI(14) z-score, distance from 200 SMA as % of price
        - Momentum: ROC (10, 20 period)
        - Range: normalized ATR (14-period ATR / close)

    Args:
        bars: OHLCV DataFrame with columns: open, high, low, close, volume.
              Must have a datetime index.
        prune: If True, prune correlated features (target: 6-9 features).

    Returns:
        DataFrame with all features, standardized via rolling z-scores.
    """
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    volume = bars["volume"]

    features = pd.DataFrame(index=bars.index)

    # 1. Returns: log returns over 1, 5, 20 periods
    returns = _log_returns(close, periods=[1, 5, 20])
    for col in returns.columns:
        features[col] = returns[col]

    # 2. Volatility
    features["realized_vol_20"] = _realized_volatility(close, period=20)
    vol_5 = _realized_volatility(close, period=5)
    vol_20 = features["realized_vol_20"]
    features["vol_ratio_5_20"] = _volatility_ratio(vol_5, vol_20)

    # 3. Volume
    features["norm_volume"] = _normalized_volume(volume, period=50)
    features["volume_trend"] = _volume_trend(volume, period=10)

    # 4. Trend
    features["adx"] = _adx(high, low, close, period=14)
    features["sma_slope_50"] = _sma_slope(close, period=50)

    # 5. Mean reversion
    rsi_14 = _rsi(close, period=14)
    features["rsi_zscore"] = _rsi_zscore(rsi_14, period=252)
    features["dist_from_sma200"] = _distance_from_sma(close, period=200)

    # 6. Momentum
    features["roc_10"] = _roc(close, period=10)
    features["roc_20"] = _roc(close, period=20)

    # 7. Range
    atr_14 = _atr(high, low, close, period=14)
    features["norm_atr"] = _normalized_atr(atr_14, close)

    # Standardize ALL features with rolling z-scores (63-period = ~3 months)
    for col in features.columns:
        if col == "adx":
            features[col] = features[col] / 100.0
        else:
            features[col] = _rolling_zscore(features[col], window=63)

    # Drop rows with NaN (from rolling calculations)
    features = features.dropna()

    # Clip extreme values
    features = features.clip(-5, 5)

    # Optional: prune correlated features (default on)
    if prune:
        features = prune_correlated_features(features, threshold=0.8)

    return features


def _log_returns(close: pd.Series, periods: list[int]) -> pd.DataFrame:
    result = pd.DataFrame(index=close.index)
    log_close = np.log(close)
    for p in periods:
        result[f"log_return_{p}"] = log_close.diff(p)
    return result


def _realized_volatility(close: pd.Series, period: int = 20) -> pd.Series:
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window=period, min_periods=period).std()


def _volatility_ratio(short_vol: pd.Series, long_vol: pd.Series) -> pd.Series:
    ratio = short_vol / long_vol
    return ratio.replace([np.inf, -np.inf], np.nan)


def _normalized_volume(volume: pd.Series, period: int = 50) -> pd.Series:
    rolling_mean = volume.rolling(window=period, min_periods=period).mean()
    rolling_std = volume.rolling(window=period, min_periods=period).std()
    return (volume - rolling_mean) / rolling_std.replace(0, np.nan)


def _volume_trend(volume: pd.Series, period: int = 10) -> pd.Series:
    def _slope(y: np.ndarray) -> float:
        if len(y) < 2:
            return 0.0
        x = np.arange(len(y))
        slope, _ = np.polyfit(x, y, 1)
        return slope
    return volume.rolling(window=period, min_periods=period).apply(_slope, raw=True)


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    plus_dm = high.diff()
    minus_dm = low.diff().multiply(-1)
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    tr = pd.concat([(high - low).abs(), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(window=period, min_periods=period).mean()
    plus_di = 100 * (plus_dm.rolling(window=period, min_periods=period).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.rolling(window=period, min_periods=period).mean() / atr.replace(0, np.nan))
    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    return dx.rolling(window=period, min_periods=period).mean()


def _sma_slope(close: pd.Series, period: int = 50) -> pd.Series:
    sma = close.rolling(window=period, min_periods=period).mean()
    def _slope(y: np.ndarray) -> float:
        if len(y) < 2:
            return 0.0
        x = np.arange(len(y))
        slope, _ = np.polyfit(x, y, 1)
        return slope
    return sma.rolling(window=period, min_periods=period).apply(_slope, raw=True)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _rsi_zscore(rsi: pd.Series, period: int = 252) -> pd.Series:
    return _rolling_zscore(rsi, window=period)


def _distance_from_sma(close: pd.Series, period: int = 200) -> pd.Series:
    sma = close.rolling(window=period, min_periods=period).mean()
    return (close - sma) / close


def _roc(close: pd.Series, period: int) -> pd.Series:
    return close.pct_change(period)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([(high - low).abs(), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period).mean()


def _normalized_atr(atr: pd.Series, close: pd.Series) -> pd.Series:
    return atr / close


def _rolling_zscore(series: pd.Series, window: int = 252) -> pd.Series:
    rolling_mean = series.rolling(window=window, min_periods=window).mean()
    rolling_std = series.rolling(window=window, min_periods=window).std()
    return (series - rolling_mean) / rolling_std.replace(0, np.nan)


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()
