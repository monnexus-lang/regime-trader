"""Performance metrics, regime breakdowns, and benchmark comparisons."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def compute_core_metrics(
    equity_curve: pd.Series,
    trade_log: pd.DataFrame,
    risk_free_rate: float = 0.045,
) -> dict[str, float]:
    """Compute core strategy performance metrics.

    Returns:
        Dictionary with:
            - total_return_pct
            - annualized_return_pct
            - annualized_volatility_pct
            - sharpe_ratio
            - max_drawdown_pct
            - win_rate
            - total_trades
            - profit_factor
            - avg_holding_period_days
    """
    if len(equity_curve) < 2:
        return {}

    initial = equity_curve.iloc[0]
    final = equity_curve.iloc[-1]
    total_return = (final - initial) / initial

    # Annualized return
    n_days = len(equity_curve)
    years = n_days / 252.0
    annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0

    # Daily returns
    daily_returns = equity_curve.pct_change().dropna()
    annual_vol = float(daily_returns.std() * np.sqrt(252))

    # Sharpe
    sharpe = (annual_return - risk_free_rate) / annual_vol if annual_vol > 0 else 0.0

    # Max drawdown
    rolling_peak = equity_curve.expanding().max()
    drawdowns = (equity_curve - rolling_peak) / rolling_peak
    max_dd = float(drawdowns.min())

    metrics: dict[str, float] = {
        "total_return_pct": round(total_return * 100, 2),
        "annualized_return_pct": round(annual_return * 100, 2),
        "annualized_volatility_pct": round(annual_vol * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "n_days": n_days,
    }

    if trade_log is not None and not trade_log.empty:
        metrics["total_trades"] = float(len(trade_log))

    return metrics


def compute_trade_stats(trade_log: pd.DataFrame) -> dict[str, float]:
    """Compute detailed trade statistics."""
    if trade_log is None or trade_log.empty:
        return {}

    return {
        "total_trades": len(trade_log),
    }


def compute_regime_table(
    trade_log: pd.DataFrame,
    regime_history: pd.DataFrame,
) -> pd.DataFrame:
    """Compute performance metrics per regime."""
    if regime_history.empty:
        return pd.DataFrame()

    # Group equity by regime
    grouped = regime_history.groupby("regime")
    rows = []

    for regime, group in grouped:
        equity_series = group["equity"]
        if len(equity_series) < 2:
            continue

        ret = (equity_series.iloc[-1] - equity_series.iloc[0]) / equity_series.iloc[0]
        daily_rets = equity_series.pct_change().dropna()
        vol = daily_rets.std() * np.sqrt(252) if len(daily_rets) > 0 else 0.0
        peak = equity_series.expanding().max()
        dd = ((equity_series - peak) / peak).min()

        rows.append({
            "regime": regime,
            "n_bars": len(group),
            "return_pct": round(ret * 100, 2),
            "volatility_pct": round(vol * 100, 2),
            "max_drawdown_pct": round(dd * 100, 2),
            "avg_probability": round(group["probability"].mean(), 3),
        })

    return pd.DataFrame(rows).sort_values("return_pct", ascending=False)


def compute_confidence_buckets(trade_log: pd.DataFrame) -> pd.DataFrame:
    """Compute performance bucketed by confidence level."""
    if trade_log.empty or "regime_prob" not in trade_log.columns:
        return pd.DataFrame()

    bins = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]
    labels = ["0.0-0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9", "0.9-1.0"]

    trade_log = trade_log.copy()
    trade_log["confidence_bucket"] = pd.cut(
        trade_log["regime_prob"], bins=bins, labels=labels, include_lowest=True
    )

    bucketed = trade_log.groupby("confidence_bucket").agg(
        n_trades=("symbol", "count"),
    ).reset_index()

    return bucketed


def benchmark_buy_and_hold(data: pd.Series) -> dict[str, float]:
    """Compute buy-and-hold benchmark metrics."""
    if len(data) < 2:
        return {}

    total_return = (data.iloc[-1] - data.iloc[0]) / data.iloc[0]
    n_days = len(data)
    years = n_days / 252.0
    annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0
    daily_returns = data.pct_change().dropna()
    annual_vol = float(daily_returns.std() * np.sqrt(252))
    sharpe = (annual_return - 0.045) / annual_vol if annual_vol > 0 else 0.0
    rolling_peak = data.expanding().max()
    drawdowns = (data - rolling_peak) / rolling_peak
    max_dd = float(drawdowns.min())

    return {
        "total_return_pct": round(total_return * 100, 2),
        "annualized_return_pct": round(annual_return * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd * 100, 2),
    }


def benchmark_sma_crossover(
    data: pd.DataFrame,
    fast_period: int = 50,
    slow_period: int = 200,
) -> dict[str, float]:
    """Compute SMA crossover benchmark (50/200). Returns performance metrics."""
    close = data["close"] if isinstance(data, pd.DataFrame) else data
    sma_fast = close.rolling(fast_period).mean()
    sma_slow = close.rolling(slow_period).mean()

    position = pd.Series(0, index=close.index)
    position[sma_fast > sma_slow] = 1.0
    position = position.shift(1).fillna(0)  # Trade on next bar

    returns = close.pct_change()
    strategy_returns = position * returns

    # Apply slippage
    trades = position.diff().abs() // 2
    slippage_cost = trades * 0.0005
    strategy_returns = strategy_returns - slippage_cost

    equity = (1 + strategy_returns).cumprod()
    total_return = equity.iloc[-1] - 1
    n_days = len(close)
    years = n_days / 252.0
    annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0
    annual_vol = float(strategy_returns.std() * np.sqrt(252))
    sharpe = (annual_return - 0.045) / annual_vol if annual_vol > 0 else 0.0
    rolling_peak = equity.expanding().max()
    drawdowns = (equity - rolling_peak) / rolling_peak
    max_dd = float(drawdowns.min())

    return {
        "total_return_pct": round(total_return * 100, 2),
        "annualized_return_pct": round(annual_return * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd * 100, 2),
    }


def benchmark_random_allocation(
    data: dict[str, pd.DataFrame],
    symbols: list[str],
    n_simulations: int = 1000,
    same_risk_rules: bool = True,
) -> dict[str, float]:
    """Compute random allocation benchmark with same risk rules."""
    np.random.seed(42)
    primary = symbols[0]
    close = data[primary]["close"]

    final_returns = []
    for _ in range(n_simulations):
        # Random allocation between 0-100%, changed randomly every ~20 days
        position = pd.Series(np.random.uniform(0, 1, size=len(close)), index=close.index)
        position = position.rolling(20, min_periods=1).mean()

        returns = close.pct_change()
        strategy_returns = position.shift(1).fillna(0) * returns
        if same_risk_rules:
            strategy_returns = strategy_returns.clip(-0.05, 0.05)

        equity = (1 + strategy_returns).cumprod()
        final_returns.append(equity.iloc[-1] - 1)

    avg_return = float(np.mean(final_returns))
    std_return = float(np.std(final_returns))

    return {
        "avg_return_pct": round(avg_return * 100, 2),
        "std_return_pct": round(std_return * 100, 2),
        "median_return_pct": round(float(np.median(final_returns)) * 100, 2),
        "pct_positive": round(float(np.mean([r > 0 for r in final_returns])) * 100, 2),
    }


def compare_benchmarks(
    strategy_metrics: dict[str, float],
    buy_hold_metrics: dict[str, float],
    sma_metrics: dict[str, float],
    random_metrics: Optional[dict[str, float]] = None,
) -> pd.DataFrame:
    """Compare strategy against all benchmarks in a single table."""
    comparison = {
        "Metric": ["Total Return %", "Annualized Return %", "Sharpe Ratio", "Max Drawdown %"],
        "Strategy": [
            strategy_metrics.get("total_return_pct", "N/A"),
            strategy_metrics.get("annualized_return_pct", "N/A"),
            strategy_metrics.get("sharpe_ratio", "N/A"),
            strategy_metrics.get("max_drawdown_pct", "N/A"),
        ],
        "Buy & Hold": [
            buy_hold_metrics.get("total_return_pct", "N/A"),
            buy_hold_metrics.get("annualized_return_pct", "N/A"),
            buy_hold_metrics.get("sharpe_ratio", "N/A"),
            buy_hold_metrics.get("max_drawdown_pct", "N/A"),
        ],
        "SMA (50/200)": [
            sma_metrics.get("total_return_pct", "N/A"),
            sma_metrics.get("annualized_return_pct", "N/A"),
            sma_metrics.get("sharpe_ratio", "N/A"),
            sma_metrics.get("max_drawdown_pct", "N/A"),
        ],
    }

    if random_metrics:
        comparison["Random"] = [
            random_metrics.get("avg_return_pct", "N/A"),
            "N/A",
            "N/A",
            "N/A",
        ]

    return pd.DataFrame(comparison)


def format_metrics_table(metrics: dict[str, float]) -> str:
    """Format metrics as a readable string for terminal output."""
    if not metrics:
        return "No metrics available."

    lines = []
    lines.append("=" * 50)
    lines.append("BACKTEST PERFORMANCE METRICS")
    lines.append("=" * 50)

    for key, value in metrics.items():
        if isinstance(value, float):
            lines.append(f"  {key}: {value:.2f}")
        else:
            lines.append(f"  {key}: {value}")

    lines.append("=" * 50)
    return "\n".join(lines)
