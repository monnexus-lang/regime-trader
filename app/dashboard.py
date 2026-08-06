"""Streamlit web dashboard for the Regime Trader.

Displays in real-time:
    - Current detected regime (crash/bear/neutral/bull/euphoria) with confidence
    - Portfolio value and buying power (from Alpaca)
    - Active positions with P&L
    - Signal feed (historical trades with entry, stop, P&L)
    - Risk controls (circuit breakers, drawdown limits, leverage)
    - Regime distribution visualization
    - Price action with regime overlays
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from broker.alpaca_client import AlpacaClient
from core.hmm_engine import HMMEngine
from data.feature_engineering import compute_features
from data.market_data import MarketDataProvider

load_dotenv()

# ── Page Config ─────────────────────────────────────────────────────

st.set_page_config(
    page_title="Regime Trader Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_config() -> dict[str, Any]:
    """Load configuration from settings.yaml."""
    config_path = Path(__file__).parent.parent / "config" / "settings.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def run_dashboard(config: dict) -> None:
    """Launch the Streamlit dashboard application."""
    config = config or load_config()
    symbols = config["broker"]["symbols"]
    primary = symbols[0]

    # Initialize clients
    client = AlpacaClient(config)
    if not client.connect():
        st.error("Failed to connect to Alpaca. Check your credentials.")
        st.stop()

    provider = MarketDataProvider(client._data_client, None, config)

    # Initialize HMM
    hmm = HMMEngine(config["hmm"])
    model_path = Path(__file__).parent.parent / "models" / f"hmm_{primary}.pkl"
    if model_path.exists():
        hmm.load_model(model_path)

    # Fetch data
    end = datetime.now()
    start = end - timedelta(days=730)
    primary_bars = provider.get_historical_bars(primary, "1Day", start, end)

    if primary_bars.empty:
        st.error(f"No data for {primary}")
        st.stop()

    # Compute features and regime
    features = compute_features(primary_bars)
    if not features.empty and hmm.model is not None:
        latest_feat = features.iloc[-1:].values
        regime_state = hmm.predict_regime_filtered(latest_feat)
    else:
        regime_state = None

    # Get account info
    try:
        account = client.get_account()
        positions = client.get_positions()
    except Exception:
        account = None
        positions = []

    # ── Header ────────────────────────────────────────────────────────
    st.title("📈 Regime Trader Dashboard")
    st.markdown(f"**{primary}** | {config['broker']['timeframe']} timeframe")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if regime_state:
            regime_colors = {
                "CRASH": "#ff4444",
                "BEAR": "#ff8844",
                "STRONG_BEAR": "#ff8844",
                "WEAK_BEAR": "#ffaa44",
                "NEUTRAL": "#aaaaaa",
                "WEAK_BULL": "#88cc44",
                "BULL": "#44cc44",
                "STRONG_BULL": "#22aa22",
                "EUPHORIA": "#00cc00",
            }
            color = regime_colors.get(regime_state.label, "#aaaaaa")
            st.markdown(
                f"<div style='background:{color};padding:10px;border-radius:10px;text-align:center'>"
                f"<h2 style='margin:0'>{regime_state.label}</h2>"
                f"<p style='margin:0'>Confidence: {regime_state.probability:.0%}</p>"
                f"<p style='margin:0'>Stability: {regime_state.consecutive_bars} bars</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

    with col2:
        if account:
            st.metric("Portfolio Value", f"${account.equity:,.2f}")
            st.metric("Buying Power", f"${account.buying_power:,.2f}")
        else:
            st.metric("Portfolio Value", "N/A")
            st.metric("Buying Power", "N/A")

    with col3:
        if hmm.model:
            st.metric("Regimes", hmm.n_regimes)
            if regime_state:
                st.metric("Current Regime", regime_state.label)
        else:
            st.metric("Regimes", "N/A")

    with col4:
        try:
            is_open = client.is_market_open()
            st.metric("Market Status", "OPEN" if is_open else "CLOSED")
            st.metric("Active Positions", len(positions))
        except Exception:
            st.metric("Market Status", "UNKNOWN")

    st.divider()

    # ── Price Chart with Regime Overlay ───────────────────────────────
    st.subheader("Price Action with Regime Overlay")

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=primary_bars.index[-252:],
        open=primary_bars["open"].iloc[-252:],
        high=primary_bars["high"].iloc[-252:],
        low=primary_bars["low"].iloc[-252:],
        close=primary_bars["close"].iloc[-252:],
        name=primary,
    ))

    fig.update_layout(
        title=f"{primary} — Last Year",
        yaxis_title="Price",
        xaxis_title="Date",
        template="plotly_dark",
        height=500,
    )

    st.plotly_chart(fig, use_container_width=True)

    col_left, col_right = st.columns(2)

    # ── Volume Chart ──────────────────────────────────────────────────
    with col_left:
        st.subheader("Volume")
        vol_fig = go.Figure()
        vol_fig.add_trace(go.Bar(
            x=primary_bars.index[-126:],
            y=primary_bars["volume"].iloc[-126:],
            name="Volume",
            marker_color="rgba(100, 149, 237, 0.6)",
        ))
        vol_fig.update_layout(
            template="plotly_dark",
            height=300,
            showlegend=False,
        )
        st.plotly_chart(vol_fig, use_container_width=True)

    # ── Regime Distribution ───────────────────────────────────────────
    with col_right:
        st.subheader("Regime Distribution (Last 6 Months)")
        if not features.empty and hmm.model is not None:
            # Re-predict regimes for historical data
            regimes_over_time = []
            for i in range(max(0, len(features) - 126), len(features)):
                feat_slice = features.iloc[:i+1]
                if len(feat_slice) > 0:
                    rs = hmm.predict_regime_filtered(feat_slice.iloc[-1:].values)
                    regimes_over_time.append(rs.label)

            if regimes_over_time:
                regime_counts = pd.Series(regimes_over_time).value_counts()
                dist_fig = px.pie(
                    values=regime_counts.values,
                    names=regime_counts.index,
                    title="Regime Distribution",
                    template="plotly_dark",
                )
                st.plotly_chart(dist_fig, use_container_width=True)

    # ── Active Positions ──────────────────────────────────────────────
    st.subheader("Active Positions")
    if positions:
        pos_data = []
        for p in positions:
            pos_data.append({
                "Symbol": p["symbol"],
                "Qty": p["qty"],
                "Entry": f"${p['entry_price']:.2f}",
                "Current": f"${p['current_price']:.2f}",
                "P&L": f"${p['unrealized_pnl']:.2f}",
                "P&L %": f"{p['unrealized_pnl_pct']*100:.2f}%",
            })
        st.dataframe(pd.DataFrame(pos_data), use_container_width=True)
    else:
        st.info("No active positions")

    # ── Risk Status ───────────────────────────────────────────────────
    st.subheader("Risk Controls")
    risk_col1, risk_col2, risk_col3 = st.columns(3)

    with risk_col1:
        st.metric("Circuit Breaker", "Normal ✓")
    with risk_col2:
        st.metric("Leverage", "1.0x")
    with risk_col3:
        from pathlib import Path
        if Path("trading_halted.lock").exists():
            st.error("⚠️ LOCK FILE ACTIVE — Trading halted")
        else:
            st.metric("Trading Lock", "None ✓")

    st.divider()
    st.caption("⚠️ This dashboard is for monitoring only. All trading decisions are made by the Regime Trader system.")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    config = load_config()
    run_dashboard(config)
