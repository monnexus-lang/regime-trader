"""Terminal-based live dashboard using Rich library.

Display layout:
    ┌─────────────────┬─────────────────┬─────────────────┐
    │    REGIME        │   PORTFOLIO      │   RISK STATUS    │
    │   BULL (72%)     │   Equity: $105k  │   DD: 0.3%/3%    │
    │   Stability: 14  │   Daily: +$340   │   Peak: 1.2%/10% │
    │   Flicker: 1/20  │   Alloc: 95%     │   Leverage: 1.0x │
    ├─────────────────┼─────────────────┼─────────────────┤
    │              POSITIONS              │  RECENT SIGNALS  │
    │   SPY | LONG | $520 | +1.2%        │  14:30 SPY 60→95%│
    │   QQQ | LONG | $445 | +0.8%        │  13:00 QQQ 60→95%│
    ├─────────────────────────────────────┴─────────────────┤
    │              REGIME HISTORY OVERLAY                     │
    └─────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


class TerminalDashboard:
    """Rich-formatted terminal dashboard for live monitoring."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self._layout = Layout()
        self._live: Optional[Live] = None
        self._data: dict[str, Any] = {
            "regime": "NEUTRAL",
            "regime_prob": 0.0,
            "stability": 0,
            "flicker": 0,
            "equity": 0.0,
            "daily_pnl": 0.0,
            "allocation": 0.0,
            "leverage": 1.0,
            "daily_dd": 0.0,
            "peak_dd": 0.0,
            "circuit_breaker": "normal",
            "positions": [],
            "recent_signals": [],
            "regime_colors": {
                "CRASH": "red",
                "BEAR": "orange1",
                "STRONG_BEAR": "orange1",
                "WEAK_BEAR": "gold1",
                "NEUTRAL": "grey70",
                "WEAK_BULL": "green",
                "BULL": "green",
                "STRONG_BULL": "bright_green",
                "EUPHORIA": "bright_green",
            },
        }

    def start(self) -> None:
        """Start the live dashboard display."""
        self._layout = self._build_layout()
        from rich.console import Console
        console = Console()
        self._live = Live(self._layout, refresh_per_second=4, screen=True)
        self._live.__enter__()

    def stop(self) -> None:
        """Stop the live dashboard display."""
        if self._live:
            self._live.__exit__(None, None, None)
            self._live = None

    def update(self, data: dict[str, Any]) -> None:
        """Update dashboard with new data and refresh display."""
        self._data.update(data)

        if self._live:
            # Rebuild layout with new data
            self._layout["header"].update(
                Panel(
                    Text(f"Regime Trader — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"),
                    style="bold white on dark_blue",
                )
            )
            self._layout["regime"].update(self._build_regime_panel())
            self._layout["portfolio"].update(self._build_portfolio_panel())
            self._layout["risk"].update(self._build_risk_panel())
            self._layout["positions"].update(self._build_positions_table())
            self._layout["signals"].update(self._build_signals_table())

    def _build_layout(self) -> Layout:
        """Build the dashboard layout structure."""
        layout = Layout()
        layout.split(
            Layout(name="header", size=3),
            Layout(name="main", ratio=1),
            Layout(name="footer", size=1),
        )
        layout["main"].split_row(
            Layout(name="regime"),
            Layout(name="portfolio"),
            Layout(name="risk"),
        )
        layout["main"].split_column(
            Layout(name="top_row", ratio=1),
            Layout(name="bottom_row", ratio=1),
        )
        layout["top_row"].split_row(
            Layout(name="regime"),
            Layout(name="portfolio"),
            Layout(name="risk"),
        )
        layout["bottom_row"].split_row(
            Layout(name="positions", ratio=2),
            Layout(name="signals", ratio=1),
        )

        # Set initial content
        layout["header"].update(
            Panel("Regime Trader — Loading...", style="bold white on dark_blue")
        )
        layout["regime"].update(Panel("Loading..."))
        layout["portfolio"].update(Panel("Loading..."))
        layout["risk"].update(Panel("Loading..."))
        layout["positions"].update(Panel("Loading..."))
        layout["signals"].update(Panel("Loading..."))

        return layout

    def _build_regime_panel(self) -> Panel:
        """Build regime information panel."""
        regime = self._data.get("regime", "UNKNOWN")
        prob = self._data.get("regime_prob", 0.0)
        stability = self._data.get("stability", 0)
        flicker = self._data.get("flicker", 0)
        color = self._data.get("regime_colors", {}).get(regime, "white")

        content = Text()
        content.append(f"\n{regime}\n", style=f"bold {color}")
        content.append(f"Confidence: {prob:.0%}\n")
        content.append(f"Stability: {stability} bars\n")
        content.append(f"Flicker: {flicker}/20\n")

        return Panel(content, title="REGIME", border_style=color)

    def _build_portfolio_panel(self) -> Panel:
        """Build portfolio information panel."""
        equity = self._data.get("equity", 0.0)
        daily_pnl = self._data.get("daily_pnl", 0.0)
        allocation = self._data.get("allocation", 0.0)
        leverage = self._data.get("leverage", 1.0)

        pnl_color = "green" if daily_pnl >= 0 else "red"

        content = Text()
        content.append(f"\nEquity: ${equity:,.2f}\n")
        content.append(f"Daily P&L: ", style="bold")
        content.append(f"${daily_pnl:+,.2f}\n", style=pnl_color)
        content.append(f"Allocation: {allocation:.0%}\n")
        content.append(f"Leverage: {leverage:.2f}x\n")

        return Panel(content, title="PORTFOLIO", border_style="cyan")

    def _build_risk_panel(self) -> Panel:
        """Build risk status panel."""
        daily_dd = self._data.get("daily_dd", 0.0)
        peak_dd = self._data.get("peak_dd", 0.0)
        cb_status = self._data.get("circuit_breaker", "normal")

        cb_colors = {"normal": "green", "reduced": "yellow", "halted": "red", "locked": "red bold"}

        content = Text()
        content.append(f"\nDaily DD: {daily_dd:.1%} / 3%\n")
        content.append(f"Peak DD: {peak_dd:.1%} / 10%\n")
        content.append(f"Circuit Breaker: ", style="bold")
        content.append(f"{cb_status.upper()}\n", style=cb_colors.get(cb_status, "white"))

        return Panel(content, title="RISK STATUS", border_style=cb_colors.get(cb_status, "green"))

    def _build_positions_table(self) -> Panel:
        """Build open positions table."""
        positions = self._data.get("positions", [])

        if not positions:
            return Panel(Text("No open positions"), title="POSITIONS")

        table = Table(title="", box=None)
        table.add_column("Symbol", style="bold")
        table.add_column("Direction")
        table.add_column("Entry")
        table.add_column("Current")
        table.add_column("P&L")

        for pos in positions:
            pnl = pos.get("unrealized_pnl", 0)
            pnl_color = "green" if pnl >= 0 else "red"
            table.add_row(
                pos.get("symbol", ""),
                pos.get("direction", "LONG"),
                f"${pos.get('entry_price', 0):.2f}",
                f"${pos.get('current_price', 0):.2f}",
                Text(f"${pnl:+,.2f}", style=pnl_color),
            )

        return Panel(table, title="POSITIONS")

    def _build_signals_table(self) -> Panel:
        """Build recent signals table."""
        signals = self._data.get("recent_signals", [])

        if not signals:
            return Panel(Text("No recent signals"), title="RECENT SIGNALS")

        content = Text()
        for sig in signals[-5:]:  # Last 5 signals
            content.append(
                f"{sig.get('timestamp', '')} "
                f"{sig.get('symbol', '')} "
                f"{sig.get('action', '')}\n"
            )

        return Panel(content, title="RECENT SIGNALS")
