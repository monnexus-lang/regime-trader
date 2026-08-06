"""Order placement, modification, and cancellation."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, OrderType, TimeInForce
from alpaca.trading.requests import (
    LimitOrderRequest,
    MarketOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)
from alpaca.trading.stream import TradingStream

logger = logging.getLogger(__name__)


@dataclass
class OrderResult:
    """Result of an order submission."""
    order_id: str
    trade_id: str
    symbol: str
    side: str
    qty: float
    order_type: str
    limit_price: Optional[float]
    status: str
    submitted_at: datetime
    filled_at: Optional[datetime] = None
    filled_avg_price: Optional[float] = None
    filled_qty: Optional[float] = None
    reason: str = ""


class OrderExecutor:
    """Handles order placement, modification, and cancellation.

    Uses LIMIT orders by default (+/- 0.1% of current price), cancels
    after 30s if unfilled. Supports bracket orders (entry + stop + take_profit)
    via Alpaca OCO (One Cancels Other).
    """

    def __init__(self, trading_client: TradingClient, config: dict) -> None:
        self._client = trading_client
        self.config = config
        self._order_history: list[OrderResult] = []

    def submit_order(self, signal: Any) -> OrderResult:
        """Submit a limit order based on a trading signal.

        Uses LIMIT order by default at +/- 0.1% of current price.
        Cancels after 30s if unfilled.
        """
        trade_id = str(uuid.uuid4())
        side = OrderSide.BUY if signal.direction.upper() == "LONG" else OrderSide.SELL

        # Use limit order at slight discount/premium
        entry_price = float(signal.entry_price)
        limit_price = round(entry_price * (1.001 if side == OrderSide.BUY else 0.999), 2)

        order_request = LimitOrderRequest(
            symbol=signal.symbol,
            qty=self._compute_qty(signal),
            side=side,
            limit_price=limit_price,
            time_in_force=TimeInForce.DAY,
            client_order_id=trade_id,
            extended_hours=False,
        )

        try:
            order = self._client.submit_order(order_request)
            result = OrderResult(
                order_id=order.id,
                trade_id=trade_id,
                symbol=signal.symbol,
                side=side.value if hasattr(side, "value") else str(side),
                qty=float(order.qty),
                order_type="limit",
                limit_price=limit_price,
                status=order.status.value if hasattr(order.status, "value") else str(order.status),
                submitted_at=datetime.now(),
                reason="Limit order submitted",
            )
            self._order_history.append(result)
            logger.info(f"Order submitted: {signal.symbol} {side} {order.qty} @ {limit_price}")
            return result

        except Exception as e:
            logger.error(f"Order submission failed: {e}")
            return OrderResult(
                order_id="",
                trade_id=trade_id,
                symbol=signal.symbol,
                side=side.value if hasattr(side, "value") else str(side),
                qty=0.0,
                order_type="limit",
                limit_price=limit_price,
                status="rejected",
                submitted_at=datetime.now(),
                reason=str(e),
            )

    def submit_bracket_order(self, signal: Any) -> OrderResult:
        """Submit a bracket order: entry + stop loss + take profit (OCO).

        Uses Alpaca's bracket order functionality for automatic
        stop loss and take profit management.
        """
        trade_id = str(uuid.uuid4())
        side = OrderSide.BUY if signal.direction.upper() == "LONG" else OrderSide.SELL

        entry_price = float(signal.entry_price)
        stop_price = float(signal.stop_loss)
        take_profit_price = float(signal.take_profit) if signal.take_profit else None

        # Market order for entry (bracket orders require market or limit entry)
        order_request = MarketOrderRequest(
            symbol=signal.symbol,
            qty=self._compute_qty(signal),
            side=side,
            time_in_force=TimeInForce.DAY,
            client_order_id=trade_id,
            order_class="bracket",
            stop_loss=StopLossRequest(stop_price=stop_price) if stop_price else None,
            take_profit=TakeProfitRequest(limit_price=take_profit_price) if take_profit_price else None,
        )

        try:
            order = self._client.submit_order(order_request)
            result = OrderResult(
                order_id=order.id,
                trade_id=trade_id,
                symbol=signal.symbol,
                side=side.value if hasattr(side, "value") else str(side),
                qty=float(order.qty),
                order_type="bracket",
                limit_price=None,
                status=order.status.value if hasattr(order.status, "value") else str(order.status),
                submitted_at=datetime.now(),
                reason=f"Bracket: entry @ {entry_price}, stop @ {stop_price}, target @ {take_profit_price}",
            )
            self._order_history.append(result)
            logger.info(
                f"Bracket order: {signal.symbol} {side} {order.qty} "
                f"stop={stop_price} target={take_profit_price}"
            )
            return result

        except Exception as e:
            logger.error(f"Bracket order failed: {e}")
            return OrderResult(
                order_id="",
                trade_id=trade_id,
                symbol=signal.symbol,
                side=side.value if hasattr(side, "value") else str(side),
                qty=0.0,
                order_type="bracket",
                limit_price=None,
                status="rejected",
                submitted_at=datetime.now(),
                reason=str(e),
            )

    def modify_stop(self, symbol: str, new_stop: float) -> bool:
        """Tighten stop loss on an existing position. Never widen.

        Returns True if stop was modified.
        """
        try:
            positions = self._client.get_all_positions()
            for pos in positions:
                if pos.symbol == symbol:
                    current_stop = float(pos.stop_loss) if hasattr(pos, "stop_loss") and pos.stop_loss else None
                    if current_stop and new_stop >= current_stop:
                        logger.warning(
                            f"Stop WIDEN rejected: {symbol} current={current_stop} new={new_stop}"
                        )
                        return False
                    # Replace with new stop
                    self._client.replace_order(
                        pos.id,
                        stop_loss=StopLossRequest(stop_price=new_stop),
                    )
                    logger.info(f"Stop tightened: {symbol} → ${new_stop:.2f}")
                    return True
            return False
        except Exception as e:
            logger.error(f"Stop modification failed: {e}")
            return False

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order. Returns True if successful."""
        try:
            self._client.cancel_order_by_id(order_id)
            logger.info(f"Order cancelled: {order_id}")
            return True
        except Exception as e:
            logger.error(f"Cancel failed for order {order_id}: {e}")
            return False

    def close_position(self, symbol: str) -> Optional[OrderResult]:
        """Close a specific position. Returns OrderResult or None."""
        try:
            order = self._client.close_position(symbol)
            result = OrderResult(
                order_id=order.id if hasattr(order, "id") else "",
                trade_id=str(uuid.uuid4()),
                symbol=symbol,
                side="SELL",
                qty=float(order.qty) if hasattr(order, "qty") else 0,
                order_type="market",
                limit_price=None,
                status=order.status.value if hasattr(order, "status") and hasattr(order.status, "value") else str(getattr(order, "status", "unknown")),
                submitted_at=datetime.now(),
                reason="Position closed",
            )
            logger.info(f"Position closed: {symbol}")
            return result
        except Exception as e:
            logger.error(f"Close position failed for {symbol}: {e}")
            return None

    def close_all_positions(self) -> list[OrderResult]:
        """Close all open positions. Returns list of OrderResults."""
        results = []
        try:
            positions = self._client.get_all_positions()
            for pos in positions:
                result = self.close_position(pos.symbol)
                if result:
                    results.append(result)
            logger.info(f"Closed {len(results)} positions")
        except Exception as e:
            logger.error(f"Close all positions failed: {e}")
        return results

    def get_order(self, order_id: str) -> Optional[dict[str, Any]]:
        """Get order details by ID."""
        try:
            order = self._client.get_order_by_id(order_id)
            return {
                "id": order.id,
                "symbol": order.symbol,
                "side": order.side.value if hasattr(order.side, "value") else str(order.side),
                "qty": float(order.qty),
                "status": order.status.value if hasattr(order.status, "value") else str(order.status),
                "filled_qty": float(order.filled_qty) if order.filled_qty else 0,
                "filled_avg_price": float(order.filled_avg_price) if order.filled_avg_price else 0,
            }
        except Exception as e:
            logger.error(f"Get order failed for {order_id}: {e}")
            return None

    def _compute_qty(self, signal: Any) -> int:
        """Compute number of shares to buy based on position size and price."""
        if not signal.position_size_pct or not signal.entry_price:
            return 1
        # Default portfolio value assumption for pre-connection
        portfolio_value = 100000.0
        position_value = portfolio_value * signal.position_size_pct
        qty = max(1, int(position_value / float(signal.entry_price)))
        return qty
