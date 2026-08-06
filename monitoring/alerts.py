"""Email and webhook alerts for critical trading events."""

from __future__ import annotations

import json
import logging
import smtplib
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from typing import Any, Optional

import requests

logger = logging.getLogger(__name__)


@dataclass
class Alert:
    """Structured alert message."""
    severity: str  # "info", "warning", "critical"
    title: str
    message: str
    timestamp: datetime
    data: Optional[dict[str, Any]] = None


class AlertManager:
    """Manages email and webhook alerts for critical events.

    Features:
        - Rate limiting (min N minutes between identical alerts)
        - Email alerts via SMTP (optional)
        - Webhook alerts (Slack, custom endpoints)
        - Console fallback
    """

    def __init__(self, config: dict) -> None:
        self.config = config
        self._rate_limits: dict[str, datetime] = {}
        self._alert_history: list[Alert] = []
        self._rate_limit_minutes: int = config.get("alert_rate_limit_minutes", 15)

    def send_alert(self, severity: str, title: str, message: str, data: Optional[dict] = None) -> bool:
        """Send an alert through all configured channels.

        Respects rate limiting. Returns True if delivered through at least one channel.
        """
        alert_key = f"{severity}:{title}"
        if not self._check_rate_limit(alert_key):
            logger.debug(f"Alert rate-limited: {alert_key}")
            return False

        alert = Alert(
            severity=severity,
            title=title,
            message=message,
            timestamp=datetime.now(),
            data=data,
        )

        self._alert_history.append(alert)
        delivered = False

        # Try all channels
        if self._send_email(alert):
            delivered = True
        if self._send_webhook(alert):
            delivered = True

        # Console fallback always works
        self._log_console(alert)
        delivered = True

        return delivered

    def _check_rate_limit(self, alert_key: str) -> bool:
        """Check if this alert type is rate-limited. Returns True if allowed."""
        now = datetime.now()
        if alert_key in self._rate_limits:
            elapsed = (now - self._rate_limits[alert_key]).total_seconds()
            if elapsed < self._rate_limit_minutes * 60:
                return False

        self._rate_limits[alert_key] = now
        return True

    def _send_email(self, alert: Alert) -> bool:
        """Send alert via SMTP email."""
        try:
            smtp_host = self.config.get("smtp_host", "")
            smtp_port = self.config.get("smtp_port", 587)
            username = self.config.get("email_username", "")
            password = self.config.get("email_password", "")
            from_addr = self.config.get("email_from", username)
            to_addr = self.config.get("email_to", "")

            if not all([smtp_host, username, password, to_addr]):
                return False

            msg = MIMEText(
                f"Severity: {alert.severity}\n"
                f"Time: {alert.timestamp}\n\n"
                f"{alert.message}\n\n"
                f"Data: {json.dumps(alert.data, default=str) if alert.data else 'N/A'}"
            )
            msg["Subject"] = f"[{alert.severity.upper()}] {alert.title}"
            msg["From"] = from_addr
            msg["To"] = to_addr

            with smtplib.SMTP(smtp_host, smtp_port) as server:
                server.starttls()
                server.login(username, password)
                server.send_message(msg)

            logger.info(f"Email alert sent: {alert.title}")
            return True

        except Exception as e:
            logger.warning(f"Email alert failed: {e}")
            return False

    def _send_webhook(self, alert: Alert) -> bool:
        """Send alert via webhook (Slack, custom)."""
        try:
            webhook_url = self.config.get("webhook_url", "")
            if not webhook_url:
                return False

            payload = {
                "text": f"*[{alert.severity.upper()}] {alert.title}*\n{alert.message}",
                "attachments": [
                    {
                        "color": "danger" if alert.severity == "critical" else "warning",
                        "fields": [
                            {"title": "Severity", "value": alert.severity, "short": True},
                            {"title": "Time", "value": str(alert.timestamp), "short": True},
                        ],
                    }
                ],
            }

            resp = requests.post(webhook_url, json=payload, timeout=10)
            if resp.status_code == 200:
                logger.info(f"Webhook alert sent: {alert.title}")
                return True

            logger.warning(f"Webhook returned {resp.status_code}")
            return False

        except Exception as e:
            logger.warning(f"Webhook alert failed: {e}")
            return False

    def _log_console(self, alert: Alert) -> None:
        """Log alert to console as fallback."""
        log_msg = f"[{alert.severity.upper()}] {alert.title}: {alert.message[:200]}"
        if alert.severity == "critical":
            logger.critical(log_msg)
        elif alert.severity == "warning":
            logger.warning(log_msg)
        else:
            logger.info(log_msg)

    def get_alert_history(
        self,
        since: Optional[datetime] = None,
        severity: Optional[str] = None,
        limit: int = 100,
    ) -> list[Alert]:
        """Get recent alert history with optional filtering."""
        alerts = self._alert_history

        if since:
            alerts = [a for a in alerts if a.timestamp >= since]
        if severity:
            alerts = [a for a in alerts if a.severity == severity]

        return alerts[-limit:]


# ── Drift Monitor ──────────────────────────────────────────────

BACKTEST_BASELINE_AGREEMENT: dict[str, float] = {
    "BEAR": 0.72, "BULL": 0.68, "NEUTRAL": 0.65,
}
DEFAULT_MAX_DEVIANCE: float = 0.15


class DriftMonitor:
    """Monitors live-vs-backtest drift in regime detection.

    Compares rolling agreement rates between Jump Model and HMM against
    backtest-calibrated baselines (from 6 crisis windows, 2008-2024).
    Alerts if live behavior diverges for more than N consecutive days.
    """

    def __init__(self, config: dict, alert_manager: AlertManager) -> None:
        self.config = config
        self.alert = alert_manager
        self._daily_logs: dict[str, dict[str, float]] = {}
        self._drift_days: int = 0
        self._max_drift_days: int = config.get("max_consecutive_drift_days", 10)
        self._window: int = config.get("comparison_window", 30)
        self._max_dev: float = config.get("max_agreement_deviance", DEFAULT_MAX_DEVIANCE)
        self._enabled: bool = config.get("enabled", True)

    def record_cycle(self, date_key: str, regime: str, agree_rate: float) -> None:
        """Record one trading cycle's regime and agreement rate."""
        if not self._enabled:
            return
        self._daily_logs[date_key] = {"regime": regime, "agreement": agree_rate}

    def check_drift(self, current_date: datetime.date) -> Optional[str]:
        """Compare recent agreement rates vs backtest baseline.

        Returns an alert message if drift exceeds threshold for consecutive days,
        None otherwise.
        """
        if not self._enabled or len(self._daily_logs) < 5:
            return None

        recent = sorted(self._daily_logs.items(), key=lambda x: x[0])[-self._window:]
        if len(recent) < 5:
            return None

        regime_rates: dict[str, list[float]] = {}
        for date_key, data in recent:
            r = data["regime"]
            if r not in regime_rates:
                regime_rates[r] = []
            regime_rates[r].append(data["agreement"])

        alerts = []
        for regime, rates in regime_rates.items():
            if regime not in BACKTEST_BASELINE_AGREEMENT:
                continue
            live_avg = sum(rates) / len(rates)
            baseline = BACKTEST_BASELINE_AGREEMENT[regime]
            deviance = abs(live_avg - baseline)
            if deviance > self._max_dev:
                alerts.append(f"{regime}: live={live_avg:.2f} vs baseline={baseline:.2f} (Δ={deviance:.2f})")

        if alerts:
            self._drift_days += 1
        else:
            self._drift_days = 0

        if self._drift_days >= self._max_drift_days:
            msg = f"Drift alert ({self._drift_days} days): " + "; ".join(alerts)
            self.alert.send_alert("warning", "Regime Drift Detected", msg)
            self._drift_days = 0
            return msg

        return None
