#!/bin/bash
# Watchdog — restarts regime-trader if it dies.
# NOTE: the process cmd is ".venv/bin/python main.py ..." (relative path),
# so the pgrep pattern must NOT include the full directory path.
cd /home/ubuntu/regime-trader

if ! pgrep -f "\.venv/bin/python main\.py" > /dev/null 2>&1; then
    echo "$(date) Bot not running. Restarting..." >> /home/ubuntu/regime-trader/watchdog.log
    setsid nohup .venv/bin/python main.py --dry-run --symbols SPY QQQ AAPL MSFT NVDA \
        > /home/ubuntu/regime-trader/bot.log 2>&1 < /dev/null &
    echo "$(date) Restarted with PID $!" >> /home/ubuntu/regime-trader/watchdog.log
fi
