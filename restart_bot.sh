#!/bin/bash
# Restart regime-trader bot cleanly with setsid (survives SSH disconnect)
cd /home/ubuntu/regime-trader

# Kill any existing bot process (correct pattern: relative path)
pkill -f "\.venv/bin/python main\.py" 2>/dev/null
sleep 2

# Start fully detached with setsid so SSH disconnect doesn't kill it
setsid nohup .venv/bin/python main.py --dry-run --symbols SPY QQQ AAPL MSFT NVDA > bot.log 2>&1 < /dev/null &
echo "Started bot PID $!"
sleep 10
echo "--- Process check ---"
ps -eo pid,etime,cmd | grep "\.venv/bin/python main\.py" | grep -v grep
echo "--- Log tail ---"
tail -8 bot.log
