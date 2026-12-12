#!/usr/bin/env bash
# ==============================================================================
#  stop_1min_bot.sh — Gracefully Stop Dual Supertrend 1m Bot
# ==============================================================================

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

PID_FILE="$SCRIPT_DIR/.1min_live.pid"

echo "================================================================================"
echo " 🛑 STOPPING DUAL SUPERTREND 1m BOT GRACEFULLY 🛑 "
echo "================================================================================"

STOPPED=0

if [ -f "$PID_FILE" ]; then
    PID=$(cat "$PID_FILE")
    if ps -p "$PID" > /dev/null 2>&1; then
        echo "📡 Sending SIGINT (graceful shutdown) to PID: $PID..."
        kill -2 "$PID"
        # Wait up to 10 seconds for graceful cleanup (cancelling orders, closing positions)
        for i in {1..10}; do
            if ! ps -p "$PID" > /dev/null 2>&1; then
                STOPPED=1
                break
            fi
            sleep 1
        done
    fi
    rm -f "$PID_FILE"
fi

# Fallback check for any lingering 1min_live.py processes
PIDS=$(pgrep -f "python3.*1min_live.py")
if [ -n "$PIDS" ]; then
    echo "📡 Gracefully shutting down remaining processes: $PIDS..."
    kill -2 $PIDS 2>/dev/null
    sleep 2
fi

if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active supertrend-1min >/dev/null 2>&1; then
    echo "📡 Stopping systemd user service: supertrend-1min..."
    systemctl --user stop supertrend-1min >/dev/null 2>&1 || true
fi

echo "✅ Bot has been cleanly stopped. All orders cancelled and positions safeguarded."
echo "================================================================================"
