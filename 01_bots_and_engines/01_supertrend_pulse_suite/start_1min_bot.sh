#!/usr/bin/env bash
# ==============================================================================
#  start_1min_bot.sh — Start Dual Supertrend 1m Bot in Background
# ==============================================================================

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

PID_FILE="$SCRIPT_DIR/.1min_live.pid"
LOG_FILE="$SCRIPT_DIR/1min_live.log"

if [ -f "$PID_FILE" ]; then
    PID=$(cat "$PID_FILE")
    if ps -p "$PID" > /dev/null 2>&1; then
        echo "⚠️  Dual Supertrend 1m Bot is already running in background (PID: $PID)."
        echo "📜 View live logs with: tail -f \"$LOG_FILE\""
        exit 0
    fi
fi

if [ -f ".env" ]; then
    ENV_DEMO=$(grep -E '^BYBIT_DEMO=' .env 2>/dev/null | cut -d '=' -f2 | tr -d ' "' | tr '[:upper:]' '[:lower:]')
fi

if [[ "$*" == *"--paper"* ]]; then
    ENV_LABEL="Paper Trading Simulation (Simulated Execution / Zero Risk)"
elif [[ "$*" == *"--mainnet"* ]] || [[ "$*" == *"--live"* ]]; then
    ENV_LABEL="Bybit Live Mainnet (REAL FUNDS)"
elif [[ "$*" == *"--demo"* ]] || [[ "$ENV_DEMO" == "true" ]] || [[ "$ENV_DEMO" == "1" ]]; then
    ENV_LABEL="Bybit Demo API (Simulated Funds / Real Exchange Orderbook)"
else
    ENV_LABEL="Bybit Live Mainnet (REAL FUNDS)"
fi

echo "================================================================================"
echo " ⚡ LAUNCHING DUAL SUPERTREND 1m LIVE BOT IN BACKGROUND ⚡ "
echo "================================================================================"
echo "🕒 Current Time   : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "🎮 Environment    : $ENV_LABEL"
echo "⚙️  Schedule       : 1:00 PM IST to 9:00 PM IST (EOD Auto-Flatten Enabled)"
echo "💰 Margin Sizing  : 15% Compounding Margin @ 10x Leverage (3 Concurrent Slots on Top 3)"
echo "🎯 Profit Target  : 100% Full Exit @ 0.75 R:R (Attached on Limit Order / 0.02% Maker Fee)"
echo "🛡️ Trailing Stop  : 1m ST_Slow Trailing SL (Attached on Limit Order & Trailed Intrabar — No -3% SL)"
if [ -n "$*" ]; then
    echo "⚙️  CLI Arguments  : $*"
fi
echo "📜 Log Destination: $LOG_FILE"
echo "================================================================================"

if command -v systemd-run >/dev/null 2>&1 && systemctl --user is-active dbus >/dev/null 2>&1; then
    systemctl --user stop supertrend-1min >/dev/null 2>&1 || true
    systemctl --user reset-failed supertrend-1min >/dev/null 2>&1 || true
    systemd-run --user --unit=supertrend-1min /bin/bash -c "cd '$SCRIPT_DIR' && exec python3 -u 1min_live.py \"\$@\" >> '$LOG_FILE' 2>&1" bash "$@" >/dev/null 2>&1
    sleep 1.5
    PID=$(systemctl --user show supertrend-1min -p MainPID --value 2>/dev/null)
    if [ -z "$PID" ] || [ "$PID" -eq 0 ]; then
        PID=$(pgrep -f "python3.*1min_live.py" | head -n 1)
    fi
    echo "$PID" > "$PID_FILE"
else
    nohup python3 -u 1min_live.py "$@" </dev/null >> "$LOG_FILE" 2>&1 &
    PID=$!
    disown "$PID" 2>/dev/null || true
    echo "$PID" > "$PID_FILE"
fi

echo "✅ Dual Supertrend 1m Bot successfully started in background (PID: $PID)!"
echo "📜 To view real-time logs, run:"
echo "   tail -f \"$LOG_FILE\""
echo ""
echo "🛑 To stop the bot gracefully, run:"
echo "   ./stop_1min_bot.sh"
echo "================================================================================"
