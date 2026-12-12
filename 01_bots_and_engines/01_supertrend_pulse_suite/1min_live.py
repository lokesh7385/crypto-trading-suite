#!/usr/bin/env python3
"""
⚡ Dual Supertrend 1m Local PC Live Trading Launcher (1min_live.py) ⚡
=====================================================================
Direct one-command runner for the Multi-Timeframe Dual Supertrend Scalping System.

Configuration & Operational Schedule:
- Schedule: 1:00 PM IST to 9:00 PM IST (EOD Auto-Flattening enabled)
- Margin Sizing: 10% margin per trade @ 10x leverage (Compounding)
- Maximum Concurrent Slots: 5 trades
- Profit Engine: 100% Full Take-Profit at +1.0% (Exchange Limit Reduce-Only) + 1m ST_Slow Trailing SL
- Dynamic Limit Orders: Placed on 1m ST_Fast(21, 1.0) with Post-Only (0.02% Maker fee)
- Trailing Exit: Structural 1m ST_Slow(14, 2.0) Trailing SL + Macro 5m Invalidation (No -3% SL)
- Graceful Shutdown: Captures SIGINT/SIGTERM (Ctrl+C / PC shutdown) and closes flat

Usage:
  # 1. Live Mainnet Trading (Default):
  python3 1min_live.py

  # 2. Paper Simulation (Live market data, simulated orders):
  python3 1min_live.py --paper

  # 3. Bybit Demo Account:
  python3 1min_live.py --demo

  # 4. Background Execution:
  nohup python3 -u 1min_live.py > 1min_live.log 2>&1 &
"""

import argparse
import os
import sys

# Ensure current repository is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from importlib import import_module
try:
    mod = import_module("1min")
    DualSupertrend1mLiveRunner = getattr(mod, "DualSupertrend1mLiveRunner")
except Exception as e:
    import importlib.util
    spec = importlib.util.spec_from_file_location("one_min", os.path.join(os.path.dirname(os.path.abspath(__file__)), "1min.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    DualSupertrend1mLiveRunner = getattr(mod, "DualSupertrend1mLiveRunner")


def main():
    parser = argparse.ArgumentParser(
        description="Dual Supertrend 1m Local PC Live Trading Runner (1min_live.py)",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('--paper', action='store_true', default=False,
                        help='Run in Paper Trading mode (simulated execution with live market data)')
    parser.add_argument('--demo', dest='demo', action='store_true', default=None,
                        help='Use CCXT Demo Trading URL (api-demo.bybit.com)')
    parser.add_argument('--mainnet', '--live', dest='demo', action='store_false',
                        help='Connect to Bybit Live Mainnet API directly (Default if BYBIT_DEMO not in .env)')
    parser.add_argument('--direction', type=str, default='both', choices=['both', 'long', 'short'],
                        help='Allowed trade direction (Default: both)')
    parser.add_argument('--long', '--long_only', dest='direction', action='store_const', const='long',
                        help='Trade LONG positions only')
    parser.add_argument('--short', '--short_only', dest='direction', action='store_const', const='short',
                        help='Trade SHORT positions only')
    parser.add_argument('--both', dest='direction', action='store_const', const='both',
                        help='Trade BOTH Long and Short positions (Default)')
    parser.add_argument('--margin_pct', type=float, default=0.15,
                        help='Margin percentage per trade (Default: 0.15 = 15%% compounding)')
    parser.add_argument('--leverage', type=float, default=10.0,
                        help='Account leverage (Default: 10x)')
    parser.add_argument('--max_notional', type=float, default=500.0,
                        help='Maximum position notional size cap in USDT (Default: $500.00; guards against slippage & excessive risk)')
    parser.add_argument('--max_trades', type=int, default=3,
                        help='Maximum concurrent positions (Default: 3 concurrent slots)')
    parser.add_argument('--min_turnover', type=float, default=3_000_000.0,
                        help='Minimum 24h USD turnover for top gainers (Default: $3,000,000)')
    parser.add_argument('--top_n', type=int, default=3,
                        help='Number of top gainers to scan (Default: 3)')
    parser.add_argument('--min_sl_dist', type=float, default=0.70,
                        help='Minimum distance %% between ST_Fast and ST_Slow (Default: 0.70%%)')
    parser.add_argument('--cooldown', type=int, default=15,
                        help='Post-exit cooldown in 1m bars before re-entering symbol (Default: 15)')
    parser.add_argument('--loss_cooldown', type=int, default=60,
                        help='Cooldown in 1m bars after a STOP LOSS exit before re-entering same symbol (Default: 60)')
    parser.add_argument('--catastrophic_sl', type=float, default=0.025,
                        help='Hard catastrophic stop loss from fill price (Default: 0.025 = 2.5%%)')
    parser.add_argument('--tp_pct', type=float, default=0.006,
                        help='Direct Take Profit target fraction for 100%% full-TP mode (Default: 0.006 = 0.6%% price move, +6%% on margin @ 10x)')
    parser.add_argument('--tp1_pct', type=float, default=0.006,
                        help='TP1 price target fraction for Leg 1 (Default: 0.006 = 0.6%% price move)')
    parser.add_argument('--tp2_pct', type=float, default=0.030,
                        help='TP2 price target fraction for Leg 2 (Default: 0.030 = 3.0%% price move)')
    parser.add_argument('--tp_rr', type=float, default=0.75,
                        help='Optional R:R Take Profit multiplier (Default: 0.75 = 0.75x Slow ST risk distance)')
    parser.add_argument('--full_tp', '--single_tp', dest='split_tp', action='store_false', default=False,
                        help='Enable 100%% Full Take Profit at +1.0%% with Trailing SL (Default: True)')
    parser.add_argument('--split_tp', action='store_true', default=False,
                        help='Enable 50/50 Split Take Profit (50%% @ TP1, 50%% @ TP2 + Trailing SL; Default: False)')
    parser.add_argument('--session_filter', action='store_true', default=True,
                        help='Trade only during active session hours (Default: True)')
    parser.add_argument('--no_session_filter', dest='session_filter', action='store_false',
                        help='Trade 24/7 without session restrictions')
    parser.add_argument('--session_start_ist', type=str, default='13:00',
                        help='Trading session start time in IST (Default: 13:00 = 1:00 PM IST)')
    parser.add_argument('--session_end_ist', type=str, default='21:00',
                        help='Trading session end time in IST (Default: 21:00 = 9:00 PM IST)')
    parser.add_argument('--session_close_eod', action='store_true', default=True,
                        help='Auto-flatten active positions and cancel orders at 9:00 PM IST (Default: True)')
    parser.add_argument('--no_session_close_eod', dest='session_close_eod', action='store_false',
                        help='Leave positions open overnight with trailing stops')
    parser.add_argument('--api_key', type=str, default=None, help='Bybit API Key (defaults to .env)')
    parser.add_argument('--api_secret', type=str, default=None, help='Bybit API Secret (defaults to .env)')
    parser.add_argument('--discord_webhook', type=str, default=None, help='Discord Webhook URL for alerts')
    parser.add_argument('--proxy', type=str, default=None, help='HTTP/HTTPS Proxy URL')

    args = parser.parse_args()
    proxy_url = args.proxy or os.environ.get('HTTPS_PROXY') or os.environ.get('HTTP_PROXY')

    # Record PID for graceful shutdown scripts
    pid_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".1min_live.pid")
    try:
        with open(pid_file, "w") as f:
            f.write(str(os.getpid()))
    except Exception:
        pass

    print("\n" + "=" * 95)
    print(" 🚀 STARTING DUAL SUPERTREND 1m LIVE RUNNER 🚀 ".center(95))
    print("=" * 95)

    runner = DualSupertrend1mLiveRunner(
        paper_mode=args.paper,
        is_demo=args.demo,
        api_key=args.api_key,
        api_secret=args.api_secret,
        webhook_url=args.discord_webhook,
        direction=args.direction,
        margin_pct=args.margin_pct,
        leverage=args.leverage,
        max_trades=args.max_trades,
        min_turnover=args.min_turnover,
        top_n=args.top_n,
        min_sl_dist=args.min_sl_dist,
        cooldown_bars=args.cooldown,
        loss_cooldown_bars=args.loss_cooldown,
        catastrophic_sl=args.catastrophic_sl,
        tp_pct=args.tp_pct,
        tp1_pct=args.tp1_pct,
        tp2_pct=args.tp2_pct,
        tp_rr=args.tp_rr,
        split_tp=args.split_tp,
        session_filter=args.session_filter,
        session_start_ist=args.session_start_ist,
        session_end_ist=args.session_end_ist,
        session_close_eod=args.session_close_eod,
        max_notional=args.max_notional,
        proxy_url=proxy_url
    )

    runner.run_live()


if __name__ == '__main__':
    main()