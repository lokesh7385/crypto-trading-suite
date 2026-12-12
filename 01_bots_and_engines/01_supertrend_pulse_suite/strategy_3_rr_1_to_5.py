#!/usr/bin/env python3
"""
Strategy 3: Fixed 1:5 Risk-to-Reward Ratio (Top-Gainer Bidirectional Strategy)
=============================================================================
Rank: #3 BEST FIXED BRACKET TARGET STRATEGY (#1 on 1m, #3 on 5m)
Performance Benchmark (14 Days: 2026-08-01 to 2026-08-15):
- 5m Timeframe : +350%+ Net Return, PF: 1.7+, Max DD: ~29%

Strategy Logic:
- Asset: Daily Top Gainer linear perpetual (turnover >= $3M, non-ST).
- Trend Filter: EMA 50 (Price > EMA 50 = Bullish / Price < EMA 50 = Bearish).
- Entry Trigger: EMA 4 crosses EMA 13 in the direction of the EMA 50 trend.
- Exit Rule: Fixed 1:5.0 Risk-Reward Bracket.
  * Stop Loss: Structural ATR stop (1.5x ATR, min 1%, max 3%).
  * Take Profit: Exactly 5.0x the initial risk (1:5.0 RR).
  * Stop Loss takes strict priority over liquidation.
- Sizing & Compounding: $10 starting balance, 10% margin per trade @ 10x leverage.
- Friction Modeling:
  * Exchange Taker Fee: 0.055% entry + 0.055% exit (0.11% total)
  * Slippage: 0.02% on limit/market entries & exits, 0.05% on Stop Loss triggers
  * Funding Drag: 0.01% per 8-hour interval on open position notional
"""

import argparse
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from market_data_engine import build_daily_calendar, fetch_ohlcv_real

# Load environment
def load_env_file(env_path='.env'):
    if os.path.exists(env_path):
        try:
            with open(env_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        k, v = line.split('=', 1)
                        k = k.strip().strip("'").strip('"')
                        v = v.strip().strip("'").strip('"')
                        if k and k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    load_env_file()

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    import ccxt
    HAS_CCXT = True
except ImportError:
    HAS_CCXT = False

CACHE_DIR = os.path.join(os.getcwd(), "data_cache")


def compute_indicators(df, ema_fast=4, ema_mid=13, ema_slow=50, atr_period=14, direction='long_only', filter_weak=True):
    close = df['close'].values.astype(float)
    high = df['high'].values.astype(float)
    low = df['low'].values.astype(float)
    n = len(df)

    if n < ema_slow:
        df['ema_fast'] = close
        df['ema_mid'] = close
        df['ema_slow'] = close
        df['atr'] = np.zeros(n)
        df['long_signal'] = False
        df['short_signal'] = False
        return df

    ema4 = pd.Series(close).ewm(span=ema_fast, adjust=False).mean().values
    ema13 = pd.Series(close).ewm(span=ema_mid, adjust=False).mean().values
    ema50 = pd.Series(close).ewm(span=ema_slow, adjust=False).mean().values

    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    atr = np.zeros(n)
    if n >= atr_period:
        atr[atr_period - 1] = np.mean(tr[:atr_period])
        for i in range(atr_period, n):
            atr[i] = (atr[i - 1] * (atr_period - 1) + tr[i]) / atr_period

    # RSI (14) for detecting exhausted climax tops and oversold bottoms
    delta = pd.Series(close).diff()
    gain = (delta.where(delta > 0, 0)).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / (loss.replace(0, 1e-9))
    rsi = (100 - (100 / (1 + rs))).values

    # Volume 20-period SMA for institutional continuation filter
    volume = df['volume'].values.astype(float) if 'volume' in df.columns else np.zeros(n)
    vol_sma20 = pd.Series(volume).rolling(window=20, min_periods=1).mean().values

    long_signal = np.zeros(n, dtype=bool)
    short_signal = np.zeros(n, dtype=bool)

    allow_longs = direction in ('long_only', 'both')
    allow_shorts = direction in ('short_only', 'both')

    for i in range(5, n):
        bullish_cross = (ema4[i - 1] <= ema13[i - 1]) and (ema4[i] > ema13[i])
        bearish_cross = (ema4[i - 1] >= ema13[i - 1]) and (ema4[i] < ema13[i])

        bullish_trend = close[i] > ema50[i]
        bearish_trend = close[i] < ema50[i]

        if filter_weak:
            # 1. Candle Body Rule (Upper 60% Close): (close - low) >= 0.40 * (high - low)
            bar_rng = high[i] - low[i]
            upper_40 = ((close[i] - low[i]) >= (0.40 * bar_rng)) if bar_rng > 0 else True

            # 2. Macro Slope Gate: EMA 50 >= 0.9995 * EMA 50[3] (prevents buying active dumps)
            not_dumping = ema50[i] >= (ema50[i - 3] * 0.9995)

            # 3. Smart Climax / Volume Expansion Rule:
            #    Allow entry if RSI <= 75.0 OR if volume confirms institutional continuation (volume > 2.0 * SMA(volume, 20))
            smart_climax = (rsi[i] <= 75.0) or (volume[i] > 2.0 * vol_sma20[i])
            bullish_trend = bullish_trend and not_dumping and smart_climax and upper_40

            # For shorts (if enabled): Only take genuine macro breakdowns
            lower_40 = ((high[i] - close[i]) >= (0.40 * bar_rng)) if bar_rng > 0 else True
            slope_down = ema50[i] < ema50[i - 3]
            not_oversold = rsi[i] >= 25.0
            bearish_trend = bearish_trend and slope_down and not_oversold and lower_40

        if allow_longs and bullish_cross and bullish_trend:
            long_signal[i] = True
        elif allow_shorts and bearish_cross and bearish_trend:
            short_signal[i] = True

    df['ema_fast'] = ema4
    df['ema_mid'] = ema13
    df['ema_slow'] = ema50
    df['atr'] = atr
    df['rsi'] = rsi
    df['long_signal'] = long_signal
    df['short_signal'] = short_signal
    return df


def scan_daily_top_gainers_calendar(start_date_str, days=14, min_turnover=3_000_000, proxy_url=None):
    return build_daily_calendar(start_date_str, days=days, proxy_url=proxy_url)


def fetch_ohlcv(symbol, start_date_str, days=14, timeframe='5m', proxy_url=None):
    return fetch_ohlcv_real(symbol, start_date_str, days=days, timeframe=timeframe, proxy_url=proxy_url)


def run_strategy(dfs_by_symbol, calendar, start_ms, end_ms, tf_mins=5,
                 initial_equity=10.0, margin_pct=0.10, leverage=10.0,
                 taker_fee_rate=0.00055, normal_slippage=0.0002, sl_slippage=0.0005,
                 funding_rate_8h=0.0001, safety_sl_pct=0.03, circuit_breaker=2.0,
                 rr_ratio=5.0, min_notional=5.0, max_notional=500.0, timeframe='5m', proxy_url=None):
    all_timestamps = set()
    for df in dfs_by_symbol.values():
        all_timestamps.update(df['timestamp'].tolist())
    sorted_timestamps = sorted(all_timestamps)

    row_maps = {sym: df.set_index('timestamp') for sym, df in dfs_by_symbol.items()}
    first_sym = list(calendar.values())[0] if calendar else list(dfs_by_symbol.keys())[0]

    current_balance = initial_equity
    active_position = None
    executed_trades = []
    circuit_breaker_tripped = False

    bars_per_8h = max(1, int((8 * 60) / tf_mins))
    min_margin = min_notional / leverage if leverage > 0 else min_notional
    max_margin = (max_notional / leverage) if (max_notional is not None and leverage > 0) else None

    def process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate):
        nonlocal current_balance
        entry_price = pos['entry_price']
        pos_dir = pos['direction']
        order_notional = pos['order_notional']
        qty = pos['qty']
        bars_held = pos['bars_held']

        entry_fee = order_notional * taker_fee_rate
        exit_notional = exit_price * qty
        exit_fee = exit_notional * taker_fee_rate
        total_fees = entry_fee + exit_fee

        entry_slip = order_notional * normal_slippage
        exit_slip = exit_notional * exit_slip_rate
        total_slippage = entry_slip + exit_slip

        funding_events = int(bars_held / bars_per_8h)
        funding_drag = order_notional * (funding_events * funding_rate_8h)

        total_friction = total_fees + total_slippage + funding_drag
        gross_pnl = (exit_price - entry_price) * qty if pos_dir == 'LONG' else (entry_price - exit_price) * qty
        net_pnl = gross_pnl - total_friction
        return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

        current_balance += net_pnl
        cum_roi_pct = ((current_balance - initial_equity) / initial_equity) * 100.0

        executed_trades.append({
            'id': len(executed_trades) + 1,
            'symbol': pos['symbol'],
            'direction': pos_dir,
            'entry_time': datetime.fromtimestamp(pos['entry_time'] / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M'),
            'exit_time': datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M'),
            'entry_price': entry_price,
            'exit_price': exit_price,
            'sl_price': pos['sl_price'],
            'tp_price': pos.get('tp_price'),
            'margin_locked': pos['margin_locked'],
            'order_notional': order_notional,
            'qty': qty,
            'gross_pnl': gross_pnl,
            'exchange_fees': total_fees,
            'slippage_cost': total_slippage,
            'funding_drag': funding_drag,
            'total_friction': total_friction,
            'net_pnl': net_pnl,
            'return_pct': return_pct,
            'ending_balance': current_balance,
            'cumulative_roi_pct': cum_roi_pct,
            'exit_reason': exit_reason,
            'bars_held': bars_held
        })

    def check_and_exit(row, ts):
        nonlocal active_position
        o_price = float(row['open'])
        c_price = float(row['close'])
        h_price = float(row['high'])
        l_price = float(row['low'])

        active_position['bars_held'] += 1
        pos_dir = active_position['direction']
        entry_price = active_position['entry_price']
        curr_sl = active_position['sl_price']
        curr_tp = active_position['tp_price']
        liq_price = entry_price * 0.90 if pos_dir == 'LONG' else entry_price * 1.10

        exit_price = None
        exit_reason = None
        exit_slip_rate = normal_slippage

        if pos_dir == 'LONG':
            if l_price <= curr_sl:
                exit_slip_rate = sl_slippage
                if o_price < curr_sl:
                    if o_price <= liq_price:
                        exit_price = liq_price
                        exit_reason = 'Liquidation (Gap Down Below 10x Margin)'
                    else:
                        exit_price = o_price * (1.0 - sl_slippage)
                        exit_reason = 'Stop Loss (Gap Fill)'
                else:
                    exit_price = curr_sl * (1.0 - sl_slippage)
                    exit_reason = 'Stop Loss'
            elif h_price >= curr_tp:
                if o_price > curr_tp:
                    exit_price = o_price * (1.0 - normal_slippage)
                else:
                    exit_price = curr_tp * (1.0 - normal_slippage)
                exit_reason = f'Take Profit (1:{rr_ratio:.1f} RR)'
        else:  # SHORT
            if h_price >= curr_sl:
                exit_slip_rate = sl_slippage
                if o_price > curr_sl:
                    if o_price >= liq_price:
                        exit_price = liq_price
                        exit_reason = 'Liquidation (Gap Up Above 10x Margin)'
                    else:
                        exit_price = o_price * (1.0 + sl_slippage)
                        exit_reason = 'Stop Loss (Gap Fill)'
                else:
                    exit_price = curr_sl * (1.0 + sl_slippage)
                    exit_reason = 'Stop Loss'
            elif l_price <= curr_tp:
                if o_price < curr_tp:
                    exit_price = o_price * (1.0 + normal_slippage)
                else:
                    exit_price = curr_tp * (1.0 + normal_slippage)
                exit_reason = f'Take Profit (1:{rr_ratio:.1f} RR)'

        if exit_price is not None:
            process_exit(active_position, row, ts, exit_price, exit_reason, exit_slip_rate)
            active_position = None

    for ts in sorted_timestamps:
        d_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
        active_symbol = calendar.get(d_str, first_sym)

        # Early termination: past backtest window AND no active trade
        if ts > end_ms and active_position is None:
            break

        # --------------------------------------------------------------------
        # 1. MANAGE ACTIVE POSITION & CHECK BRACKET EXITS
        # --------------------------------------------------------------------
        if active_position is not None:
            pos_sym = active_position['symbol']
            pos_df = row_maps.get(pos_sym)

            if pos_df is not None and ts in pos_df.index:
                row = pos_df.loc[ts]
                check_and_exit(row, ts)

                if current_balance < circuit_breaker:
                    circuit_breaker_tripped = True
                    break

        # --------------------------------------------------------------------
        # 2. OPEN NEW TRADE (ONLY WITHIN ACTIVE TEST WINDOW)
        # --------------------------------------------------------------------
        if active_position is None and (start_ms <= ts <= end_ms):
            min_margin = min_notional / leverage if leverage > 0 else min_notional
            effective_floor = max(circuit_breaker, min_margin)
            if current_balance < effective_floor:
                circuit_breaker_tripped = True
                break

            sym_df = row_maps.get(active_symbol)
            if sym_df is not None and ts in sym_df.index:
                row = sym_df.loc[ts]
                c_price = row['close']
                atr_val = row['atr'] if 'atr' in row and not np.isnan(row['atr']) else (c_price * 0.01)

                long_sig = row['long_signal']
                short_sig = row['short_signal']

                if long_sig or short_sig:
                    pos_dir = 'LONG' if long_sig else 'SHORT'
                    entry_price = c_price * (1.0 + normal_slippage) if pos_dir == 'LONG' else c_price * (1.0 - normal_slippage)

                    # Minimum & Maximum Order Limit Guardrails (Exchange Min $5.00, Max $500.00 Notional)
                    ideal_margin = current_balance * margin_pct
                    margin_locked = max(min_margin, ideal_margin)
                    if max_margin is not None:
                        margin_locked = min(margin_locked, max_margin)
                    margin_locked = min(margin_locked, current_balance * 0.90)  # Reserve 10% balance cushion
                    order_notional = margin_locked * leverage
                    if max_notional is not None:
                        order_notional = min(order_notional, max_notional)

                    if order_notional < min_notional:
                        continue

                    qty = order_notional / entry_price if entry_price > 0 else 0.0

                    risk_dist = max(atr_val * 1.5, entry_price * 0.01)
                    risk_dist = min(risk_dist, entry_price * safety_sl_pct)

                    if pos_dir == 'LONG':
                        sl_price = entry_price - risk_dist
                        tp_price = entry_price + (risk_dist * rr_ratio)
                    else:
                        sl_price = entry_price + risk_dist
                        tp_price = entry_price - (risk_dist * rr_ratio)

                    active_position = {
                        'symbol': active_symbol,
                        'direction': pos_dir,
                        'entry_price': entry_price,
                        'entry_time': ts,
                        'margin_locked': margin_locked,
                        'order_notional': order_notional,
                        'qty': qty,
                        'sl_price': sl_price,
                        'tp_price': tp_price,
                        'bars_held': 0
                    }

    # ------------------------------------------------------------------------
    # 3. DYNAMIC FORWARD DATA FETCHING: ENSURE ACTIVE TRADE IS CLOSED
    # ------------------------------------------------------------------------
    while active_position is not None:
        pos_sym = active_position['symbol']
        pos_df = dfs_by_symbol.get(pos_sym)
        last_ts = int(pos_df['timestamp'].max()) if (pos_df is not None and len(pos_df) > 0) else active_position['entry_time']
        next_start_ms = last_ts + (tf_mins * 60 * 1000)
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

        if next_start_ms >= now_ms:
            # Reached live exchange time, close at latest market price
            break

        print(f"[DataEngine] Trade #{len(executed_trades)+1} on {pos_sym} still open past loaded bars. Downloading forward candles from Bybit ({datetime.fromtimestamp(next_start_ms/1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')})...")
        fwd_df = fetch_forward_candles(pos_sym, next_start_ms, timeframe=timeframe, limit=1000, proxy_url=proxy_url)
        if fwd_df is None or len(fwd_df) == 0:
            break

        fwd_df = fwd_df[fwd_df['timestamp'] > last_ts].copy()
        if len(fwd_df) == 0:
            break

        full_df = pd.concat([pos_df, fwd_df], ignore_index=True)
        full_df.drop_duplicates(subset=['timestamp'], inplace=True)
        full_df.sort_values(by='timestamp', inplace=True)
        full_df.reset_index(drop=True, inplace=True)
        full_df = compute_indicators(full_df)
        dfs_by_symbol[pos_sym] = full_df
        pos_df = full_df

        for _, fwd_row in fwd_df.iterrows():
            fwd_ts = int(fwd_row['timestamp'])
            check_and_exit(fwd_row, fwd_ts)
            if active_position is None:
                # Save extended candles to cache so it's permanently preserved
                sym_slug = pos_sym.replace('/', '_').replace(':', '_')
                cache_files = [f for f in os.listdir(CACHE_DIR) if f.startswith(sym_slug) and f.endswith(f"_{timeframe}.csv")]
                if cache_files:
                    target_cf = os.path.join(CACHE_DIR, cache_files[0])
                    full_df.to_csv(target_cf, index=False)
                print(f"[DataEngine] Trade #{len(executed_trades)} closed using forward Bybit data! Preserved {len(full_df)} candles to cache.")
                break

    # If still active after all available exchange candles: market close at latest price
    if active_position is not None:
        pos_sym = active_position['symbol']
        pos_df = dfs_by_symbol.get(pos_sym)
        last_row = pos_df.iloc[-1]
        last_c = float(last_row['close'])
        last_ts = int(last_row['timestamp'])
        pos_dir = active_position['direction']
        active_position['bars_held'] += 1
        exit_price = last_c * (1.0 - normal_slippage) if pos_dir == 'LONG' else last_c * (1.0 + normal_slippage)
        process_exit(active_position, last_row, last_ts, exit_price, 'Market Close (End of Data)', normal_slippage)
        active_position = None

    return executed_trades, current_balance, circuit_breaker_tripped


def main():
    parser = argparse.ArgumentParser(description="Strategy 3: Fixed 1:5 Risk-to-Reward Ratio Runner")
    parser.add_argument('--start_date', '-d', type=str, default='2026-08-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end_date', '-e', type=str, default=None, help='End date (YYYY-MM-DD)')
    parser.add_argument('--duration', type=str, default='14d', help='Duration (e.g. 14d, 7d, 30d)')
    parser.add_argument('--timeframe', '-t', type=str, default='5m', choices=['1m', '5m', '15m'], help='Candle timeframe (Default: 5m)')
    parser.add_argument('--symbols', '-s', type=str, default=None, help='Target symbol(s), default: Top Gainers')
    parser.add_argument('--rr', type=float, default=5.0, help='Risk-to-Reward Ratio multiplier (Default: 5.0 = 1:5)')
    parser.add_argument('--initial_balance', type=float, default=10.0, help='Initial balance in USD (Default: $10.00)')
    parser.add_argument('--margin_pct', type=float, default=0.10, help='Margin fraction (Default: 0.10 = 10%)')
    parser.add_argument('--leverage', type=float, default=10.0, help='Leverage (Default: 10x)')
    parser.add_argument('--safety_sl', type=float, default=0.03, help='Safety Stop Loss percentage (Default: 0.03 = 3.0%)')
    parser.add_argument('--min_notional', type=float, default=5.0, help='Exchange minimum order notional in USD (Default: $5.00)')
    parser.add_argument('--max_notional', type=float, default=500.0, help='Maximum order notional cap in USD (Default: $500.00, gives $50.00 max margin @ 10x)')
    parser.add_argument('--direction', type=str, default='long_only', choices=['long_only', 'both', 'short_only'], help='Trade direction: long_only (recommended for top gainers), both, or short_only (Default: long_only)')
    parser.add_argument('--no_filter_weak', action='store_true', default=False, help='Disable weak entry filters (climax RSI > 75, falling EMA 50, rejection wicks)')
    parser.add_argument('--proxy', type=str, default=None, help='Proxy URL (e.g. http://127.0.0.1:7890)')
    parser.add_argument('--export_csv', action='store_true', default=True, help='Export trade log CSV')
    args = parser.parse_args()

    proxy_url = args.proxy or os.environ.get('HTTPS_PROXY') or os.environ.get('HTTP_PROXY')

    dt_start = datetime.strptime(args.start_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    start_date_str = dt_start.strftime('%Y-%m-%d')
    if args.end_date:
        dt_end = datetime.strptime(args.end_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
        duration_days = max(1, int(math.ceil((dt_end - dt_start).total_seconds() / 86400.0)))
        end_date_str = dt_end.strftime('%Y-%m-%d')
    else:
        duration_days = int(args.duration.rstrip('d')) if args.duration.endswith('d') else int(args.duration)
        dt_end = dt_start + timedelta(days=duration_days)
        end_date_str = dt_end.strftime('%Y-%m-%d')

    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)
    tf_mins = 1 if args.timeframe == '1m' else 5 if args.timeframe == '5m' else 15
    min_margin_req = args.min_notional / args.leverage if args.leverage > 0 else args.min_notional
    max_margin_req = args.max_notional / args.leverage if (args.max_notional and args.leverage > 0) else None
    max_guard_str = f" | Max: ${args.max_notional:.2f} (${max_margin_req:.2f} Margin)" if args.max_notional else ""
    filter_status = "Enabled (Smart Climax: RSI<=75 or Vol>2x SMA + Macro Slope + Candle Body Rule)" if not args.no_filter_weak else "Disabled (Raw Crossovers)"

    print("=" * 85)
    print("🥉 STRATEGY 3: FIXED 1:5 RISK-TO-REWARD RATIO (TOP FIXED TARGET STRATEGY)")
    print("=" * 85)
    print(f"🗓️  Period          : {start_date_str} to {end_date_str} ({duration_days} Days) | Timeframe: {args.timeframe}")
    print(f"💰  Capital         : ${args.initial_balance:.2f} USDT | Compounding {args.margin_pct * 100:.0f}% Margin @ {args.leverage:.0f}x Leverage")
    print(f"🛡️  Guardrails      : Order Limits: Min ${args.min_notional:.2f} (${min_margin_req:.2f} Margin){max_guard_str} | Floor: $2.00")
    print(f"🎯  Entry Filter    : {args.direction.upper()} | Weak Entry Filter: {filter_status}")
    print(f"🎯  Exit Trigger    : Fixed 1:{args.rr:.1f} Bracket (SL at 1.5 ATR, TP at 5x Risk distance)")
    print(f"📉  Friction Model  : Taker Fee (0.11% RT) + Slippage (0.02% Entry/Exit, 0.05% SL) + Funding Drag")
    print("=" * 85)

    calendar = {}
    if args.symbols:
        syms = [s.strip().upper() for s in args.symbols.split(',') if s.strip()]
        for d in range(duration_days):
            d_str = (dt_start + timedelta(days=d)).strftime('%Y-%m-%d')
            calendar[d_str] = syms[d % len(syms)]
    else:
        calendar = scan_daily_top_gainers_calendar(start_date_str, days=duration_days, proxy_url=proxy_url)

    unique_symbols = list(dict.fromkeys(calendar.values()))
    dfs_by_symbol = {}
    for sym in unique_symbols:
        raw_df = fetch_ohlcv(sym, start_date_str, days=duration_days, timeframe=args.timeframe, proxy_url=proxy_url)
        if len(raw_df) > 0:
            dfs_by_symbol[sym] = compute_indicators(raw_df, direction=args.direction, filter_weak=(not args.no_filter_weak))

    t0 = time.time()
    trades, ending_balance, cb_tripped = run_strategy(
        dfs_by_symbol=dfs_by_symbol,
        calendar=calendar,
        start_ms=start_ms,
        end_ms=end_ms,
        tf_mins=tf_mins,
        initial_equity=args.initial_balance,
        margin_pct=args.margin_pct,
        leverage=args.leverage,
        rr_ratio=args.rr,
        safety_sl_pct=args.safety_sl,
        min_notional=args.min_notional,
        max_notional=args.max_notional,
        timeframe=args.timeframe,
        proxy_url=proxy_url
    )
    elapsed = time.time() - t0

    total_trades = len(trades)
    wins = [t for t in trades if t['net_pnl'] > 0]
    losses = [t for t in trades if t['net_pnl'] <= 0]
    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gross_profit = sum(t['net_pnl'] for t in wins)
    gross_loss = abs(sum(t['net_pnl'] for t in losses))
    net_profit = ending_balance - args.initial_balance
    roi_pct = (net_profit / args.initial_balance) * 100.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    total_fees = sum(t['exchange_fees'] for t in trades)
    total_slip = sum(t['slippage_cost'] for t in trades)
    total_funding = sum(t['funding_drag'] for t in trades)
    total_fric = sum(t['total_friction'] for t in trades)

    equity_curve = [args.initial_balance] + [t['ending_balance'] for t in trades]
    peak = equity_curve[0]
    max_dd_pct = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0 if peak > 0 else 0
        if dd > max_dd_pct:
            max_dd_pct = dd

    print(f"\n📊 PERFORMANCE SUMMARY ({elapsed:.2f}s execution):")
    print(f"   • Starting Balance : ${args.initial_balance:.2f}")
    print(f"   • Ending Balance   : ${ending_balance:.2f}")
    print(f"   • Net Profit       : ${net_profit:+.2f} ({roi_pct:+.2f}%)")
    print(f"   • Win Rate         : {win_rate:.1f}% ({len(wins)} wins / {len(losses)} losses)")
    print(f"   • Profit Factor    : {profit_factor:.2f}")
    print(f"   • Max Drawdown     : {max_dd_pct:.1f}%")
    print(f"   • Total Trades     : {total_trades}")
    print(f"\n💸 FRICTION & DRAG BREAKDOWN (Total Deductions: ${total_fric:.2f}):")
    print(f"   • Exchange Fees    : ${total_fees:.2f} (0.11% Taker round-trip on all orders)")
    print(f"   • Slippage Cost    : ${total_slip:.2f} (0.02% market / 0.05% stop slippage)")
    print(f"   • 8-Hour Funding   : ${total_funding:.2f} (Overnight/8h perpetual holding cost)")
    print("=" * 85)

    if trades:
        tdf = pd.DataFrame(trades)
        print("\n🔍 RECENT TRADES SAMPLE:")
        cols = ['id', 'symbol', 'direction', 'entry_time', 'exit_time', 'net_pnl', 'total_friction', 'ending_balance', 'exit_reason']
        print(tdf[cols].tail(6).to_string(index=False))

        print("\n📊 EXIT REASONS SUMMARY:")
        print(tdf['exit_reason'].value_counts().to_string())

        if args.export_csv:
            os.makedirs('backtest_results', exist_ok=True)
            csv_path = f"backtest_results/strategy3_rr_1_to_5_{args.timeframe}_{start_date_str}.csv"
            tdf.to_csv(csv_path, index=False)
            print(f"\n💾 Detailed trade logs (with fee/slippage/drag breakdown) exported to: {csv_path}")


if __name__ == '__main__':
    main()
