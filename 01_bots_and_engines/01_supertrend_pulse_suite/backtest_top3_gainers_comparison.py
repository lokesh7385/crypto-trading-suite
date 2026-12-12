#!/usr/bin/env python3
"""
backtest_top3_gainers_comparison.py
====================================
Comprehensive Backtest & Comparison Suite for Top-3 Gainers Strategy Logic.

Tests & Compares:
1. Baseline: Top 1 Gainer Only (Single Trade at a time).
2. Mode 1: Top 3 Gainers - Equal Priority Single Trade / High Priority Preemption.
3. Mode 2: Top 3 Gainers - Equal Priority Multi-Trade (Max 3) / High Priority Preemption.
4. Mode 3: Top 3 Gainers - Equal Priority Multi-Trade (Max 3) / High Priority Let Both Run.
5. Mode 4: Top 3 Gainers - Equal Priority Single Trade / High Priority Let Both Run.

Priority Logic:
- Gainer #2 or #3 within `priority_diff_pct` (default 5.0%) of Gainer #1 = Equal Priority.
- Gainer #1 gain > 5.0% higher than Gainer #2/#3 = Gainer #1 has Higher Priority.
- Preemption mode immediately closes lower-priority active positions when a higher-priority signal fires.
- Full account equity position sizing for Top Gainer trades.
"""

import argparse
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from market_data_engine import (
    CACHE_DIR,
    build_daily_calendar,
    build_daily_top3_calendar,
    fetch_forward_candles,
    fetch_ohlcv_real,
    get_daily_top_n_gainers,
)
from strategy_1_ema50_trend_invalidation import compute_indicators, fetch_ohlcv


def run_strategy_top3(
    dfs_by_symbol,
    calendar_top3,
    start_ms,
    end_ms,
    tf_mins=5,
    initial_equity=10.0,
    margin_pct=0.10,
    leverage=10.0,
    taker_fee_rate=0.00055,
    normal_slippage=0.0002,
    sl_slippage=0.0005,
    funding_rate_8h=0.0001,
    safety_sl_pct=0.05,
    circuit_breaker=2.0,
    min_notional=5.0,
    max_notional=500.0,
    priority_diff_pct=5.0,
    equal_priority_mode='multi_trade',  # 'multi_trade' or 'single_trade'
    high_priority_mode='preempt',       # 'preempt' or 'let_both_run'
    max_concurrent_trades=3,
    timeframe='5m',
    proxy_url=None
):
    all_timestamps = set()
    for df in dfs_by_symbol.values():
        all_timestamps.update(df['timestamp'].tolist())
    sorted_timestamps = sorted(all_timestamps)

    row_maps = {sym: df.set_index('timestamp') for sym, df in dfs_by_symbol.items()}
    
    current_balance = initial_equity
    active_positions = {}  # symbol -> position dict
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
            'gainer_rank': pos.get('gainer_rank', 1),
            'priority_tier': pos.get('priority_tier', 'HIGH'),
            'entry_time': datetime.fromtimestamp(pos['entry_time'] / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M'),
            'exit_time': datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M'),
            'entry_price': entry_price,
            'exit_price': exit_price,
            'sl_price': pos['sl_price'],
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

    def check_and_exit_symbol(sym, row, ts):
        pos = active_positions[sym]
        o_price = float(row['open'])
        c_price = float(row['close'])
        h_price = float(row['high'])
        l_price = float(row['low'])
        ema_50 = float(row['ema_slow'])

        pos['bars_held'] += 1
        pos_dir = pos['direction']
        entry_price = pos['entry_price']
        curr_sl = pos['sl_price']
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
                        exit_reason = 'Safety Stop Loss (Gap Fill)'
                else:
                    exit_price = curr_sl * (1.0 - sl_slippage)
                    exit_reason = 'Safety Stop Loss'
            elif c_price < ema_50:
                exit_price = c_price * (1.0 - normal_slippage)
                exit_reason = 'EMA 50 Trend Invalidation'
        else:  # SHORT
            if h_price >= curr_sl:
                exit_slip_rate = sl_slippage
                if o_price > curr_sl:
                    if o_price >= liq_price:
                        exit_price = liq_price
                        exit_reason = 'Liquidation (Gap Up Above 10x Margin)'
                    else:
                        exit_price = o_price * (1.0 + sl_slippage)
                        exit_reason = 'Safety Stop Loss (Gap Fill)'
                else:
                    exit_price = curr_sl * (1.0 + sl_slippage)
                    exit_reason = 'Safety Stop Loss'
            elif c_price > ema_50:
                exit_price = c_price * (1.0 + normal_slippage)
                exit_reason = 'EMA 50 Trend Invalidation'

        if exit_price is not None:
            process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate)
            del active_positions[sym]

    for ts in sorted_timestamps:
        d_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
        daily_gainers = calendar_top3.get(d_str, [])

        if not daily_gainers:
            continue

        rank1_gain = daily_gainers[0]['gain_pct'] if isinstance(daily_gainers[0], dict) else 0.0

        gainers_info = []
        for item in daily_gainers:
            if isinstance(item, dict):
                sym = item['symbol']
                gain = item['gain_pct']
                rank = item['rank']
            else:
                sym = item
                gain = rank1_gain
                rank = 1
            gap = rank1_gain - gain
            tier = 'EQUAL' if gap <= priority_diff_pct else 'LOW'
            if rank == 1 and gap > priority_diff_pct:
                tier = 'HIGH'
            gainers_info.append({
                'symbol': sym,
                'gain_pct': gain,
                'rank': rank,
                'gap_pct': gap,
                'priority_tier': tier
            })

        if ts > end_ms and len(active_positions) == 0:
            break

        # --------------------------------------------------------------------
        # 1. MANAGE ACTIVE POSITIONS & CHECK EXITS
        # --------------------------------------------------------------------
        for active_sym in list(active_positions.keys()):
            pos_df = row_maps.get(active_sym)
            if pos_df is not None and ts in pos_df.index:
                row = pos_df.loc[ts]
                check_and_exit_symbol(active_sym, row, ts)

                if current_balance < circuit_breaker:
                    circuit_breaker_tripped = True
                    break

        if circuit_breaker_tripped:
            break

        # --------------------------------------------------------------------
        # 2. SCAN FOR NEW TRADE SIGNALS
        # --------------------------------------------------------------------
        if start_ms <= ts <= end_ms:
            effective_floor = max(circuit_breaker, min_margin)
            if current_balance < effective_floor:
                circuit_breaker_tripped = True
                break

            for g_info in gainers_info:
                sym = g_info['symbol']
                rank = g_info['rank']
                tier = g_info['priority_tier']

                if sym in active_positions:
                    continue

                sym_df = row_maps.get(sym)
                if sym_df is None or ts not in sym_df.index:
                    continue

                row = sym_df.loc[ts]
                long_sig = row['long_signal']
                short_sig = row['short_signal']

                if not (long_sig or short_sig):
                    continue

                pos_dir = 'LONG' if long_sig else 'SHORT'

                # Preemption check: if #1 High Priority signal arrives while holding low priority trade
                if rank == 1 and tier == 'HIGH':
                    lower_priority_syms = [
                        s for s, p in active_positions.items() 
                        if p.get('priority_tier') in ('LOW', 'EQUAL') and p.get('gainer_rank', 1) > 1
                    ]
                    if lower_priority_syms and high_priority_mode == 'preempt':
                        for l_sym in lower_priority_syms:
                            l_df = row_maps.get(l_sym)
                            if l_df is not None and ts in l_df.index:
                                l_row = l_df.loc[ts]
                                c_p = float(l_row['close'])
                                exit_p = c_p * (1.0 - normal_slippage) if active_positions[l_sym]['direction'] == 'LONG' else c_p * (1.0 + normal_slippage)
                                process_exit(
                                    active_positions[l_sym], 
                                    l_row, 
                                    ts, 
                                    exit_p, 
                                    'Preempted by #1 High Priority Signal', 
                                    normal_slippage
                                )
                                del active_positions[l_sym]
                                print(f"[Preempt Engine] Closed low-priority trade on {l_sym} at {c_p} to take #1 Top Gainer {sym}!")

                if len(active_positions) >= max_concurrent_trades:
                    continue

                if equal_priority_mode == 'single_trade' and len(active_positions) >= 1 and tier != 'HIGH':
                    continue

                c_price = float(row['close'])
                entry_price = c_price * (1.0 + normal_slippage) if pos_dir == 'LONG' else c_price * (1.0 - normal_slippage)

                ideal_margin = current_balance * margin_pct
                margin_locked = max(min_margin, ideal_margin)
                if max_margin is not None:
                    margin_locked = min(margin_locked, max_margin)
                margin_locked = min(margin_locked, current_balance * 0.90)

                order_notional = margin_locked * leverage
                if max_notional is not None:
                    order_notional = min(order_notional, max_notional)

                if order_notional < min_notional:
                    continue

                qty = order_notional / entry_price if entry_price > 0 else 0.0

                sl_dist = entry_price * safety_sl_pct
                sl_price = entry_price - sl_dist if pos_dir == 'LONG' else entry_price + sl_dist

                active_positions[sym] = {
                    'symbol': sym,
                    'direction': pos_dir,
                    'entry_price': entry_price,
                    'entry_time': ts,
                    'margin_locked': margin_locked,
                    'order_notional': order_notional,
                    'qty': qty,
                    'sl_price': sl_price,
                    'bars_held': 0,
                    'gainer_rank': rank,
                    'priority_tier': tier
                }

    # ------------------------------------------------------------------------
    # 3. DYNAMIC FORWARD DATA FETCHING FOR REMAINING OPEN POSITIONS
    # ------------------------------------------------------------------------
    for sym in list(active_positions.keys()):
        active_position = active_positions[sym]
        while active_position is not None:
            pos_sym = active_position['symbol']
            pos_df = dfs_by_symbol.get(pos_sym)
            last_ts = int(pos_df['timestamp'].max()) if (pos_df is not None and len(pos_df) > 0) else active_position['entry_time']
            next_start_ms = last_ts + (tf_mins * 60 * 1000)
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

            if next_start_ms >= now_ms:
                break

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
            row_maps[pos_sym] = full_df.set_index('timestamp')
            pos_df = full_df

            for _, fwd_raw in fwd_df.iterrows():
                fwd_ts = int(fwd_raw['timestamp'])
                if sym in active_positions:
                    fwd_row = row_maps[pos_sym].loc[fwd_ts]
                    check_and_exit_symbol(sym, fwd_row, fwd_ts)
                else:
                    active_position = None
                    break

        if sym in active_positions:
            pos_df = dfs_by_symbol.get(sym)
            last_row = pos_df.iloc[-1]
            last_c = float(last_row['close'])
            last_ts = int(last_row['timestamp'])
            pos_dir = active_positions[sym]['direction']
            active_positions[sym]['bars_held'] += 1
            exit_price = last_c * (1.0 - normal_slippage) if pos_dir == 'LONG' else last_c * (1.0 + normal_slippage)
            process_exit(active_positions[sym], last_row, last_ts, exit_price, 'Market Close (End of Data)', normal_slippage)
            del active_positions[sym]

    return executed_trades, current_balance, circuit_breaker_tripped


def evaluate_mode(mode_name, dfs_by_symbol, calendar_top3, start_ms, end_ms, args):
    if mode_name == "Baseline (Top 1 Only)":
        cal_top1 = {d: [gainers[0]] if gainers else [] for d, gainers in calendar_top3.items()}
        trades, ending_balance, _ = run_strategy_top3(
            dfs_by_symbol, cal_top1, start_ms, end_ms, tf_mins=5,
            initial_equity=args.initial_balance, margin_pct=args.margin_pct, leverage=args.leverage,
            safety_sl_pct=args.safety_sl, priority_diff_pct=args.priority_diff_pct,
            equal_priority_mode='single_trade', high_priority_mode='preempt', max_concurrent_trades=1,
            timeframe=args.timeframe, proxy_url=args.proxy
        )
    elif mode_name == "Mode 1 (Single Trade / Preempt)":
        trades, ending_balance, _ = run_strategy_top3(
            dfs_by_symbol, calendar_top3, start_ms, end_ms, tf_mins=5,
            initial_equity=args.initial_balance, margin_pct=args.margin_pct, leverage=args.leverage,
            safety_sl_pct=args.safety_sl, priority_diff_pct=args.priority_diff_pct,
            equal_priority_mode='single_trade', high_priority_mode='preempt', max_concurrent_trades=1,
            timeframe=args.timeframe, proxy_url=args.proxy
        )
    elif mode_name == "Mode 2 (Multi Trade / Preempt)":
        trades, ending_balance, _ = run_strategy_top3(
            dfs_by_symbol, calendar_top3, start_ms, end_ms, tf_mins=5,
            initial_equity=args.initial_balance, margin_pct=args.margin_pct, leverage=args.leverage,
            safety_sl_pct=args.safety_sl, priority_diff_pct=args.priority_diff_pct,
            equal_priority_mode='multi_trade', high_priority_mode='preempt', max_concurrent_trades=3,
            timeframe=args.timeframe, proxy_url=args.proxy
        )
    elif mode_name == "Mode 3 (Multi Trade / Let Both Run)":
        trades, ending_balance, _ = run_strategy_top3(
            dfs_by_symbol, calendar_top3, start_ms, end_ms, tf_mins=5,
            initial_equity=args.initial_balance, margin_pct=args.margin_pct, leverage=args.leverage,
            safety_sl_pct=args.safety_sl, priority_diff_pct=args.priority_diff_pct,
            equal_priority_mode='multi_trade', high_priority_mode='let_both_run', max_concurrent_trades=3,
            timeframe=args.timeframe, proxy_url=args.proxy
        )
    elif mode_name == "Mode 4 (Single Trade / Let Both Run)":
        trades, ending_balance, _ = run_strategy_top3(
            dfs_by_symbol, calendar_top3, start_ms, end_ms, tf_mins=5,
            initial_equity=args.initial_balance, margin_pct=args.margin_pct, leverage=args.leverage,
            safety_sl_pct=args.safety_sl, priority_diff_pct=args.priority_diff_pct,
            equal_priority_mode='single_trade', high_priority_mode='let_both_run', max_concurrent_trades=2,
            timeframe=args.timeframe, proxy_url=args.proxy
        )

    total_trades = len(trades)
    wins = [t for t in trades if t['net_pnl'] > 0]
    losses = [t for t in trades if t['net_pnl'] <= 0]
    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gross_profit = sum(t['net_pnl'] for t in wins)
    gross_loss = abs(sum(t['net_pnl'] for t in losses))
    net_profit = ending_balance - args.initial_balance
    roi_pct = (net_profit / args.initial_balance) * 100.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    equity_curve = [args.initial_balance] + [t['ending_balance'] for t in trades]
    peak = equity_curve[0]
    max_dd_pct = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0 if peak > 0 else 0
        if dd > max_dd_pct:
            max_dd_pct = dd

    preempted_count = sum(1 for t in trades if 'Preempted' in t['exit_reason'])

    return {
        'mode': mode_name,
        'ending_balance': ending_balance,
        'net_profit': net_profit,
        'roi_pct': roi_pct,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'max_dd_pct': max_dd_pct,
        'total_trades': total_trades,
        'preempted_trades': preempted_count,
        'trades_list': trades
    }


def main():
    parser = argparse.ArgumentParser(description="Top-3 Gainers Strategy Comparison Suite")
    parser.add_argument('--start_date', '-d', type=str, default='2026-08-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--duration', type=str, default='14d', help='Duration (e.g. 14d, 7d, 30d)')
    parser.add_argument('--timeframe', '-t', type=str, default='5m', help='Candle timeframe (Default: 5m)')
    parser.add_argument('--initial_balance', type=float, default=10.0, help='Initial balance in USD')
    parser.add_argument('--margin_pct', type=float, default=0.10, help='Margin fraction (Default: 0.10)')
    parser.add_argument('--leverage', type=float, default=10.0, help='Leverage (Default: 10x)')
    parser.add_argument('--safety_sl', type=float, default=0.05, help='Safety SL percentage (Default: 0.05 = 5.0%)')
    parser.add_argument('--priority_diff_pct', type=float, default=5.0, help='Priority gap percentage (Default: 5.0%)')
    parser.add_argument('--proxy', type=str, default=None, help='Proxy URL')
    args = parser.parse_args()

    proxy_url = args.proxy or os.environ.get('HTTPS_PROXY') or os.environ.get('HTTP_PROXY')

    dt_start = datetime.strptime(args.start_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    duration_days = int(args.duration.rstrip('d')) if args.duration.endswith('d') else int(args.duration)
    dt_end = dt_start + timedelta(days=duration_days)

    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)

    print("=" * 95)
    print("🚀 TOP-3 GAINERS STRATEGY COMPARISON & PRIORITY BENCHMARK RUNNER")
    print("=" * 95)
    print(f"🗓️  Period          : {args.start_date} to {dt_end.strftime('%Y-%m-%d')} ({duration_days} Days) | Timeframe: {args.timeframe}")
    print(f"💰  Capital         : ${args.initial_balance:.2f} USDT | Compounding {args.margin_pct * 100:.0f}% Margin @ {args.leverage:.0f}x Leverage")
    print(f"⚖️  Priority Gap    : Gainer Gain Difference <= {args.priority_diff_pct:.1f}% = Equal Priority, > {args.priority_diff_pct:.1f}% = #1 High Priority")
    print("=" * 95)

    calendar_top3 = build_daily_top3_calendar(args.start_date, days=duration_days, n=3, proxy_url=proxy_url)

    all_symbols = set()
    for d_str, g_list in calendar_top3.items():
        for item in g_list:
            sym = item['symbol'] if isinstance(item, dict) else item
            all_symbols.add(sym)

    dfs_by_symbol = {}
    print(f"\n[DataEngine] Loading OHLCV candles for {len(all_symbols)} Top-3 Gainers across window...")
    for sym in sorted(all_symbols):
        raw_df = fetch_ohlcv(sym, args.start_date, days=duration_days, timeframe=args.timeframe, proxy_url=proxy_url)
        if len(raw_df) > 0:
            dfs_by_symbol[sym] = compute_indicators(raw_df, direction='long_only', filter_weak=True)

    modes = [
        "Baseline (Top 1 Only)",
        "Mode 1 (Single Trade / Preempt)",
        "Mode 2 (Multi Trade / Preempt)",
        "Mode 3 (Multi Trade / Let Both Run)",
        "Mode 4 (Single Trade / Let Both Run)"
    ]

    results = []
    for mode_name in modes:
        res = evaluate_mode(mode_name, dfs_by_symbol, calendar_top3, start_ms, end_ms, args)
        results.append(res)

    print("\n" + "=" * 95)
    print("🏆 FINAL COMPARATIVE BENCHMARK RESULTS")
    print("=" * 95)

    res_df = pd.DataFrame(results)[['mode', 'ending_balance', 'net_profit', 'roi_pct', 'win_rate', 'profit_factor', 'max_dd_pct', 'total_trades', 'preempted_trades']]
    res_df.columns = ['Strategy Mode', 'End Balance', 'Net Profit ($)', 'ROI (%)', 'Win Rate (%)', 'PF', 'Max DD (%)', 'Trades', 'Preempted']
    
    print(res_df.to_string(index=False))
    print("=" * 95)

    os.makedirs('backtest_results', exist_ok=True)
    res_csv = f"backtest_results/top3_comparison_{args.timeframe}_{args.start_date}.csv"
    res_df.to_csv(res_csv, index=False)
    print(f"\n💾 Full comparative report exported to: {res_csv}")


if __name__ == '__main__':
    main()
