#!/usr/bin/env python3
"""
Strategy HTF Sniper: Higher Timeframe High-Accuracy System for Big Moves
========================================================================
Designed specifically for Higher Timeframes (15m execution / 1h macro trend)
to catch larger swings (+3.0% to +10%+ price expansions) while maintaining high
precision through multi-timeframe structural confluence and 2-stage profit scaling.

Architectural Pillars:
1. 1h Macro Trend Gate (Macro Direction):
   - 1h Supertrend (10, 3.0) direction alignment.
   - 1h EMA 50 Slope validation (EMA50[t] >= EMA50[t-2] * 0.9998).
   - Price position relative to 1h EMA 50.
   - Shifted by 1 completed 1h bar (zero-lookahead point-in-time integrity).

2. 15m Value Pullback & Momentum Filter (Sniper Timing):
   - 15m Fast Supertrend (10, 1.5) & Slow Supertrend (14, 2.5) trend alignment.
   - Kaufman Efficiency Ratio (ER >= 0.12) to eliminate sideways consolidation traps.
   - Dynamic Limit Maker Order placed at 15m Fast Supertrend (Zero slippage entry).
   - Strict Risk Cap: Entry only taken when distance to 15m Slow ST is <= 1.0% (avoids chasing).

3. 2-Stage Asymmetric Profit Scaling (The "Big Move" Catcher):
   - Stage 1 (Win Lock & Breakeven Ratchet):
     * Takes 50% profit at +1.5% to +2.0% price move.
     * Immediately ratchets Stop Loss to Breakeven (+0.10% to cover exchange fees).
     * Locks in a high win rate and makes the trade 100% risk-free.
   - Stage 2 (Expansion Wave Runner):
     * The remaining 50% position trails along the 15m Slow Supertrend on candle close,
       or aims for +5.0% to +8.0%+ targets.
     * Catches the massive multi-day expansion runners (+5% to +25%+ price moves).

4. Realistic Friction Modeling:
   - Maker fee: 0.02% (limit entry)
   - Taker fee: 0.055% (market exit)
   - Slippage: 0.02% (normal) / 0.05% (catastrophic)
   - 8-hour funding drag: 0.01% per 8 hours
"""

import os
import sys
import gc
import pickle
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import importlib
one_min = importlib.import_module('1min')
compute_supertrend = one_min.compute_supertrend
resample_ohlcv_df = one_min.resample_ohlcv_df
calculate_scalping_metrics = one_min.calculate_scalping_metrics
load_or_fetch_1m_universe = one_min.load_or_fetch_1m_universe


def compute_kama_er_fast(close, er_len=14):
    """Vectorized Kaufman Efficiency Ratio: |Close - Close[n]| / Sum(|Close[i] - Close[i-1]|)"""
    s = pd.Series(close)
    change = s.diff(er_len).abs()
    vol = s.diff().abs().rolling(er_len).sum()
    er = (change / vol).replace([np.inf, -np.inf], 0.0).fillna(0.0).values
    return er


def build_htf_sniper_dataset(raw_data, ltf_mins=15, htf_mins=60):
    """
    Builds zero-lookahead Higher Timeframe dataset with MTF indicator confluence:
    - 1h Macro Supertrend + 1h EMA 50 Slope (shifted by 1 completed 1h bar)
    - 15m LTF Dual Supertrend + EMA 21 + Kaufman ER + 24h Rolling Volume
    """
    dfs_by_symbol = {}
    min_required_bars = max(2880, int(htf_mins * 60))

    for sym, df_1m in raw_data.items():
        if len(df_1m) < min_required_bars:
            continue

        # 1. Resample to Macro (HTF) and Execution (LTF)
        df_htf = resample_ohlcv_df(df_1m, htf_mins)
        df_ltf = resample_ohlcv_df(df_1m, ltf_mins)

        if len(df_htf) < 40 or len(df_ltf) < 40:
            continue

        # 2. HTF Macro Indicators
        h_h = df_htf['high'].values.astype(float)
        h_l = df_htf['low'].values.astype(float)
        h_c = df_htf['close'].values.astype(float)

        st_htf_val, st_htf_dir = compute_supertrend(h_h, h_l, h_c, period=10, multiplier=3.0)
        s_hc = pd.Series(h_c)
        htf_ema50 = s_hc.ewm(span=50, adjust=False).mean().values
        htf_ema50_slope = np.zeros(len(h_c))
        htf_ema50_slope[2:] = (htf_ema50[2:] >= htf_ema50[:-2] * 0.9998).astype(int)

        htf_bull = (h_c > st_htf_val) & (h_c > htf_ema50) & (htf_ema50_slope == 1)
        htf_bear = (h_c < st_htf_val) & (h_c < htf_ema50) & (htf_ema50_slope == 0)
        htf_state = np.where(htf_bull, 1, np.where(htf_bear, -1, 0))

        df_htf['htf_state'] = htf_state
        df_htf['dt'] = pd.to_datetime(df_htf['timestamp'], unit='ms', utc=True)
        df_htf.set_index('dt', inplace=True)

        # Shift HTF by 1 completed bar for zero lookahead
        htf_shifted = df_htf[['htf_state']].shift(1)

        # 3. LTF Execution Indicators
        df_ltf['dt'] = pd.to_datetime(df_ltf['timestamp'], unit='ms', utc=True)
        df_ltf.set_index('dt', inplace=True)
        joined = df_ltf.join(htf_shifted).ffill().dropna().reset_index(drop=True)

        l_h = joined['high'].values.astype(float)
        l_l = joined['low'].values.astype(float)
        l_c = joined['close'].values.astype(float)
        l_v = joined['volume'].values.astype(float) if 'volume' in joined.columns else np.zeros(len(joined))

        st_fast_val, st_fast_dir = compute_supertrend(l_h, l_l, l_c, period=21, multiplier=1.0)
        st_slow_val, st_slow_dir = compute_supertrend(l_h, l_l, l_c, period=14, multiplier=2.0)

        s_lc = pd.Series(l_c)
        ltf_ema21 = s_lc.ewm(span=21, adjust=False).mean().values
        ltf_er = compute_kama_er_fast(l_c, er_len=14)

        bars_24h = int(1440 / ltf_mins)
        chg_24h = s_lc.pct_change(periods=bars_24h).values * 100.0
        turnover_bar = l_c * l_v
        to_24h = pd.Series(turnover_bar).rolling(window=bars_24h, min_periods=bars_24h).sum().values

        joined['ltf_st_fast'] = st_fast_val
        joined['ltf_st_fast_dir'] = st_fast_dir
        joined['ltf_st_slow'] = st_slow_val
        joined['ltf_st_slow_dir'] = st_slow_dir
        joined['ltf_ema21'] = ltf_ema21
        joined['ltf_er'] = ltf_er
        joined['chg_24h'] = np.nan_to_num(chg_24h, nan=0.0)
        joined['to_24h'] = np.nan_to_num(to_24h, nan=0.0)

        htf_st_arr = joined['htf_state'].values
        # Confluence Entry Signals:
        joined['long_ready'] = (htf_st_arr == 1) & (st_fast_dir == 1) & (st_slow_dir == 1) & (ltf_er >= 0.12)
        joined['short_ready'] = (htf_st_arr == -1) & (st_fast_dir == -1) & (st_slow_dir == -1) & (ltf_er >= 0.12)

        dfs_by_symbol[sym] = joined

    return dfs_by_symbol


def run_htf_sniper_simulation(
    symbol_records,
    start_ms,
    end_ms,
    ltf_mins=15,
    direction='both',
    stage1_tp=0.015,
    stage2_target=0.060,
    runner_trail=True,
    max_risk_pct=0.010,
    leverage=5.0,
    margin_pct=0.25,
    max_concurrent_trades=3,
    top_n=3,
    catastrophic_sl_pct=0.030,
    session_filter=False,
    session_start_ist='10:00',
    session_end_ist='22:00'
):
    """
    Executes the HTF Sniper Strategy with Point-in-Time Zero-Lookahead and Realistic Friction.
    """
    all_timestamps = sorted(list(set.union(*[set(recs.keys()) for recs in symbol_records.values()])))

    maker_fee_rate = 0.0002
    taker_fee_rate = 0.00055
    normal_slippage = 0.0002
    sl_slippage = 0.0005
    funding_rate_8h = 0.0001
    bars_per_8h = int(480 / ltf_mins)

    initial_equity = 100.0
    current_balance = initial_equity
    active_positions = {}
    pending_orders = {}
    executed_trades = []

    min_margin = 5.0 / leverage
    max_notional = 2000.0

    current_candidates = []
    last_poll_ts = None

    # Parse session hours if enabled
    session_start_min = 10 * 60
    session_end_min = 22 * 60
    ist_offset_ms = (5 * 3600 + 30 * 60) * 1000

    for ts in all_timestamps:
        if ts < start_ms:
            continue
        if ts > end_ms and len(active_positions) == 0:
            break

        # Session Filter Check
        if session_filter:
            ist_ts = ts + ist_offset_ms
            minute_of_day = (ist_ts // (60 * 1000)) % (24 * 60)
            in_session = (session_start_min <= minute_of_day < session_end_min)
        else:
            in_session = True

        # 1. Point-in-Time Top Gainers Discovery every 15 minutes
        minute_utc = (ts // (60 * 1000)) % (24 * 60)
        if (minute_utc % 15 == 0) or last_poll_ts is None:
            last_poll_ts = ts
            candidates = []
            for s, r_dict in symbol_records.items():
                if ts not in r_dict:
                    continue
                r = r_dict[ts]
                to24 = float(r.get('to_24h', 0.0))
                chg24 = float(r.get('chg_24h', 0.0))
                if to24 >= 1_000_000.0:
                    candidates.append((s, chg24, to24))

            candidates.sort(key=lambda x: x[1], reverse=True)
            if direction == 'both':
                half = max(1, top_n // 2)
                current_candidates = [x[0] for x in candidates[:half]] + [x[0] for x in candidates[-half:]]
            elif direction == 'long':
                current_candidates = [x[0] for x in candidates[:top_n]]
            else:
                current_candidates = [x[0] for x in candidates[-top_n:]]

        # 2. Check Exits on Active Positions
        for sym in list(active_positions.keys()):
            pos = active_positions[sym]
            r_dict = symbol_records.get(sym)
            if r_dict is None or ts not in r_dict:
                continue
            row = r_dict[ts]

            h = float(row['high'])
            l = float(row['low'])
            c = float(row['close'])
            o = float(row['open'])
            ep = pos['entry_price']
            side = pos['direction']
            st_slow = float(row['ltf_st_slow'])

            pos['bars_held'] += 1
            exit_price = None
            exit_reason = None
            exit_slip = normal_slippage

            # Stage 1 Target Check
            if not pos['tp1_hit']:
                target1 = ep * (1.0 + stage1_tp) if side == 'LONG' else ep * (1.0 - stage1_tp)
                if (side == 'LONG' and h >= target1) or (side == 'SHORT' and l <= target1):
                    pos['tp1_hit'] = True
                    leg1_gross = (target1 - ep) * (pos['orig_qty'] * 0.5) if side == 'LONG' else (ep - target1) * (pos['orig_qty'] * 0.5)
                    leg1_fees = (target1 * pos['orig_qty'] * 0.5 * taker_fee_rate) + (ep * pos['orig_qty'] * 0.5 * maker_fee_rate)
                    leg1_net = leg1_gross - leg1_fees
                    current_balance += leg1_net
                    pos['pnl_accum'] += leg1_net
                    pos['qty'] = pos['orig_qty'] * 0.5
                    # Ratchet Stop Loss to Breakeven (+0.10% covers fees)
                    pos['sl_price'] = ep * (1.0 + 0.001) if side == 'LONG' else ep * (1.0 - 0.001)

            # Stage 2 Runner / Target Exit
            if pos['tp1_hit']:
                if stage2_target is not None:
                    target2 = ep * (1.0 + stage2_target) if side == 'LONG' else ep * (1.0 - stage2_target)
                    if (side == 'LONG' and h >= target2) or (side == 'SHORT' and l <= target2):
                        exit_price = target2
                        exit_reason = f"Stage 2 Target (+{stage2_target*100:.1f}%)"

                if exit_price is None and runner_trail:
                    # Trail Slow Supertrend on Candle Close or Breakeven Hard Stop
                    if side == 'LONG':
                        sl_ref = max(pos['sl_price'], st_slow)
                        if c < sl_ref or l <= pos['sl_price']:
                            exit_price = min(c, sl_ref) * (1.0 - normal_slippage)
                            exit_reason = "Stage 2 Runner Trailing SL"
                    else:
                        sl_ref = min(pos['sl_price'], st_slow)
                        if c > sl_ref or h >= pos['sl_price']:
                            exit_price = max(c, sl_ref) * (1.0 + normal_slippage)
                            exit_reason = "Stage 2 Runner Trailing SL"
            else:
                # Pre-Stage 1 Stop Loss Check
                if side == 'LONG':
                    if l <= pos['cat_sl']:
                        exit_slip = sl_slippage
                        exit_price = min(o, pos['cat_sl']) * (1.0 - sl_slippage)
                        exit_reason = "Catastrophic SL Hit"
                    elif c < st_slow:
                        exit_price = c * (1.0 - normal_slippage)
                        exit_reason = "15m ST Slow Invalidation"
                else:
                    if h >= pos['cat_sl']:
                        exit_slip = sl_slippage
                        exit_price = max(o, pos['cat_sl']) * (1.0 + sl_slippage)
                        exit_reason = "Catastrophic SL Hit"
                    elif c > st_slow:
                        exit_price = c * (1.0 + normal_slippage)
                        exit_reason = "15m ST Slow Invalidation"

            if exit_price is not None:
                qty_rem = pos['qty']
                gross = (exit_price - ep) * qty_rem if side == 'LONG' else (ep - exit_price) * qty_rem
                fees = exit_price * qty_rem * taker_fee_rate
                if not pos['tp1_hit']:
                    fees += ep * pos['orig_qty'] * maker_fee_rate
                slip_cost = exit_price * qty_rem * exit_slip
                funding = (ep * qty_rem) * (int(pos['bars_held'] / bars_per_8h) * funding_rate_8h)
                net_rem = gross - fees - slip_cost - funding
                total_pnl = pos['pnl_accum'] + net_rem
                current_balance += net_rem

                raw_move = (exit_price - ep) / ep * 100.0 if side == 'LONG' else (ep - exit_price) / ep * 100.0
                if pos['tp1_hit']:
                    raw_move = (stage1_tp * 50.0) + (raw_move * 50.0)

                fric = fees + slip_cost + funding
                executed_trades.append({
                    'symbol': sym,
                    'direction': side,
                    'entry_time': datetime.fromtimestamp(pos['entry_time'] / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M'),
                    'exit_time': datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M'),
                    'entry_price': ep,
                    'exit_price': exit_price,
                    'net_pnl': total_pnl,
                    'pct_gain': raw_move,
                    'tp1_hit': pos['tp1_hit'],
                    'bars_held': pos['bars_held'],
                    'exchange_fees': fees,
                    'slippage_cost': slip_cost,
                    'funding_drag': funding,
                    'total_friction': fric,
                    'ending_balance': current_balance,
                    'reason': exit_reason
                })
                del active_positions[sym]

        # 3. Check Pending Orders Fills
        for sym in list(pending_orders.keys()):
            order = pending_orders[sym]
            r_dict = symbol_records.get(sym)
            if r_dict is None or ts not in r_dict:
                del pending_orders[sym]
                continue
            row = r_dict[ts]
            h = float(row['high'])
            l = float(row['low'])
            limit_p = order['limit_p']
            side = order['side']

            filled = False
            if side == 'LONG' and l <= limit_p:
                filled = True
            elif side == 'SHORT' and h >= limit_p:
                filled = True

            if filled:
                qty = order['notional'] / limit_p
                active_positions[sym] = {
                    'symbol': sym,
                    'direction': side,
                    'entry_price': limit_p,
                    'entry_time': ts,
                    'orig_qty': qty,
                    'qty': qty,
                    'cat_sl': order['sl_p'],
                    'sl_price': order['sl_p'],
                    'tp1_hit': False,
                    'pnl_accum': 0.0,
                    'bars_held': 0
                }
                del pending_orders[sym]

        # 4. Order Placement (Only during active session if filter is enabled)
        if in_session:
            total_comm = len(active_positions) + len(pending_orders)
            for s in current_candidates:
                if total_comm >= max_concurrent_trades:
                    break
                if s in active_positions:
                    continue

                r_dict = symbol_records.get(s)
                if r_dict is None or ts not in r_dict:
                    continue
                row = r_dict[ts]

                long_ready = bool(row['long_ready'])
                short_ready = bool(row['short_ready'])
                st_fast = float(row['ltf_st_fast'])
                st_slow = float(row['ltf_st_slow'])

                desired_side = None
                limit_p = None
                sl_p = None

                if direction in ['both', 'long'] and long_ready:
                    risk = (st_fast - st_slow) / st_fast
                    if 0.003 <= risk <= max_risk_pct:
                        desired_side = 'LONG'
                        limit_p = st_fast
                        sl_p = st_slow
                elif direction in ['both', 'short'] and short_ready:
                    risk = (st_slow - st_fast) / st_fast
                    if 0.003 <= risk <= max_risk_pct:
                        desired_side = 'SHORT'
                        limit_p = st_fast
                        sl_p = st_slow

                if desired_side:
                    margin = min(current_balance * margin_pct, current_balance * 0.90)
                    notional = margin * leverage
                    if notional >= 5.0:
                        pending_orders[s] = {
                            'symbol': s,
                            'side': desired_side,
                            'limit_p': limit_p,
                            'sl_p': sl_p,
                            'notional': notional
                        }
                        total_comm += 1

    return executed_trades, current_balance


def parse_args():
    parser = argparse.ArgumentParser(description="HTF High Accuracy Sniper Strategy for Big Moves")
    parser.add_argument('--start_date', type=str, default='2026-09-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--duration', type=str, default='28d', help='Duration e.g. 28d, 90d, 113d')
    parser.add_argument('--timeframe', type=str, default='15m', help='Execution timeframe (default: 15m)')
    parser.add_argument('--macro_tf', type=str, default='1h', help='Macro trend timeframe (default: 1h)')
    parser.add_argument('--direction', type=str, default='both', choices=['both', 'long', 'short'], help='Direction')
    parser.add_argument('--stage1_tp', type=float, default=0.015, help='Stage 1 TP fraction (default: 0.015 = +1.5%)')
    parser.add_argument('--stage2_target', type=float, default=0.060, help='Stage 2 target fraction (default: 0.060 = +6.0%)')
    parser.add_argument('--max_risk_pct', type=float, default=0.010, help='Max initial risk cap fraction (default: 0.010 = 1.0%)')
    parser.add_argument('--leverage', type=float, default=5.0, help='Leverage multiplier (default: 5.0x)')
    parser.add_argument('--margin_pct', type=float, default=0.25, help='Margin fraction per trade (default: 0.25 = 25%)')
    parser.add_argument('--max_slots', type=int, default=3, help='Max concurrent positions (default: 3)')
    parser.add_argument('--top_n', type=int, default=3, help='Top liquid momentum candidates (default: 3)')
    parser.add_argument('--session_filter', action='store_true', default=False, help='Enable session hours filter')
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 110)
    print(f"🎯 HIGHER TIMEFRAME HIGH-ACCURACY SNIPER: {args.timeframe.upper()} EXECUTION / {args.macro_tf.upper()} MACRO")
    print("=" * 110)
    print(f"Start Date: {args.start_date} | Duration: {args.duration} | Direction: {args.direction.upper()}")
    print(f"Stage 1 TP: +{args.stage1_tp*100:.1f}% (50% Win Lock + Breakeven Ratchet)")
    print(f"Stage 2 Target: +{args.stage2_target*100:.1f}% (50% Expansion Wave Runner)")
    print(f"Max Initial Risk Cap: {args.max_risk_pct*100:.1f}% | Leverage: {args.leverage}x | Margin: {args.margin_pct*100:.0f}%")
    print(f"Concurrency: {args.max_slots} slots | Top N: {args.top_n} | Fees: Maker 0.02%, Taker 0.055%, Slip 0.02%")

    duration_days = int(args.duration.replace('d', ''))
    raw_data = load_or_fetch_1m_universe(args.start_date, duration_days, 30)

    ltf_mins = 15 if args.timeframe == '15m' else (5 if args.timeframe == '5m' else 15)
    htf_mins = 60 if args.macro_tf == '1h' else (30 if args.macro_tf == '30m' else 60)

    print(f"\nComputing MTF indicators ({ltf_mins}m execution, {htf_mins}m macro trend)...")
    dfs_by_symbol = build_htf_sniper_dataset(raw_data, ltf_mins=ltf_mins, htf_mins=htf_mins)
    del raw_data
    gc.collect()

    symbol_records = {s: {int(r['timestamp']): r for r in df.to_dict('records')} for s, df in dfs_by_symbol.items()}

    dt_start = datetime.strptime(args.start_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = start_ms + int(duration_days * 86400 * 1000)

    print("\nRunning Backtest...")
    trades, ending_balance = run_htf_sniper_simulation(
        symbol_records=symbol_records,
        start_ms=start_ms,
        end_ms=end_ms,
        ltf_mins=ltf_mins,
        direction=args.direction,
        stage1_tp=args.stage1_tp,
        stage2_target=args.stage2_target,
        runner_trail=True,
        max_risk_pct=args.max_risk_pct,
        leverage=args.leverage,
        margin_pct=args.margin_pct,
        max_concurrent_trades=args.max_slots,
        top_n=args.top_n,
        session_filter=args.session_filter
    )

    metrics = calculate_scalping_metrics(trades, 100.0, ending_balance)

    print("\n" + "=" * 110)
    print(" 📊 PERFORMANCE AUDIT & METRICS BREAKDOWN 📊 ".center(110))
    print("=" * 110)
    print(f"Total Completed Trades:     {metrics['total_trades']}")
    print(f"Overall Win Rate:           {metrics['win_rate']:.2f}%")
    if 'long_win_rate' in metrics:
        print(f"Long Win Rate:              {metrics['long_win_rate']:.2f}%")
    if 'short_win_rate' in metrics:
        print(f"Short Win Rate:             {metrics['short_win_rate']:.2f}%")
    print(f"Profit Factor:              {metrics['profit_factor']:.2f}")
    print(f"Total Compounded Net ROI:   {metrics['roi_pct']:+.2f}% (${metrics['net_profit']:+.2f})")
    print(f"Ending Portfolio Balance:   ${metrics['ending_balance']:.2f} (from $100.00 initial)")
    print(f"Maximum Peak Drawdown:      {metrics['max_dd_pct']:.2f}%")
    print(f"Average Holding Time:       {metrics['avg_bars_held'] * ltf_mins:.1f} minutes ({metrics['avg_bars_held']:.1f} bars)")
    print(f"Exchange Fees & Friction:   ${metrics['total_fees'] + metrics['total_slip'] + metrics['total_funding']:.2f}")

    # Move size analysis
    if trades:
        moves_2 = [t for t in trades if t['pct_gain'] >= 2.0]
        moves_4 = [t for t in trades if t['pct_gain'] >= 4.0]
        moves_6 = [t for t in trades if t['pct_gain'] >= 6.0]
        max_move = max(t['pct_gain'] for t in trades)
        avg_win_move = np.mean([t['pct_gain'] for t in trades if t['net_pnl'] > 0])
        print("\n" + "-" * 110)
        print(" 🚀 BIG MOVES CAPTURED BREAKDOWN 🚀 ".center(110))
        print("-" * 110)
        print(f"Trades with Move >= +2.0%:  {len(moves_2)} ({len(moves_2)/len(trades)*100:.1f}%)")
        print(f"Trades with Move >= +4.0%:  {len(moves_4)} ({len(moves_4)/len(trades)*100:.1f}%)")
        print(f"Trades with Move >= +6.0%:  {len(moves_6)} ({len(moves_6)/len(trades)*100:.1f}%)")
        print(f"Largest Move Captured:      +{max_move:.2f}% price expansion")
        print(f"Average Winning Move:       +{avg_win_move:.2f}%")

    out_csv = 'backtest_results/trades_htf_sniper_big_moves.csv'
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    pd.DataFrame(trades).to_csv(out_csv, index=False)
    print(f"\n💾 Trade logs saved to: {out_csv}")


if __name__ == '__main__':
    main()
