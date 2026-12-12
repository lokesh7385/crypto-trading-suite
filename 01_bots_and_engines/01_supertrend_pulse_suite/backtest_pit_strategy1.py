#!/usr/bin/env python3
"""
backtest_pit_strategy1.py
==========================
Strategy 1 (ATR Chop Filter) — Point-in-Time (PIT) Rolling Discovery Backtester
Zero Selection Lookahead Bias | Real 24h Rolling Windows | 15-min Dynamic Polling
"""

import argparse
import math
import os
import pickle
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from fetch_pit_universe import ingest_pit_universe
from market_data_engine import CACHE_DIR


# ============================================================================
#  1. STRATEGY 1 INDICATOR & SIGNAL ENGINE
# ============================================================================
def compute_strategy_1_indicators(df, ema_fast=4, ema_mid=13, ema_slow=50, atr_period=14,
                                  atr_buffer=0.15, min_bar_atr=0.30):
    """
    Computes Strategy 1 indicators and entry signal conditions:
    1. EMA 4, 13, 50
    2. True Range & ATR 14
    3. RSI 14
    4. Volume 20 SMA
    5. Refined Filter Stack:
       - Bullish Cross: EMA 4 crosses above EMA 13
       - Trend Gate: Close > EMA 50
       - Macro Slope: EMA 50 >= 0.9995 * EMA 50[3]
       - ATR Clearance: Close >= EMA 50 + (0.15 * ATR)
       - Anti-Doji: (High - Low) >= 0.30 * ATR
       - Upper 40% Close: (Close - Low) >= 0.40 * (High - Low)
       - Smart Climax: RSI <= 75.0 OR Volume > 2.0 * SMA(Volume, 20)
    """
    close = df['close'].values.astype(float)
    high = df['high'].values.astype(float)
    low = df['low'].values.astype(float)
    volume = df['volume'].values.astype(float) if 'volume' in df.columns else np.zeros(len(df))
    n = len(df)

    if n < ema_slow:
        df['ema_fast'] = close
        df['ema_mid'] = close
        df['ema_slow'] = close
        df['atr'] = np.zeros(n)
        df['long_signal'] = False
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

    delta = pd.Series(close).diff()
    gain = (delta.where(delta > 0, 0)).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / (loss.replace(0, 1e-9))
    rsi = (100 - (100 / (1 + rs))).values

    vol_sma20 = pd.Series(volume).rolling(window=20, min_periods=1).mean().values

    # ------------------------------------------------------------------------
    # Rolling 24-hour Return and Turnover Metrics (288 bars of 5m = 24 hours)
    # ------------------------------------------------------------------------
    chg_24h = pd.Series(close).pct_change(periods=288).values * 100.0
    turnover_bar = close * volume
    to_24h = pd.Series(turnover_bar).rolling(window=288, min_periods=288).sum().values

    long_signal = np.zeros(n, dtype=bool)

    for i in range(5, n):
        bullish_cross = (ema4[i - 1] <= ema13[i - 1]) and (ema4[i] > ema13[i])
        bullish_trend = close[i] > ema50[i]

        bar_rng = high[i] - low[i]
        upper_40 = ((close[i] - low[i]) >= (0.40 * bar_rng)) if bar_rng > 0 else True
        not_dumping = ema50[i] >= (ema50[i - 3] * 0.9995)
        smart_climax = (rsi[i] <= 75.0) or (volume[i] > 2.0 * vol_sma20[i])
        atr_clear_long = (close[i] >= ema50[i] + (atr_buffer * atr[i])) if atr_buffer > 0 else True
        anti_doji = (bar_rng >= min_bar_atr * atr[i]) if min_bar_atr > 0 else True

        if bullish_cross and bullish_trend and not_dumping and smart_climax and upper_40 and atr_clear_long and anti_doji:
            long_signal[i] = True

    df['ema_fast'] = ema4
    df['ema_mid'] = ema13
    df['ema_slow'] = ema50
    df['atr'] = atr
    df['rsi'] = rsi
    df['chg_24h'] = np.nan_to_num(chg_24h, nan=0.0)
    df['to_24h'] = np.nan_to_num(to_24h, nan=0.0)
    df['long_signal'] = long_signal
    return df


# ============================================================================
#  2. POINT-IN-TIME MULTI-TRADE SIMULATOR
# ============================================================================
def run_pit_backtest(
    universe_dfs,
    start_ms,
    end_ms,
    top_n=3,
    min_turnover=3_000_000.0,
    poll_interval_mins=15,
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
    max_concurrent_trades=3,
    stage1_gain=0.025,
    stage2_gain=0.05,
    be_offset=0.003,
    use_ratchet=True
):
    """
    Simulates live production behavior using Point-in-Time Discovery:
    - Every poll_interval_mins (e.g. 15m), checks all universe symbols at timestamp T.
    - Filters symbols with Turnover_24h >= min_turnover ($3M USD).
    - Ranks by Change_24h descending and takes Top N.
    - Manages existing positions with 3-Stage Dynamic Ratchet:
      * Stage 0: -5.0% Safety Stop Loss + 5m Close < EMA 50
      * Stage 1 (+2.5% Gain): Ratchet SL to Entry + 0.3% Breakeven
      * Stage 2 (+5.0% Gain): Parabolic Lock via 5m Close < EMA 13
    - If a held coin drops out of Top N, continues holding until normal exit.
    - Takes new trades when slots are free from the active PIT candidate pool.
    """
    # Build aligned fast-lookup records
    symbol_records = {}
    all_timestamps = set()

    for sym, df in universe_dfs.items():
        recs = {int(r['timestamp']): r for r in df.to_dict('records')}
        symbol_records[sym] = recs
        all_timestamps.update(recs.keys())

    sorted_timestamps = sorted(all_timestamps)

    current_balance = initial_equity
    active_positions = {}  # symbol -> position dict
    executed_trades = []
    circuit_breaker_tripped = False

    bars_per_8h = max(1, int((8 * 60) / tf_mins))
    min_margin = min_notional / leverage if leverage > 0 else min_notional
    max_margin = (max_notional / leverage) if (max_notional is not None and leverage > 0) else None

    # Current PIT Candidate Set
    current_candidates = []
    last_poll_ts = None
    discovery_timestamps = {}  # sym -> timestamp when first discovered in Top N

    def process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate):
        nonlocal current_balance
        entry_price = pos['entry_price']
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
        gross_pnl = (exit_price - entry_price) * qty
        net_pnl = gross_pnl - total_friction
        return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

        current_balance += net_pnl
        cum_roi_pct = ((current_balance - initial_equity) / initial_equity) * 100.0

        disc_time_str = datetime.fromtimestamp(pos.get('discovery_time', pos['entry_time']) / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')
        entry_time_str = datetime.fromtimestamp(pos['entry_time'] / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')
        exit_time_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')

        executed_trades.append({
            'id': len(executed_trades) + 1,
            'symbol': pos['symbol'],
            'direction': 'LONG',
            'discovery_time': disc_time_str,
            'entry_time': entry_time_str,
            'exit_time': exit_time_str,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'sl_price': pos['sl_price'],
            'peak_price': pos.get('peak_price', entry_price),
            'stage_reached': pos.get('stage', 0),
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
        ema_13 = float(row['ema_mid'])

        pos['bars_held'] += 1
        pos['peak_price'] = max(pos.get('peak_price', pos['entry_price']), h_price)

        entry_price = pos['entry_price']
        stage = pos.get('stage', 0)
        curr_sl_start = pos['sl_price']
        liq_price = entry_price * 0.90

        exit_price = None
        exit_reason = None
        exit_slip_rate = normal_slippage

        # 1. Stop Loss / Liquidation check against SL active at bar open
        if l_price <= curr_sl_start:
            exit_slip_rate = sl_slippage
            is_be = stage >= 1 and curr_sl_start >= entry_price
            if o_price < curr_sl_start:
                if o_price <= liq_price:
                    exit_price = liq_price
                    exit_reason = 'Liquidation (Gap Down Below 10x Margin)'
                else:
                    exit_price = o_price * (1.0 - sl_slippage)
                    exit_reason = 'Breakeven Stop (Gap Fill)' if is_be else 'Safety Stop Loss (Gap Fill)'
            else:
                exit_price = curr_sl_start * (1.0 - sl_slippage)
                exit_reason = f'Breakeven Stop (+{be_offset*100:.1f}%)' if is_be else 'Safety Stop Loss'

        # 2. Dynamic Ratchet Progression (Stage 1 & Stage 2)
        elif use_ratchet:
            # Stage 1: Risk Elimination (+2.5% Gain -> Move SL to Breakeven +0.3%)
            if h_price >= entry_price * (1.0 + stage1_gain):
                if pos.get('stage', 0) < 1:
                    pos['stage'] = 1
                be_sl = entry_price * (1.0 + be_offset)
                pos['sl_price'] = max(pos['sl_price'], be_sl)

            # Stage 2: Parabolic Lock (+5.0% Gain -> Close < EMA 13 Exit)
            if h_price >= entry_price * (1.0 + stage2_gain):
                if pos.get('stage', 0) < 2:
                    pos['stage'] = 2
                be_sl = entry_price * (1.0 + be_offset)
                pos['sl_price'] = max(pos['sl_price'], be_sl)

            # Intra-bar reversal: Price touched ratchet trigger then dipped to hit new SL
            if pos['sl_price'] > curr_sl_start and l_price <= pos['sl_price']:
                exit_slip_rate = sl_slippage
                exit_price = pos['sl_price'] * (1.0 - sl_slippage)
                exit_reason = f'Breakeven Stop (+{be_offset*100:.1f}%)'

        # 3. Candle Close Exit (if not stopped out intra-bar)
        if exit_price is None:
            if use_ratchet and pos.get('stage', 0) >= 2:
                if c_price < ema_13:
                    exit_price = c_price * (1.0 - normal_slippage)
                    exit_reason = 'Parabolic Lock Exit (5m Close < EMA 13)'
            else:
                if c_price < ema_50:
                    exit_price = c_price * (1.0 - normal_slippage)
                    exit_reason = 'EMA 50 Trend Invalidation'

        if exit_price is not None:
            process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate)
            del active_positions[sym]

    for ts in sorted_timestamps:
        if ts < start_ms:
            continue

        if ts > end_ms and len(active_positions) == 0:
            break

        # --------------------------------------------------------------------
        # 1. EVALUATE EXITS ON ACTIVE POSITIONS
        # --------------------------------------------------------------------
        for active_sym in list(active_positions.keys()):
            sym_dict = symbol_records.get(active_sym)
            if sym_dict is not None and ts in sym_dict:
                row = sym_dict[ts]
                check_and_exit_symbol(active_sym, row, ts)

                if current_balance < circuit_breaker:
                    circuit_breaker_tripped = True
                    break

        if circuit_breaker_tripped:
            break

        # --------------------------------------------------------------------
        # 2. POINT-IN-TIME DISCOVERY (POLLING EVERY N MINUTES, E.G. 15m)
        # --------------------------------------------------------------------
        minute_of_day = (ts // (60 * 1000)) % (24 * 60)
        is_poll_bar = (minute_of_day % poll_interval_mins == 0)

        if is_poll_bar or last_poll_ts is None:
            last_poll_ts = ts
            candidates = []
            for sym, recs in symbol_records.items():
                if ts not in recs:
                    continue
                r = recs[ts]
                to24 = float(r.get('to_24h', 0.0))
                chg24 = float(r.get('chg_24h', 0.0))

                if to24 >= min_turnover:
                    candidates.append((sym, chg24, to24))

            candidates.sort(key=lambda x: x[1], reverse=True)
            current_candidates = [x[0] for x in candidates[:top_n]]

            for rank, c_sym in enumerate(current_candidates, 1):
                if c_sym not in discovery_timestamps:
                    discovery_timestamps[c_sym] = ts

        # --------------------------------------------------------------------
        # 3. SCAN FOR NEW SIGNALS IN PIT CANDIDATE SET
        # --------------------------------------------------------------------
        if start_ms <= ts <= end_ms:
            effective_floor = max(circuit_breaker, min_margin)
            if current_balance < effective_floor:
                circuit_breaker_tripped = True
                break

            for target_sym in current_candidates:
                if len(active_positions) >= max_concurrent_trades:
                    break

                if target_sym in active_positions:
                    continue

                sym_dict = symbol_records.get(target_sym)
                if sym_dict is None or ts not in sym_dict:
                    continue

                row = sym_dict[ts]
                if not row['long_signal']:
                    continue

                c_price = float(row['close'])
                entry_price = c_price * (1.0 + normal_slippage)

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
                sl_price = entry_price - sl_dist

                active_positions[target_sym] = {
                    'symbol': target_sym,
                    'direction': 'LONG',
                    'discovery_time': discovery_timestamps.get(target_sym, ts),
                    'entry_price': entry_price,
                    'entry_time': ts,
                    'margin_locked': margin_locked,
                    'order_notional': order_notional,
                    'qty': qty,
                    'sl_price': sl_price,
                    'initial_sl': sl_price,
                    'peak_price': entry_price,
                    'stage': 0,
                    'bars_held': 0
                }

    # ------------------------------------------------------------------------
    # 4. CLOSE REMAINING OPEN POSITIONS AT DATASET CONCLUSION
    # ------------------------------------------------------------------------
    for sym in list(active_positions.keys()):
        pos_df = universe_dfs.get(sym)
        if pos_df is not None and len(pos_df) > 0:
            last_row = pos_df.iloc[-1].to_dict()
            last_c = float(last_row['close'])
            last_ts = int(last_row['timestamp'])
            active_positions[sym]['bars_held'] += 1
            exit_price = last_c * (1.0 - normal_slippage)
            process_exit(active_positions[sym], last_row, last_ts, exit_price, 'Market Close (End of Data)', normal_slippage)
            del active_positions[sym]

    return executed_trades, current_balance, circuit_breaker_tripped


# ============================================================================
#  3. METRICS EVALUATION
# ============================================================================
def calculate_metrics(trades, initial_balance, ending_balance):
    total_trades = len(trades)
    wins = [t for t in trades if t['net_pnl'] > 0]
    losses = [t for t in trades if t['net_pnl'] <= 0]
    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gross_profit = sum(t['net_pnl'] for t in wins)
    gross_loss = abs(sum(t['net_pnl'] for t in losses))
    net_profit = ending_balance - initial_balance
    roi_pct = (net_profit / initial_balance) * 100.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    total_fees = sum(t['exchange_fees'] for t in trades)
    total_slip = sum(t['slippage_cost'] for t in trades)
    total_funding = sum(t['funding_drag'] for t in trades)
    total_fric = sum(t['total_friction'] for t in trades)

    equity_curve = [initial_balance] + [t['ending_balance'] for t in trades]
    peak = equity_curve[0]
    max_dd_pct = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0 if peak > 0 else 0
        if dd > max_dd_pct:
            max_dd_pct = dd

    return {
        'total_trades': total_trades,
        'wins': len(wins),
        'losses': len(losses),
        'win_rate': win_rate,
        'net_profit': net_profit,
        'roi_pct': roi_pct,
        'profit_factor': profit_factor,
        'max_dd_pct': max_dd_pct,
        'ending_balance': ending_balance,
        'total_fees': total_fees,
        'total_slip': total_slip,
        'total_funding': total_funding,
        'total_friction': total_fric
    }


# ============================================================================
#  4. MAIN CLI RUNNER
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Strategy 1 — Point-in-Time (PIT) Rolling Discovery Engine",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('--start_date', '-d', type=str, default='2026-08-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--duration', type=str, default='14d', help='Duration in days (e.g. 14d, 7d, 30d)')
    parser.add_argument('--top_n', type=int, default=3, help='Number of rolling top gainers to select (Default: 3)')
    parser.add_argument('--universe_size', type=int, default=80, help='Liquid universe candidate pool size (Default: 80)')
    parser.add_argument('--min_turnover', type=float, default=3_000_000.0, help='Minimum rolling 24h turnover in USD (Default: $3,000,000)')
    parser.add_argument('--poll_interval', type=int, default=15, help='Dynamic scanner polling interval in minutes (Default: 15m)')
    parser.add_argument('--max_trades', type=int, default=3, help='Maximum concurrent trades (Default: 3)')
    parser.add_argument('--initial_balance', type=float, default=10.0, help='Starting capital in USD (Default: $10.00)')
    parser.add_argument('--margin_pct', type=float, default=0.10, help='Margin fraction per trade (Default: 0.10 = 10%%)')
    parser.add_argument('--leverage', type=float, default=10.0, help='Isolated leverage (Default: 10x)')
    parser.add_argument('--safety_sl', type=float, default=0.05, help='Safety Stop Loss percentage (Default: 0.05 = 5.0%%)')
    parser.add_argument('--stage1_gain', type=float, default=0.025, help='Stage 1 trigger gain to move SL to breakeven (Default: 0.025 = 2.5%%)')
    parser.add_argument('--stage2_gain', type=float, default=0.050, help='Stage 2 trigger gain to switch exit to EMA 13 (Default: 0.050 = 5.0%%)')
    parser.add_argument('--be_offset', type=float, default=0.003, help='Breakeven SL offset above entry (Default: 0.003 = 0.3%%)')
    parser.add_argument('--disable_ratchet', action='store_true', default=False, help='Disable 3-Stage Dynamic Ratchet and use vanilla EMA 50 exit')
    parser.add_argument('--min_notional', type=float, default=5.0, help='Minimum exchange notional in USD (Default: $5.00)')
    parser.add_argument('--max_notional', type=float, default=500.0, help='Maximum notional cap in USD (Default: $500.00)')
    parser.add_argument('--proxy', type=str, default=None, help='Proxy URL')
    parser.add_argument('--export_csv', action='store_true', default=True, help='Export trade log CSV')

    args = parser.parse_args()

    proxy_url = args.proxy or os.environ.get('HTTPS_PROXY') or os.environ.get('HTTP_PROXY')
    duration_days = int(args.duration.rstrip('d')) if args.duration.endswith('d') else int(args.duration)

    dt_start = datetime.strptime(args.start_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    dt_end = dt_start + timedelta(days=duration_days)
    start_date_str = dt_start.strftime('%Y-%m-%d')
    end_date_str = dt_end.strftime('%Y-%m-%d')

    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)

    ratchet_status = f"3-Stage Dynamic Ratchet (+{args.stage1_gain*100:.1f}% -> BE +{args.be_offset*100:.1f}%, +{args.stage2_gain*100:.1f}% -> Close < EMA 13 Parabolic Lock)" if not args.disable_ratchet else "Vanilla EMA 50 Close (Ratchet Disabled)"

    print("=" * 95)
    print(" ⚡ STRATEGY 1 — POINT-IN-TIME (PIT) ROLLING DISCOVERY ENGINE ⚡ ".center(95))
    print(" [ZERO SELECTION LOOKAHEAD BIAS | 24H ROLLING TURNOVER & RETURN | 15m DYNAMIC POLLING] ".center(95))
    print("=" * 95)
    print(f"🗓️  Period          : {start_date_str} to {end_date_str} ({duration_days} Days) | Timeframe: 5m")
    print(f"💰  Capital         : ${args.initial_balance:.2f} USDT | Compounding {args.margin_pct * 100:.0f}% Margin @ {args.leverage:.0f}x Leverage")
    print(f"🎯  Selection       : Rolling Top {args.top_n} Gainers every {args.poll_interval}m (Min Turnover ${args.min_turnover:,.0f})")
    print(f"📦  Universe Pool   : Top {args.universe_size} Liquid Verified Bybit USDT Perpetuals (24h Pre-warm Buffer)")
    print(f"🛡️  Max Trades      : {args.max_trades} Concurrent Slots | Exit: {ratchet_status}")
    print(f"📉  Friction Model  : Taker Fee (0.11% RT) + Slippage (0.02% Entry/Exit, 0.05% SL) + 8h Funding Drag")
    print("=" * 95)

    # 1. Load or Ingest Universe
    pkl_filename = f"pit_universe_5m_{start_date_str}_{duration_days}d_{args.universe_size}syms.pkl"
    pkl_path = os.path.join(CACHE_DIR, pkl_filename)

    if os.path.exists(pkl_path):
        print(f"📦 Loading cached PIT universe from: {pkl_filename} ...")
        with open(pkl_path, 'rb') as f:
            bundle = pickle.load(f)
        universe_raw = bundle['data']
    else:
        print(f"📥 Ingesting PIT universe ({args.universe_size} symbols)...")
        universe_raw = ingest_pit_universe(
            start_date_str=start_date_str,
            duration_days=duration_days,
            top_n=args.universe_size,
            proxy_url=proxy_url
        )

    print(f"⚙️ Computing Strategy 1 indicators & 24h rolling metrics for {len(universe_raw)} universe symbols...")
    t0_ind = time.time()
    universe_processed = {}
    for sym, raw_df in universe_raw.items():
        if len(raw_df) >= 288:
            universe_processed[sym] = compute_strategy_1_indicators(raw_df.copy())

    ind_elapsed = time.time() - t0_ind
    print(f"✅ Pre-computed metric matrices in {ind_elapsed:.2f}s ({len(universe_processed)} valid symbols).\n")

    # 2. Run Point-in-Time Backtest Simulation
    t0_sim = time.time()
    trades, ending_balance, cb_tripped = run_pit_backtest(
        universe_dfs=universe_processed,
        start_ms=start_ms,
        end_ms=end_ms,
        top_n=args.top_n,
        min_turnover=args.min_turnover,
        poll_interval_mins=args.poll_interval,
        tf_mins=5,
        initial_equity=args.initial_balance,
        margin_pct=args.margin_pct,
        leverage=args.leverage,
        safety_sl_pct=args.safety_sl,
        min_notional=args.min_notional,
        max_notional=args.max_notional,
        max_concurrent_trades=args.max_trades,
        stage1_gain=args.stage1_gain,
        stage2_gain=args.stage2_gain,
        be_offset=args.be_offset,
        use_ratchet=(not args.disable_ratchet)
    )
    sim_elapsed = time.time() - t0_sim

    m = calculate_metrics(trades, args.initial_balance, ending_balance)

    print("=" * 95)
    print(f"📊 POINT-IN-TIME (PIT) PERFORMANCE RESULTS ({sim_elapsed:.2f}s):")
    print(f"   • Starting Balance : ${args.initial_balance:.2f}")
    print(f"   • Ending Balance   : ${ending_balance:.2f}")
    print(f"   • Net Profit       : ${m['net_profit']:+.2f} ({m['roi_pct']:+.2f}%)")
    print(f"   • Win Rate         : {m['win_rate']:.1f}% ({m['wins']} wins / {m['losses']} losses)")
    print(f"   • Profit Factor    : {m['profit_factor']:.2f}")
    print(f"   • Max Drawdown     : {m['max_dd_pct']:.1f}%")
    print(f"   • Total Trades     : {m['total_trades']}")
    if cb_tripped:
        print(f"   🚨 Circuit Breaker Tripped: Balance dropped below ${circuit_breaker:.2f}!")

    print(f"\n💸 FRICTION & DRAG (Total Deductions: ${m['total_friction']:.2f}):")
    print(f"   • Exchange Fees    : ${m['total_fees']:.2f} (0.11% Taker round-trip)")
    print(f"   • Slippage Cost    : ${m['total_slip']:.2f}")
    print(f"   • 8-Hour Funding   : ${m['total_funding']:.2f}")
    print("=" * 95)

    if trades:
        tdf = pd.DataFrame(trades)
        print("\n🔍 RECENT TRADES SAMPLE (First Discovered vs. Entry Time):")
        cols = ['id', 'symbol', 'discovery_time', 'entry_time', 'exit_time', 'net_pnl', 'return_pct', 'ending_balance', 'exit_reason']
        print(tdf[cols].tail(10).to_string(index=False))

        print("\n📊 EXIT REASONS SUMMARY:")
        print(tdf['exit_reason'].value_counts().to_string())

        if args.export_csv:
            os.makedirs('backtest_results', exist_ok=True)
            csv_path = f"backtest_results/strategy1_pit_{start_date_str}_{duration_days}d.csv"
            tdf.to_csv(csv_path, index=False)
            print(f"\n💾 Point-in-Time trade log exported to: {csv_path}")

    return m


if __name__ == '__main__':
    main()
