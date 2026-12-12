#!/usr/bin/env python3
"""
Multi-Timeframe Dual Supertrend Limit-Pullback System (1min.py)
===============================================================
Zero-Lookahead | Dual Supertrend (5m HTF / 1m LTF) | Dynamic Limit Pullbacks

Features:
- Dual Supertrend Mathematics:
  * ST_Fast: ATR Length 21, Multiplier 1.0 (Dynamic S/R anchor & limit entry price).
  * ST_Slow: ATR Length 14, Multiplier 2.0 (Structural trailing stop & macro boundary).
  * Source: Median Price hl2 = (High + Low) / 2.
- Multi-Timeframe Structure (Default: HTF=5m, LTF=1m, fully configurable):
  * HTF Macro Filter (Completed HTF Bars Only):
    - Strong Bullish : HTF_Close > HTF_ST_Fast AND HTF_Close > HTF_ST_Slow
    - Strong Bearish : HTF_Close < HTF_ST_Fast AND HTF_Close < HTF_ST_Slow
    - Neutral / Chop : Price between bands -> Cancels pending orders, blocks entries.
  * LTF Confirmation & Dynamic Entry (1m Execution):
    - Trend Sync   : 1m direction must match HTF macro trend.
    - Limit Orders : Dynamic Limit Buy/Sell at 1m ST_Fast(21, 1).
    - Resync       : Cancel & replace limit order at updated ST_Fast each 1m close.
    - Fill Check   : Long fills if 1m_Low <= Limit_Price; Short fills if 1m_High >= Limit_Price.
- Invalidation & Trailing Exits:
  * Catastrophic Hard Stop : -3.0% from fill price to guard against flash slippage.
  * Structural Trail Exit  : 1m Close < 1m_ST_Slow (Long) or 1m Close > 1m_ST_Slow (Short).
  * Macro Invalidation     : Market-close if HTF flips to Neutral or reverses.
- Zero Selection Lookahead Bias:
  * Dynamic Top 10 Gainers / Movers polled point-in-time every 15m.
  * Minimum 24h USD turnover >= $3,000,000.
  * 5 maximum concurrent slots with compounding 10% margin @ 10x leverage.
- Realistic Execution Safeguards:
  * Maker fee (0.02%) on limit fills, zero entry slippage.
  * Market taker fee (0.055%) + 0.02% slippage on exits.
  * 8-hour funding drag (0.01% / 8h).
"""

import argparse
import gc
import math
import os
import pickle
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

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


def load_env_file(env_path='.env'):
    """Zero-dependency fallback .env loader."""
    if os.path.exists(env_path):
        try:
            with open(env_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        k, v = line.split('=', 1)
                        k = k.strip()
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

from fetch_pit_universe import get_top_liquid_linear_symbols, load_or_fetch_daily_pit_universe
from market_data_engine import (
    CACHE_DIR,
    fetch_ohlcv_real,
    get_verified_linear_symbols,
)


# ============================================================================
#  1. CORE DUAL SUPERTREND INDICATOR ENGINE
# ============================================================================
def compute_supertrend(high, low, close, period=21, multiplier=1.0):
    """
    Computes standard Supertrend using median price hl2 = (high + low) / 2.0
    and Wilder's ATR smoothing.
    Returns:
    - st_values: Current Supertrend price line.
    - st_direction: 1 = Bullish (Green, line below close), -1 = Bearish (Red, line above close).
    """
    n = len(close)
    if n == 0:
        return np.array([]), np.array([])

    high = high.astype(float)
    low = low.astype(float)
    close = close.astype(float)

    # 1. True Range
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    # 2. Wilder's ATR Smoothing
    atr = np.zeros(n)
    if n >= period:
        atr[period - 1] = np.mean(tr[:period])
        for i in range(period, n):
            atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    # 3. Median Price Bands
    hl2 = (high + low) / 2.0
    basic_ub = hl2 + multiplier * atr
    basic_lb = hl2 - multiplier * atr

    final_ub = np.copy(basic_ub)
    final_lb = np.copy(basic_lb)
    st = np.copy(basic_lb)
    st_dir = np.ones(n, dtype=int)

    # 4. Supertrend Ratchet State Logic
    for i in range(period, n):
        if basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]:
            final_ub[i] = basic_ub[i]
        else:
            final_ub[i] = final_ub[i - 1]

        if basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]:
            final_lb[i] = basic_lb[i]
        else:
            final_lb[i] = final_lb[i - 1]

        if st_dir[i - 1] == 1:
            if close[i] < final_lb[i]:
                st_dir[i] = -1
                st[i] = final_ub[i]
            else:
                st_dir[i] = 1
                st[i] = final_lb[i]
        else:
            if close[i] > final_ub[i]:
                st_dir[i] = 1
                st[i] = final_lb[i]
            else:
                st_dir[i] = -1
                st[i] = final_ub[i]

    return st, st_dir


# ============================================================================
#  2. MULTI-TIMEFRAME HTF AGGREGATION & ZERO-LOOKAHEAD ALIGNMENT
# ============================================================================
def resample_ohlcv_df(df_1m, tf_mins):
    """Resamples 1m OHLCV dataframe to any specified timeframe in minutes."""
    if tf_mins == 1:
        return df_1m.copy()
    df = df_1m.copy()
    df['dt'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df.set_index('dt', inplace=True)
    agg_dict = {
        'timestamp': 'first',
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }
    res = df.resample(f'{tf_mins}min').agg(agg_dict).dropna().reset_index(drop=True)
    return res


def compute_all_indicators_mtf(df_1m, ltf_mins=1, htf_mins=5):
    """
    Computes:
    - LTF candles (default 1m) and HTF candles (default 5m)
    - HTF Dual Supertrend (ST_Fast 21, 1.0 and ST_Slow 14, 2.0)
    - HTF Macro State:
        1: Strong Bullish (Close > Fast AND Close > Slow)
       -1: Strong Bearish (Close < Fast AND Close < Slow)
        0: Neutral / Chop (Price between bands -> blocks entries, cancels limits)
    - Zero HTF Lookahead Alignment: HTF metrics shifted by 1 completed bar
    - LTF Dual Supertrend (ST_Fast 21, 1.0 and ST_Slow 14, 2.0)
    - Rolling 24h Return and 24h Turnover (USD)
    - Trend Synchronization flags
    """
    if len(df_1m) < 1440:
        return None

    # 1. Build LTF & HTF
    ltf_df = resample_ohlcv_df(df_1m, ltf_mins)
    htf_df = resample_ohlcv_df(df_1m, htf_mins)

    if len(htf_df) < 25 or len(ltf_df) < 25:
        return None

    # 2. HTF Dual Supertrend
    h_h = htf_df['high'].values.astype(float)
    h_l = htf_df['low'].values.astype(float)
    h_c = htf_df['close'].values.astype(float)
    htf_fast_val, htf_fast_dir = compute_supertrend(h_h, h_l, h_c, period=21, multiplier=1.0)
    htf_slow_val, htf_slow_dir = compute_supertrend(h_h, h_l, h_c, period=14, multiplier=2.0)

    is_strong_bull = (h_c > htf_fast_val) & (h_c > htf_slow_val)
    is_strong_bear = (h_c < htf_fast_val) & (h_c < htf_slow_val)
    htf_state = np.where(is_strong_bull, 1, np.where(is_strong_bear, -1, 0))

    htf_df['htf_st_fast'] = htf_fast_val
    htf_df['htf_st_slow'] = htf_slow_val
    htf_df['htf_state'] = htf_state
    htf_df['dt'] = pd.to_datetime(htf_df['timestamp'], unit='ms', utc=True)
    htf_df.set_index('dt', inplace=True)

    # 3. Align HTF to LTF with Zero Lookahead (Shift completed HTF by 1)
    ltf_df['dt'] = pd.to_datetime(ltf_df['timestamp'], unit='ms', utc=True)
    ltf_df.set_index('dt', inplace=True)
    htf_shifted = htf_df[['htf_st_fast', 'htf_st_slow', 'htf_state']].shift(1)
    joined = ltf_df.join(htf_shifted).ffill().dropna().reset_index(drop=True)

    # 4. LTF Dual Supertrend
    l_h = joined['high'].values.astype(float)
    l_l = joined['low'].values.astype(float)
    l_c = joined['close'].values.astype(float)
    l_v = joined['volume'].values.astype(float) if 'volume' in joined.columns else np.zeros(len(joined))

    st_fast_val, st_fast_dir = compute_supertrend(l_h, l_l, l_c, period=21, multiplier=1.0)
    st_slow_val, st_slow_dir = compute_supertrend(l_h, l_l, l_c, period=14, multiplier=2.0)

    joined['ltf_st_fast'] = st_fast_val
    joined['ltf_st_fast_dir'] = st_fast_dir
    joined['ltf_st_slow'] = st_slow_val
    joined['ltf_st_slow_dir'] = st_slow_dir

    # 5. Rolling 24-Hour Return & Turnover (1,440 minutes = 24 hours)
    bars_24h = int(1440 / ltf_mins)
    s_close = pd.Series(l_c)
    chg_24h = s_close.pct_change(periods=bars_24h).values * 100.0
    turnover_bar = l_c * l_v
    to_24h = pd.Series(turnover_bar).rolling(window=bars_24h, min_periods=bars_24h).sum().values

    joined['chg_24h'] = np.nan_to_num(chg_24h, nan=0.0)
    joined['to_24h'] = np.nan_to_num(to_24h, nan=0.0)

    # 6. Trend Synchronization State
    # Long: HTF Bullish (1) AND LTF Fast Bullish (1) AND LTF Slow Bullish (1)
    # Short: HTF Bearish (-1) AND LTF Fast Bearish (-1) AND LTF Slow Bearish (-1)
    htf_st_arr = joined['htf_state'].values
    joined['long_ready'] = (htf_st_arr == 1) & (st_fast_dir == 1) & (st_slow_dir == 1)
    joined['short_ready'] = (htf_st_arr == -1) & (st_fast_dir == -1) & (st_slow_dir == -1)

    return joined


# ============================================================================
#  4. UNIVERSE INGESTION & PICKLE CACHE ENGINE
# ============================================================================
def load_or_fetch_1m_universe(start_date_str, duration_days=14, universe_size=80, proxy_url=None, max_workers=8, option_a=True, top_n=20):
    """
    Loads 1m data for the universe.
    - If option_a is True (Default: Option A): Uses Day-by-Day Historical Universe Discovery,
      querying Bybit daily candles to discover dynamic top gainers on each calendar date.
    - If option_a is False (Option B): Uses static top liquid perpetuals pool.
    """
    if option_a:
        return load_or_fetch_daily_pit_universe(
            start_date_str=start_date_str,
            duration_days=duration_days,
            top_n=top_n,
            timeframe='1m',
            proxy_url=proxy_url,
            max_workers=max_workers
        )

    os.makedirs(CACHE_DIR, exist_ok=True)
    pkl_filename = f"pit_universe_1m_{start_date_str}_{duration_days}d_{universe_size}syms.pkl"
    pkl_path = os.path.join(CACHE_DIR, pkl_filename)

    if os.path.exists(pkl_path):
        print(f"📦 Loading cached 1m universe from: {pkl_filename} ...")
        with open(pkl_path, 'rb') as f:
            bundle = pickle.load(f)
        return bundle['data']

    # 1. Get Top Liquid Verified Bybit Perpetuals
    liquid_symbols = get_top_liquid_linear_symbols(n=universe_size, proxy_url=proxy_url)
    if not liquid_symbols:
        print("[1m Ingestion Error] No liquid symbols retrieved. Aborting.")
        return {}

    dt_start = datetime.strptime(start_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    warmup_dt = dt_start - timedelta(days=1)  # 24h warmup buffer (1,440 1m bars)
    warmup_date_str = warmup_dt.strftime('%Y-%m-%d')
    total_fetch_days = duration_days + 1

    print(f"📥 Loading/Fetching 1m OHLCV data for {len(liquid_symbols)} symbols (Warm-up: {warmup_date_str} +{total_fetch_days}d)...")
    universe_dfs = {}

    def fetch_task(item):
        sym = item['symbol']
        try:
            df = fetch_ohlcv_real(
                symbol=sym,
                start_date_str=warmup_date_str,
                days=total_fetch_days,
                timeframe='1m',
                proxy_url=proxy_url
            )
            if df is not None and len(df) > 0:
                df = df.copy()
                df.sort_values(by='timestamp', inplace=True)
                df.drop_duplicates(subset=['timestamp'], inplace=True)
                df.reset_index(drop=True, inplace=True)
                return sym, df, None
            return sym, None, "Empty dataframe"
        except Exception as e:
            return sym, None, str(e)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_task, item): item for item in liquid_symbols}
        for future in as_completed(futures):
            sym, df, err = future.result()
            if df is not None and len(df) >= 1440:
                universe_dfs[sym] = df
            else:
                print(f"  ⚠️ Symbol {sym} failed or insufficient bars: {err}")

    elapsed = time.time() - t0
    print(f"✅ Loaded {len(universe_dfs)}/{len(liquid_symbols)} symbols in {elapsed:.2f}s.")

    # Save to high-speed pickle cache
    with open(pkl_path, 'wb') as f:
        pickle.dump({
            'start_date': start_date_str,
            'duration_days': duration_days,
            'universe_symbols': list(universe_dfs.keys()),
            'data': universe_dfs
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"💾 1m universe cache saved: {pkl_filename} ({os.path.getsize(pkl_path) / (1024 * 1024):.2f} MB)")

    return universe_dfs


# ============================================================================
#  5. POINT-IN-TIME SCALPING SIMULATOR (Dynamic Limit Orders)
# ============================================================================
def run_scalping_simulation(
    symbol_records,
    start_ms,
    end_ms,
    ltf_mins=1,
    top_n=10,
    min_turnover=3_000_000.0,
    poll_interval_mins=15,
    direction='both',       # 'both', 'long', 'short'
    catastrophic_sl_pct=None,# Optional catastrophic hard stop (Default: None = Disabled, exits strictly at Slow ST)
    min_sl_dist_pct=0.30,   # Minimum distance % between ST_Fast and ST_Slow (guards against fee drag)
    cooldown_bars=15,       # Post-exit cooldown in LTF bars
    loss_cooldown_bars=60,  # Post-loss cooldown in LTF bars (protects against chop traps)
    session_max_dd=None,    # Optional max trailing session drawdown fraction from peak (e.g. 0.15 = 15%)
    split_tp=False,         # Default: False (100% Full Take Profit at 1.0% + Trailing SL)
    tp1_pct=0.010,          # TP1 price target fraction (Default: 0.010 = 1.0% price move, +10% on margin @ 10x)
    tp2_pct=0.030,          # TP2 price target fraction (Default: 0.030 = 3.0% price move, +30% on margin @ 10x)
    tp_pct=0.010,           # Single 100% TP target fraction (Default: 0.010 = 1.0% price move, +10% on margin @ 10x)
    tp_mult=None,           # Optional R:R take-profit multiplier (e.g. 1.5)
    be_mult=None,           # Optional R:R breakeven ratchet trigger (e.g. 1.0)
    trailing_tp_trigger=None, # Optional activation threshold for Trailing TP (e.g. 0.005 = 0.5%)
    trailing_tp_pullback=None,# Optional callback pullback fraction from peak (e.g. 0.002 = 0.20%)
    maker_fee_rate=0.0002,  # 0.02% Limit maker entry fee
    taker_fee_rate=0.00055, # 0.055% Market taker exit fee
    normal_slippage=0.0002, # 0.02% Exit slippage
    sl_slippage=0.0005,     # 0.05% Catastrophic stop slippage
    funding_rate_8h=0.0001, # 0.01% / 8h funding drag
    initial_equity=10.0,
    margin_pct=0.10,
    leverage=10.0,
    min_notional=5.0,
    max_notional=500.0,
    max_concurrent_trades=5,
    circuit_breaker=2.0,
    compound=True,
    session_filter=True,       # Restrict trade entries to designated session hours
    session_start_ist='13:00', # Session start in IST (Default: 1:00 PM IST)
    session_end_ist='21:00',   # Session end in IST (Default: 9:00 PM IST)
    session_close_eod=True     # Force close open positions when session ends (9:00 PM IST; Default: True)
):
    """
    Simulates the Multi-Timeframe Dual Supertrend Limit-Pullback System:
    - Zero lookahead point-in-time Top 10 candidate discovery.
    - Dynamic Limit Order placement on LTF ST_Fast(21, 1).
    - Minute-by-minute order resync on candle close with rate limit modeling.
    - Fill condition: Long fills on Low <= Limit; Short fills on High >= Limit.
    - Exits: Structural LTF ST_Slow trailing, HTF trend invalidation, Catastrophic 3% stop.
    - Session Filter: Restricts order placement & fills to active hours (e.g. 10 AM to 8 PM IST).
    - Rate Limit Safeguard: Tracks order creations, resyncs, cancellations to model realistic exchange API budgets.
    """
    all_timestamps = sorted(list(set.union(*[set(recs.keys()) for recs in symbol_records.values()])))

    # Parse IST session hours
    session_start_min = None
    session_end_min = None
    if session_filter and session_start_ist and session_end_ist:
        try:
            s_parts = session_start_ist.strip().split(':')
            e_parts = session_end_ist.strip().split(':')
            session_start_min = int(s_parts[0]) * 60 + int(s_parts[1])
            session_end_min = int(e_parts[0]) * 60 + int(e_parts[1])
        except Exception as e:
            print(f"[Warning] Could not parse session hours: {e}. Disabling session filter.")
            session_filter = False

    ist_offset_ms = (5 * 3600 + 30 * 60) * 1000  # +5:30 for IST
    ist_tz = timezone(timedelta(hours=5, minutes=30))

    current_balance = initial_equity
    active_positions = {}  # sym -> position dict
    pending_orders = {}    # sym -> order dict
    last_exit_ts = {}      # sym -> timestamp of last exit (cooldown guard)
    last_exit_is_loss = {} # sym -> bool (True if last exit was a loss)
    executed_trades = []
    circuit_breaker_tripped = False
    session_peak_balance = initial_equity
    was_in_session = False
    session_cb_tripped = False

    # Rate limit & order activity counters
    order_stats = {
        'orders_placed': 0,
        'orders_resynced': 0,
        'orders_cancelled': 0,
        'orders_filled': 0
    }

    bars_per_8h = int(480 / ltf_mins)
    bar_ms = ltf_mins * 60 * 1000
    min_margin = min_notional / leverage if leverage > 0 else min_notional
    max_margin = (max_notional / leverage) if (max_notional is not None and leverage > 0) else None

    current_candidates = []
    last_poll_ts = None
    discovery_timestamps = {}

    def process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate, exit_fraction=1.0):
        nonlocal current_balance
        entry_price = pos['entry_price']
        exit_qty = pos['qty'] * exit_fraction
        order_notional = pos['order_notional'] * exit_fraction
        bars_held = pos['bars_held']
        side = pos['direction']

        entry_fee = order_notional * maker_fee_rate  # Limit maker fee
        exit_notional = exit_price * exit_qty
        exit_fee = exit_notional * taker_fee_rate    # Market taker fee
        total_fees = entry_fee + exit_fee

        entry_slip = 0.0  # Zero slippage on limit fill
        exit_slip = exit_notional * exit_slip_rate
        total_slippage = entry_slip + exit_slip

        funding_events = int(bars_held / bars_per_8h)
        funding_drag = order_notional * (funding_events * funding_rate_8h)

        total_friction = total_fees + total_slippage + funding_drag

        if side == 'LONG':
            gross_pnl = (exit_price - entry_price) * exit_qty
        else:
            gross_pnl = (entry_price - exit_price) * exit_qty

        net_pnl = gross_pnl - total_friction
        return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

        current_balance += net_pnl
        cum_roi_pct = ((current_balance - initial_equity) / initial_equity) * 100.0

        disc_time_str = datetime.fromtimestamp(pos.get('discovery_time', pos['entry_time']) / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')
        entry_time_str = datetime.fromtimestamp(pos['entry_time'] / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')
        exit_time_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')
        entry_time_ist_str = datetime.fromtimestamp(pos['entry_time'] / 1000, tz=ist_tz).strftime('%Y-%m-%d %H:%M')
        exit_time_ist_str = datetime.fromtimestamp(ts / 1000, tz=ist_tz).strftime('%Y-%m-%d %H:%M')

        executed_trades.append({
            'id': len(executed_trades) + 1,
            'symbol': pos['symbol'],
            'direction': side,
            'discovery_time': disc_time_str,
            'entry_time': entry_time_str,
            'exit_time': exit_time_str,
            'entry_time_ist': entry_time_ist_str,
            'exit_time_ist': exit_time_ist_str,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'sl_price': pos.get('st_slow_val') or pos.get('catastrophic_sl') or pos['entry_price'],
            'margin_locked': pos['margin_locked'] * exit_fraction,
            'order_notional': order_notional,
            'qty': exit_qty,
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
            'bars_held': bars_held,
            'fraction': exit_fraction
        })

        if exit_fraction >= 1.0 or pos['qty'] <= exit_qty * 1.01:
            last_exit_ts[pos['symbol']] = ts
            last_exit_is_loss[pos['symbol']] = (net_pnl < 0)
            return True
        else:
            pos['qty'] -= exit_qty
            pos['order_notional'] -= order_notional
            pos['margin_locked'] -= (pos['margin_locked'] * exit_fraction)
            return False

    def check_and_exit_position(sym, row, ts):
        pos = active_positions[sym]
        o_price = float(row['open'])
        c_price = float(row['close'])
        h_price = float(row['high'])
        l_price = float(row['low'])
        htf_st = int(row['htf_state'])
        ltf_slow_val = float(row['ltf_st_slow'])

        pos['bars_held'] += 1
        pos['peak_price'] = max(pos.get('peak_price', pos['entry_price']), h_price) if pos['direction'] == 'LONG' else min(pos.get('peak_price', pos['entry_price']), l_price)

        entry_price = pos['entry_price']
        side = pos['direction']
        cat_sl = pos.get('catastrophic_sl')
        risk_dist = pos['risk_dist']

        # 1. Catastrophic Stop (Optional hard disaster stop)
        if cat_sl is not None:
            cat_hit = False
            if side == 'LONG' and l_price <= cat_sl:
                cat_hit = True
                exit_price = min(o_price, cat_sl) * (1.0 - sl_slippage)
            elif side == 'SHORT' and h_price >= cat_sl:
                cat_hit = True
                exit_price = max(o_price, cat_sl) * (1.0 + sl_slippage)

            if cat_hit:
                sl_label = f'Catastrophic Stop (-{catastrophic_sl_pct*100:.1f}%)' if catastrophic_sl_pct else 'Catastrophic Stop'
                process_exit(pos, row, ts, exit_price, sl_label, sl_slippage, exit_fraction=1.0)
                del active_positions[sym]
                return

        # 2. Take Profit Logic (Only for trades <= 50% margin; >50% margin trades trail Slow ST only)
        margin_locked = pos.get('margin_locked', 0.0)
        bal = max(current_balance, 1.0)
        is_high_margin = (margin_locked / bal > 0.50) or (margin_pct > 0.50)

        if not is_high_margin:
            if split_tp:
                tp1_target = pos.get('tp1_price', entry_price * (1.0 + tp1_pct) if side == 'LONG' else entry_price * (1.0 - tp1_pct))
                tp2_target = pos.get('tp2_price', entry_price * (1.0 + tp2_pct) if side == 'LONG' else entry_price * (1.0 - tp2_pct))

                # Leg 1: 50% Take Profit at tp1_pct (1.0%)
                if not pos.get('tp1_hit', False):
                    tp1_triggered = False
                    if (side == 'LONG' and h_price >= tp1_target) or (side == 'SHORT' and l_price <= tp1_target):
                        tp1_triggered = True

                    if tp1_triggered:
                        pos['tp1_hit'] = True
                        ex_p = tp1_target * (1.0 - normal_slippage) if side == 'LONG' else tp1_target * (1.0 + normal_slippage)
                        process_exit(pos, row, ts, ex_p, f'TP1 Partial Hit (+{tp1_pct*100:.1f}% / 50% Size)', normal_slippage, exit_fraction=0.50)
                        if be_mult is not None:
                            pos['be_active'] = True

                # Leg 2: 50% Take Profit at tp2_pct (3.0%) - only if TP1 has already hit
                if pos.get('tp1_hit', False):
                    tp2_triggered = False
                    if (side == 'LONG' and h_price >= tp2_target) or (side == 'SHORT' and l_price <= tp2_target):
                        tp2_triggered = True

                    if tp2_triggered:
                        ex_p = tp2_target * (1.0 - normal_slippage) if side == 'LONG' else tp2_target * (1.0 + normal_slippage)
                        process_exit(pos, row, ts, ex_p, f'TP2 Final Hit (+{tp2_pct*100:.1f}% / Remaining 50%)', normal_slippage, exit_fraction=1.0)
                        del active_positions[sym]
                        return

            elif pos.get('tp_price') is not None:
                # Single-target baseline
                if side == 'LONG' and h_price >= pos['tp_price']:
                    ex_p = pos['tp_price'] * (1.0 - normal_slippage)
                    reason = f'Take Profit Hit (1:{tp_mult:.1f} R:R)' if tp_mult is not None else f'Take Profit Hit (+{tp_pct*100:.1f}%)'
                    process_exit(pos, row, ts, ex_p, reason, normal_slippage, exit_fraction=1.0)
                    del active_positions[sym]
                    return
                elif side == 'SHORT' and l_price <= pos['tp_price']:
                    ex_p = pos['tp_price'] * (1.0 + normal_slippage)
                    reason = f'Take Profit Hit (1:{tp_mult:.1f} R:R)' if tp_mult is not None else f'Take Profit Hit (+{tp_pct*100:.1f}%)'
                    process_exit(pos, row, ts, ex_p, reason, normal_slippage, exit_fraction=1.0)
                    del active_positions[sym]
                    return

        # 3. Breakeven ratchet check (if configured)
        if be_mult is not None and not pos.get('be_active', False) and risk_dist > 0:
            if (side == 'LONG' and h_price >= entry_price + (risk_dist * be_mult)) or \
               (side == 'SHORT' and l_price <= entry_price - (risk_dist * be_mult)):
                pos['be_active'] = True

        if pos.get('be_active', False):
            be_sl = entry_price * 1.0005 if side == 'LONG' else entry_price * 0.9995
            if side == 'LONG' and l_price <= be_sl:
                ex_p = min(o_price, be_sl) * (1.0 - normal_slippage)
                process_exit(pos, row, ts, ex_p, 'Breakeven Ratchet Stop', normal_slippage, exit_fraction=1.0)
                del active_positions[sym]
                return
            elif side == 'SHORT' and h_price >= be_sl:
                ex_p = max(o_price, be_sl) * (1.0 + normal_slippage)
                process_exit(pos, row, ts, ex_p, 'Breakeven Ratchet Stop', normal_slippage, exit_fraction=1.0)
                del active_positions[sym]
                return

        # 3b. Trailing Take Profit (Peak Callback)
        if trailing_tp_trigger is not None and trailing_tp_pullback is not None:
            trail_armed = (side == 'LONG' and pos['peak_price'] >= entry_price * (1.0 + trailing_tp_trigger)) or \
                          (side == 'SHORT' and pos['peak_price'] <= entry_price * (1.0 - trailing_tp_trigger))
            if trail_armed:
                trail_sl = pos['peak_price'] * (1.0 - trailing_tp_pullback) if side == 'LONG' else pos['peak_price'] * (1.0 + trailing_tp_pullback)
                if (side == 'LONG' and l_price <= trail_sl) or (side == 'SHORT' and h_price >= trail_sl):
                    ex_p = min(o_price, trail_sl) * (1.0 - normal_slippage) if side == 'LONG' else max(o_price, trail_sl) * (1.0 + normal_slippage)
                    process_exit(pos, row, ts, ex_p, f'Trailing TP Hit (+{trailing_tp_trigger*100:.1f}% trig / {trailing_tp_pullback*100:.2f}% cb)', normal_slippage, exit_fraction=1.0)
                    del active_positions[sym]
                    return

        # 4. Standard Dynamic Trailing Stop Exits
        trail_exit = False
        ex_price = None
        ex_reason = None

        if side == 'LONG':
            if l_price <= ltf_slow_val:
                trail_exit = True
                ex_price = min(o_price, ltf_slow_val) * (1.0 - normal_slippage)
                ex_reason = 'LTF ST_Slow Trailing Stop'
            elif htf_st != 1:
                trail_exit = True
                ex_price = c_price * (1.0 - normal_slippage)
                ex_reason = 'HTF Macro Invalidation (Chop/Reverse)'
            elif c_price < ltf_slow_val:
                trail_exit = True
                ex_price = c_price * (1.0 - normal_slippage)
                ex_reason = 'LTF Slow Supertrend Trailing Exit'
        else:
            if h_price >= ltf_slow_val:
                trail_exit = True
                ex_price = max(o_price, ltf_slow_val) * (1.0 + normal_slippage)
                ex_reason = 'LTF ST_Slow Trailing Stop'
            elif htf_st != -1:
                trail_exit = True
                ex_price = c_price * (1.0 + normal_slippage)
                ex_reason = 'HTF Macro Invalidation (Chop/Reverse)'
            elif c_price > ltf_slow_val:
                trail_exit = True
                ex_price = c_price * (1.0 + normal_slippage)
                ex_reason = 'LTF Slow Supertrend Trailing Exit'

        if trail_exit:
            suffix = " (Runner Leg 2)" if pos.get('tp1_hit', False) else ""
            process_exit(pos, row, ts, ex_price, f"{ex_reason}{suffix}", normal_slippage, exit_fraction=1.0)
            del active_positions[sym]

    for ts in all_timestamps:
        if ts < start_ms:
            continue
        if ts > end_ms and len(active_positions) == 0:
            break

        # Check IST session state
        in_session = True
        if session_filter and session_start_min is not None and session_end_min is not None:
            ts_ist_ms = ts + ist_offset_ms
            min_of_day_ist = (ts_ist_ms // 60000) % 1440
            if session_start_min <= session_end_min:
                in_session = (session_start_min <= min_of_day_ist <= session_end_min)
            else:
                in_session = (min_of_day_ist >= session_start_min or min_of_day_ist <= session_end_min)

        # Track session transitions & trailing max drawdown
        if not was_in_session and in_session:
            session_peak_balance = current_balance
            session_cb_tripped = False
        was_in_session = in_session

        if in_session:
            session_peak_balance = max(session_peak_balance, current_balance)
            if session_max_dd is not None and current_balance < session_peak_balance * (1.0 - session_max_dd):
                session_cb_tripped = True

        # Optional: Force close active positions at session end (EOD flat)
        if session_close_eod and not in_session and len(active_positions) > 0:
            for active_sym in list(active_positions.keys()):
                sym_dict = symbol_records.get(active_sym)
                if sym_dict is not None and ts in sym_dict:
                    row = sym_dict[ts]
                    c_price = float(row['close'])
                    active_positions[active_sym]['bars_held'] += 1
                    exit_price = c_price * (1.0 - normal_slippage) if active_positions[active_sym]['direction'] == 'LONG' else c_price * (1.0 + normal_slippage)
                    process_exit(active_positions[active_sym], row, ts, exit_price, 'Session Close (EOD Flat)', normal_slippage, exit_fraction=1.0)
                    del active_positions[active_sym]

        # Outside session: Cancel resting pending limit orders so no orders fill off-hours
        if not in_session and len(pending_orders) > 0:
            for sym in list(pending_orders.keys()):
                del pending_orders[sym]
                order_stats['orders_cancelled'] += 1

        # --------------------------------------------------------------------
        # 1. EVALUATE EXITS ON ACTIVE POSITIONS
        # --------------------------------------------------------------------
        for active_sym in list(active_positions.keys()):
            sym_dict = symbol_records.get(active_sym)
            if sym_dict is not None and ts in sym_dict:
                row = sym_dict[ts]
                check_and_exit_position(active_sym, row, ts)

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
        # 3. PENDING LIMIT ORDERS: FILL CHECK & CANCELLATION
        # --------------------------------------------------------------------
        for sym in list(pending_orders.keys()):
            if not in_session:
                del pending_orders[sym]
                order_stats['orders_cancelled'] += 1
                continue

            order = pending_orders[sym]
            sym_dict = symbol_records.get(sym)
            if sym_dict is None or ts not in sym_dict:
                del pending_orders[sym]
                order_stats['orders_cancelled'] += 1
                continue

            row = sym_dict[ts]
            o_price = float(row['open'])
            h_price = float(row['high'])
            l_price = float(row['low'])
            c_price = float(row['close'])
            limit_price = order['limit_price']
            side = order['direction']

            # Check if HTF or LTF direction broke -> CANCEL
            htf_st = int(row['htf_state'])
            fast_dir = int(row['ltf_st_fast_dir'])
            slow_dir = int(row['ltf_st_slow_dir'])

            is_valid_trend = (side == 'LONG' and htf_st == 1 and fast_dir == 1 and slow_dir == 1) or \
                             (side == 'SHORT' and htf_st == -1 and fast_dir == -1 and slow_dir == -1)

            if not is_valid_trend or sym not in current_candidates:
                del pending_orders[sym]
                order_stats['orders_cancelled'] += 1
                continue

            # Check Fill
            filled = False
            fill_price = None

            if side == 'LONG':
                if l_price <= limit_price:
                    fill_price = limit_price
                    filled = True
            else:
                if h_price >= limit_price:
                    fill_price = limit_price
                    filled = True

            if filled:
                order_stats['orders_filled'] += 1
                st_slow_val = float(row['ltf_st_slow'])
                risk_dist = abs(fill_price - st_slow_val)
                margin_locked = order['margin_locked']
                order_notional = order['order_notional']
                qty = order_notional / fill_price if fill_price > 0 else 0.0
                cat_sl = None
                if catastrophic_sl_pct is not None and catastrophic_sl_pct > 0:
                    cat_sl = fill_price * (1.0 - catastrophic_sl_pct) if side == 'LONG' else fill_price * (1.0 + catastrophic_sl_pct)

                tp1_price = fill_price * (1.0 + tp1_pct) if side == 'LONG' else fill_price * (1.0 - tp1_pct)
                tp2_price = fill_price * (1.0 + tp2_pct) if side == 'LONG' else fill_price * (1.0 - tp2_pct)
                tp_price = None
                if tp_mult is not None and risk_dist > 0:
                    tp_price = fill_price + (risk_dist * tp_mult) if side == 'LONG' else fill_price - (risk_dist * tp_mult)
                elif tp_pct is not None and tp_pct > 0:
                    tp_price = fill_price * (1.0 + tp_pct) if side == 'LONG' else fill_price * (1.0 - tp_pct)

                active_positions[sym] = {
                    'symbol': sym,
                    'direction': side,
                    'discovery_time': order['discovery_time'],
                    'entry_price': fill_price,
                    'entry_time': ts,
                    'margin_locked': margin_locked,
                    'order_notional': order_notional,
                    'qty': qty,
                    'st_slow_val': st_slow_val,
                    'catastrophic_sl': cat_sl,
                    'risk_dist': risk_dist,
                    'tp1_price': tp1_price,
                    'tp2_price': tp2_price,
                    'tp_price': tp_price,
                    'tp1_hit': False,
                    'be_active': False,
                    'peak_price': fill_price,
                    'bars_held': 0
                }
                del pending_orders[sym]

        # --------------------------------------------------------------------
        # 4. DYNAMIC LIMIT ORDER PLACEMENT & MINUTE-BY-MINUTE RESYNC
        # --------------------------------------------------------------------
        if (start_ms <= ts <= end_ms) and in_session:
            if session_cb_tripped:
                if len(pending_orders) > 0:
                    for sym in list(pending_orders.keys()):
                        del pending_orders[sym]
                        order_stats['orders_cancelled'] += 1
                continue

            effective_floor = max(circuit_breaker, min_margin)
            if current_balance < effective_floor:
                circuit_breaker_tripped = True
                break

            total_committed = len(active_positions) + len(pending_orders)

            for target_sym in current_candidates:
                if total_committed >= max_concurrent_trades:
                    break

                if target_sym in active_positions:
                    continue

                # Cooldown guard: Asymmetric cooldown (loss_cooldown_bars after a loss vs cooldown_bars after a win)
                if target_sym in last_exit_ts:
                    is_loss = last_exit_is_loss.get(target_sym, False)
                    effective_cd = loss_cooldown_bars if (is_loss and loss_cooldown_bars is not None) else cooldown_bars
                    if effective_cd > 0:
                        bars_since = (ts - last_exit_ts[target_sym]) // bar_ms
                        if bars_since < effective_cd:
                            continue

                sym_dict = symbol_records.get(target_sym)
                if sym_dict is None or ts not in sym_dict:
                    continue

                row = sym_dict[ts]
                long_ready = bool(row['long_ready'])
                short_ready = bool(row['short_ready'])
                st_fast_val = float(row['ltf_st_fast'])
                st_slow_val = float(row['ltf_st_slow'])

                desired_side = None
                if direction in ['both', 'long'] and long_ready:
                    desired_side = 'LONG'
                elif direction in ['both', 'short'] and short_ready:
                    desired_side = 'SHORT'

                if desired_side is None:
                    if target_sym in pending_orders:
                        del pending_orders[target_sym]
                        order_stats['orders_cancelled'] += 1
                    continue

                # Stop loss distance guard: Filter out pullbacks where distance to ST_Slow is too tight
                dist_pct = (abs(st_fast_val - st_slow_val) / st_fast_val) * 100.0
                if dist_pct < min_sl_dist_pct:
                    if target_sym in pending_orders:
                        del pending_orders[target_sym]
                        order_stats['orders_cancelled'] += 1
                    continue

                # Place or Resync Limit Order at updated LTF ST_Fast price
                base_capital = current_balance if compound else initial_equity
                ideal_margin = base_capital * margin_pct
                margin_locked = min(max(min_margin, ideal_margin), current_balance * 0.90)
                order_notional = min(margin_locked * leverage, max_notional)
                margin_locked = order_notional / leverage if leverage > 0 else margin_locked
                if order_notional < min_notional:
                    continue

                if target_sym in pending_orders:
                    # Minute-by-minute resync on existing pending order
                    pending_orders[target_sym]['limit_price'] = st_fast_val
                    pending_orders[target_sym]['margin_locked'] = margin_locked
                    pending_orders[target_sym]['order_notional'] = order_notional
                    order_stats['orders_resynced'] += 1
                else:
                    pending_orders[target_sym] = {
                        'symbol': target_sym,
                        'direction': desired_side,
                        'limit_price': st_fast_val,
                        'margin_locked': margin_locked,
                        'order_notional': order_notional,
                        'placed_time': ts,
                        'discovery_time': discovery_timestamps.get(target_sym, ts)
                    }
                    order_stats['orders_placed'] += 1

    # ------------------------------------------------------------------------
    # 5. CLOSE ANY REMAINING OPEN POSITIONS AT DATASET CONCLUSION
    # ------------------------------------------------------------------------
    for sym in list(active_positions.keys()):
        sym_dict = symbol_records.get(sym)
        if sym_dict is not None and len(sym_dict) > 0:
            last_ts = max(sym_dict.keys())
            last_row = sym_dict[last_ts]
            last_c = float(last_row['close'])
            active_positions[sym]['bars_held'] += 1
            exit_price = last_c * (1.0 - normal_slippage) if active_positions[sym]['direction'] == 'LONG' else last_c * (1.0 + normal_slippage)
            process_exit(active_positions[sym], last_row, last_ts, exit_price, 'Market Close (End of Data)', normal_slippage)
            del active_positions[sym]

    return executed_trades, current_balance, circuit_breaker_tripped, order_stats


# ============================================================================
#  6. PERFORMANCE METRICS ENGINE
# ============================================================================
def calculate_scalping_metrics(trades, initial_balance, ending_balance):
    total_trades = len(trades)
    wins = [t for t in trades if t['net_pnl'] > 0]
    losses = [t for t in trades if t['net_pnl'] <= 0]
    longs = [t for t in trades if t['direction'] == 'LONG']
    shorts = [t for t in trades if t['direction'] == 'SHORT']

    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    long_wr = (len([t for t in longs if t['net_pnl'] > 0]) / len(longs) * 100.0) if longs else 0.0
    short_wr = (len([t for t in shorts if t['net_pnl'] > 0]) / len(shorts) * 100.0) if shorts else 0.0

    gross_profit = sum(t['net_pnl'] for t in wins)
    gross_loss = abs(sum(t['net_pnl'] for t in losses))
    net_profit = ending_balance - initial_balance
    roi_pct = (net_profit / initial_balance) * 100.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    total_fees = sum(t['exchange_fees'] for t in trades)
    total_slip = sum(t['slippage_cost'] for t in trades)
    total_funding = sum(t['funding_drag'] for t in trades)
    total_fric = sum(t['total_friction'] for t in trades)

    avg_bars_held = np.mean([t['bars_held'] for t in trades]) if trades else 0.0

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
        'long_trades': len(longs),
        'short_trades': len(shorts),
        'win_rate': win_rate,
        'long_win_rate': long_wr,
        'short_win_rate': short_wr,
        'net_profit': net_profit,
        'roi_pct': roi_pct,
        'profit_factor': profit_factor,
        'max_dd_pct': max_dd_pct,
        'avg_bars_held': avg_bars_held,
        'ending_balance': ending_balance,
        'total_fees': total_fees,
        'total_slip': total_slip,
        'total_funding': total_funding,
        'total_friction': total_fric
    }


# ============================================================================
#  7. LOCAL PC LIVE TRADING ENGINE (Dual Supertrend 1m Pullback)
# ============================================================================
def send_discord_alert(webhook_url, title, description, color=0x00FF00, fields=None):
    if not webhook_url or not HAS_REQUESTS:
        return
    webhook_url = webhook_url.replace('discordapp.com', 'discord.com')
    payload = {
        "embeds": [{
            "title": title,
            "description": description,
            "color": color,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "footer": {"text": "Dual Supertrend 1m Scalper | Local PC Live Engine"},
            "fields": fields or []
        }]
    }
    try:
        requests.post(webhook_url, json=payload, timeout=5)
    except Exception as e:
        print(f"⚠️ Discord alert error: {e}")


def scan_top_gainers_live(min_turnover=3_000_000, top_n=3, proxy_url=None):
    """
    Fetches Bybit linear tickers filtered by the 5 strict Bybit quality tags:
    stTag != '1', isPreListing == False, status == 'Trading', deliveryTime == '0', LinearPerpetual.
    """
    verified_symbols = get_verified_linear_symbols(proxy_url=proxy_url)
    url = "https://api.bybit.com/v5/market/tickers?category=linear"
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None
    IGNORE_TAGS = {'ST', 'DELIST', 'DELISTING', 'PREMARKET', 'SETTLING'}

    try:
        resp = requests.get(url, headers=headers, proxies=proxies, timeout=10)
        data = resp.json()
        if data.get('retCode') != 0:
            return []
        tickers = data.get('result', {}).get('list', [])
        candidates = []
        for t in tickers:
            symbol = t.get('symbol', '')
            if verified_symbols is not None and symbol not in verified_symbols:
                continue
            if not symbol.endswith('USDT'):
                continue
            base_coin = symbol[:-4].upper()
            if any(tag in base_coin for tag in ['ST_', '_ST', 'DELIST']):
                continue
            if str(t.get('deliveryTime', '0')) != '0':
                continue
            try:
                turnover = float(t.get('turnover24h', 0.0))
                change_pct = float(t.get('price24hPcnt', 0.0)) * 100.0
                last_price = float(t.get('lastPrice', 0.0))
            except (ValueError, TypeError):
                continue
            if turnover < min_turnover:
                continue
            candidates.append({
                'symbol': f"{base_coin}/USDT:USDT",
                'raw_symbol': symbol,
                'change_pct': change_pct,
                'turnover': turnover,
                'last_price': last_price
            })
        candidates.sort(key=lambda x: x['change_pct'], reverse=True)
        return candidates[:top_n]
    except Exception as e:
        print(f"⚠️ Scanner fetch error: {e}")
        return []


class DualSupertrend1mLiveRunner:
    def __init__(self, paper_mode=False, is_demo=False, api_key=None, api_secret=None,
                 webhook_url=None, direction='both', margin_pct=0.15, leverage=10.0,
                 max_trades=3, min_turnover=3_000_000, top_n=3, min_sl_dist=0.70, cooldown_bars=15,
                 loss_cooldown_bars=60, catastrophic_sl=None, tp_pct=0.006, tp1_pct=0.006, tp2_pct=0.030,
                 tp_rr=0.75, split_tp=False, session_filter=True, session_start_ist='13:00',
                 session_end_ist='21:00', session_close_eod=True, max_notional=500.0, proxy_url=None):

        self.paper_mode = paper_mode
        if is_demo is None:
            self.is_demo = os.environ.get('BYBIT_DEMO', 'false').lower() in ('true', '1', 'yes')
        else:
            self.is_demo = is_demo
        self.direction = direction.lower()
        self.margin_pct = margin_pct
        self.leverage = leverage
        self.max_trades = max_trades
        self.min_turnover = min_turnover
        self.top_n = top_n
        self.min_sl_dist = min_sl_dist
        self.cooldown_bars = cooldown_bars
        self.loss_cooldown_bars = loss_cooldown_bars
        self.catastrophic_sl = catastrophic_sl
        self.tp_pct = tp_pct
        self.tp1_pct = tp1_pct
        self.tp2_pct = tp2_pct
        self.tp_rr = tp_rr
        self.split_tp = split_tp
        self.session_filter = session_filter
        self.session_close_eod = session_close_eod
        self.max_notional = max_notional
        self.proxy_url = proxy_url

        try:
            s_p = session_start_ist.strip().split(':')
            e_p = session_end_ist.strip().split(':')
            self.session_start_min = int(s_p[0]) * 60 + int(s_p[1])
            self.session_end_min = int(e_p[0]) * 60 + int(e_p[1])
        except Exception:
            self.session_start_min = 600
            self.session_end_min = 1200

        self.api_key = api_key or os.environ.get('BYBIT_API_KEY')
        self.api_secret = api_secret or os.environ.get('BYBIT_API_SECRET')
        self.webhook_url = webhook_url or os.environ.get('DISCORD_WEBHOOK_URL')

        if not (self.api_key and self.api_secret) and not self.paper_mode:
            print("⚠️ No Bybit API credentials found. Defaulting to Paper Simulation mode.")
            self.paper_mode = True

        self.exchange = None
        self.public_exchange = None
        if HAS_CCXT:
            try:
                pub_cfg = {'options': {'defaultType': 'future'}, 'enableRateLimit': True}
                if proxy_url:
                    pub_cfg['proxies'] = {'http': proxy_url, 'https': proxy_url}
                self.public_exchange = ccxt.bybit(pub_cfg)
            except Exception as e:
                print(f"⚠️ Public market client warning: {e}")

        if not self.paper_mode and HAS_CCXT:
            cfg = {
                'apiKey': self.api_key,
                'secret': self.api_secret,
                'enableRateLimit': True,
                'timeout': 15000,
                'options': {
                    'defaultType': 'future',
                    'adjustForTimeDifference': True,
                    'recvWindow': 10000
                }
            }
            if proxy_url:
                cfg['proxies'] = {'http': proxy_url, 'https': proxy_url}
            self.exchange = ccxt.bybit(cfg)
            if self.is_demo:
                self.exchange.enable_demo_trading(True)
            try:
                self.exchange.load_markets()
            except Exception as e:
                print(f"⚠️ Market loading warning: {e}")

        self.account_balance = float(os.environ.get('INITIAL_BALANCE', 10.0))
        self.active_positions = {}
        self.pending_orders = {}
        self.last_exit_ts = {}
        self.last_exit_is_loss = {}
        self.trade_history = []
        self.is_running = True
        self.candidates = []
        self.last_scan_time = 0

        self.log_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trade_logs', 'dual_supertrend_1m_live_trades.csv')
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)

        self.sync_balance()
        self.recover_positions()

        signal.signal(signal.SIGINT, self.handle_shutdown)
        signal.signal(signal.SIGTERM, self.handle_shutdown)

    def sync_balance(self):
        if self.paper_mode or not self.exchange:
            return
        try:
            bal = self.exchange.fetch_balance()
            if 'USDT' in bal:
                free_b = float(bal['USDT'].get('free') or 0.0)
                total_b = float(bal['USDT'].get('total') or free_b)
                if total_b > 0:
                    self.account_balance = total_b
                elif free_b > 0:
                    self.account_balance = free_b
        except Exception as e:
            print(f"⚠️ Balance fetch error: {e}")

    def sync_exchange_positions(self):
        """
        Continuously synchronizes active positions with actual Bybit exchange state:
        1. Detects positions closed externally (e.g. Bybit catastrophic SL / liquidation / user close).
        2. Adopts any open exchange position into self.active_positions.
        3. Keeps contracts quantity and notional value strictly in sync with the exchange.
        4. Cancels lingering pending orders for symbols that already have open positions.
        """
        if self.paper_mode or not self.exchange:
            return

        try:
            positions = self.exchange.fetch_positions(params={'category': 'linear'})
            open_pos_map = {}
            for p in positions:
                contracts = float(p.get('contracts') or 0.0)
                if contracts > 0:
                    open_pos_map[p['symbol']] = p

            # 1. Detect closed positions (in self.active_positions but no longer on exchange)
            for sym in list(self.active_positions.keys()):
                if sym not in open_pos_map:
                    pos = self.active_positions[sym]
                    print(f"\n⚡ [Exchange Notice] Position [{sym}] no longer active on Bybit. Processing exit...")
                    exit_price = pos['entry_price']
                    real_closed_pnl = None
                    try:
                        raw_sym = sym.replace('/USDT:USDT', 'USDT').replace('/', '').replace(':USDT', '')
                        res = self.exchange.private_get_v5_position_closed_pnl({
                            'category': 'linear',
                            'symbol': raw_sym,
                            'limit': 1
                        })
                        items = res.get('result', {}).get('list', [])
                        if items:
                            last_item = items[0]
                            exit_price = float(last_item.get('avgExitPrice') or exit_price)
                            real_closed_pnl = float(last_item.get('closedPnl') or 0.0)
                    except Exception:
                        pass

                    if real_closed_pnl is None:
                        try:
                            tk = self.exchange.fetch_ticker(sym)
                            exit_price = float(tk['last'])
                        except Exception:
                            pass

                    self.cancel_exchange_tp_orders(sym)

                    side = pos['direction']
                    qty = pos['qty']
                    notional = pos['order_notional']

                    # Identify exit reason based on exit price vs targets
                    friction_rate = 0.00075  # Default taker fee for stop loss
                    if pos.get('tp1_hit', False):
                        tp2_target = pos.get('tp2_price', pos['entry_price'] * (1.0 + self.tp2_pct) if side == 'LONG' else pos['entry_price'] * (1.0 - self.tp2_pct))
                        if (side == 'LONG' and exit_price >= tp2_target * 0.998) or (side == 'SHORT' and exit_price <= tp2_target * 1.002):
                            exit_reason = f'TP2 Final Hit (+{self.tp2_pct*100:.1f}% / Remaining 50%) [Exchange Limit]'
                            exit_price = tp2_target
                            friction_rate = 0.0002
                        else:
                            exit_reason = 'LTF ST_Slow Trailing Stop (Runner Leg 2) [Exchange SL]'
                    else:
                        if self.split_tp:
                            target_tp = pos.get('tp1_price', pos['entry_price'] * (1.0 + self.tp1_pct) if side == 'LONG' else pos['entry_price'] * (1.0 - self.tp1_pct))
                            target_label = f'TP1 Partial Hit (+{self.tp1_pct*100:.1f}%) [Exchange Limit]'
                        else:
                            target_tp = pos.get('tp_price', pos['entry_price'] * (1.0 + self.tp_pct) if side == 'LONG' else pos['entry_price'] * (1.0 - self.tp_pct))
                            target_label = f'Take Profit Hit (+{self.tp_pct*100:.1f}%) [Exchange Limit]'

                        if (side == 'LONG' and exit_price >= target_tp * 0.998) or (side == 'SHORT' and exit_price <= target_tp * 1.002):
                            exit_reason = target_label
                            exit_price = target_tp
                            friction_rate = 0.0002
                        else:
                            exit_reason = 'LTF ST_Slow Trailing Stop [Exchange SL]'

                    if real_closed_pnl is not None:
                        net_pnl = real_closed_pnl
                    else:
                        gross_pnl = (exit_price - pos['entry_price']) * qty if side == 'LONG' else (pos['entry_price'] - exit_price) * qty
                        friction = notional * friction_rate
                        net_pnl = gross_pnl - friction
                    return_pct = (net_pnl / notional) * 100.0 if notional > 0 else 0.0

                    self.account_balance += net_pnl
                    self.last_exit_ts[sym] = time.time()
                    self.last_exit_is_loss[sym] = (net_pnl < 0)
                    now_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
                    now_ist_str = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime('%Y-%m-%d %H:%M:%S')

                    print(f"\n🎉 [{now_str} UTC / {now_ist_str} IST] EXCHANGE EXIT EXECUTED [{sym}]")
                    print(f"   Closed {side} @ ${exit_price:.6g} | Net PnL: ${net_pnl:+.4f} ({return_pct:+.2f}%) | Reason: {exit_reason}")
                    print(f"   Current Equity: ${self.account_balance:.4f} USDT\n")

                    send_discord_alert(
                        webhook_url=self.webhook_url,
                        title=f"{'🎯' if net_pnl >= 0 else '🛑'} EXCHANGE EXIT EXECUTED — {sym}",
                        description=f"Bybit executed exit for **{side}** position.\n• Reason: **{exit_reason}**\n• Exit Price: **${exit_price:.6g}**\n• Net PnL: **${net_pnl:+.4f} ({return_pct:+.2f}%)**\n• Current Equity: **${self.account_balance:.4f} USDT**",
                        color=0x00FF00 if net_pnl >= 0 else 0xFF0000,
                        fields=[
                            {"name": "Symbol", "value": sym, "inline": True},
                            {"name": "Direction", "value": side, "inline": True},
                            {"name": "Exit Price", "value": f"${exit_price:.6g}", "inline": True},
                            {"name": "Net PnL", "value": f"${net_pnl:+.4f} ({return_pct:+.2f}%)", "inline": True},
                            {"name": "Exit Reason", "value": exit_reason, "inline": False},
                            {"name": "Current Equity", "value": f"${self.account_balance:.4f} USDT", "inline": False}
                        ]
                    )

                    trade_record = {
                        'timestamp_utc': now_str,
                        'timestamp_ist': now_ist_str,
                        'symbol': sym,
                        'direction': side,
                        'entry_price': pos['entry_price'],
                        'exit_price': exit_price,
                        'qty': qty,
                        'order_notional': notional,
                        'margin_locked': pos['margin_locked'],
                        'net_pnl': net_pnl,
                        'return_pct': return_pct,
                        'ending_balance': self.account_balance,
                        'exit_reason': exit_reason,
                        'bars_held': pos['bars_held']
                    }
                    self.trade_history.append(trade_record)
                    try:
                        df_rec = pd.DataFrame([trade_record])
                        write_hdr = not os.path.exists(self.log_file) or os.path.getsize(self.log_file) == 0
                        df_rec.to_csv(self.log_file, mode='a', header=write_hdr, index=False)
                    except Exception as e_w:
                        print(f"⚠️ Log write error: {e_w}")

                    del self.active_positions[sym]
                    self.sync_balance()

            # 2. Adopt new or update existing positions from exchange
            for sym, pos_data in open_pos_map.items():
                qty = float(pos_data.get('contracts') or 0.0)
                raw_side = (pos_data.get('side') or pos_data.get('info', {}).get('side', '')).lower()
                side = 'LONG' if raw_side in ('buy', 'long') else 'SHORT'
                entry_p = float(pos_data.get('entryPrice') or 0.0)
                notional = qty * entry_p
                margin_locked = notional / self.leverage if self.leverage > 0 else notional

                # Cancel any pending order for this symbol if position is already open!
                if sym in self.pending_orders:
                    del self.pending_orders[sym]

                if sym not in self.active_positions:
                    ind = self.fetch_and_compute_symbol(sym)
                    if ind is not None:
                        st_slow = ind['st_slow']
                    else:
                        st_slow = entry_p * 0.98 if side == 'LONG' else entry_p * 1.02

                    sl_p = float(pos_data.get('stopLoss') or st_slow)

                    tp1_p = entry_p * (1.0 + self.tp1_pct) if side == 'LONG' else entry_p * (1.0 - self.tp1_pct)
                    tp2_p = entry_p * (1.0 + self.tp2_pct) if side == 'LONG' else entry_p * (1.0 - self.tp2_pct)
                    tp_p = entry_p * (1.0 + self.tp_pct) if side == 'LONG' else entry_p * (1.0 - self.tp_pct)

                    self.active_positions[sym] = {
                        'symbol': sym,
                        'direction': side,
                        'entry_price': entry_p,
                        'sl_price': sl_p,
                        'st_slow': st_slow,
                        'tp1_price': tp1_p,
                        'tp2_price': tp2_p,
                        'tp_price': tp_p,
                        'tp1_hit': False,
                        'qty': qty,
                        'order_notional': notional,
                        'margin_locked': margin_locked,
                        'entry_time': time.time(),
                        'bars_held': 0
                    }
                    print(f"   🔄 Synchronized active position from exchange: {sym} [{side}] (Size: ${notional:.2f})")
                    self.place_exchange_take_profit_orders(sym)
                else:
                    old_qty = self.active_positions[sym]['qty']
                    # Detect if Bybit executed exchange-side TP1 (position quantity halved)
                    if qty <= old_qty * 0.65 and not self.active_positions[sym].get('tp1_hit', False):
                        closed_qty = old_qty - qty
                        p_notional = self.active_positions[sym]['order_notional'] * (closed_qty / old_qty)
                        p_margin = self.active_positions[sym]['margin_locked'] * (closed_qty / old_qty)
                        tp1_exit_p = self.active_positions[sym].get('tp1_price', entry_p * (1.0 + self.tp1_pct) if side == 'LONG' else entry_p * (1.0 - self.tp1_pct))

                        gross_pnl = (tp1_exit_p - entry_p) * closed_qty if side == 'LONG' else (entry_p - tp1_exit_p) * closed_qty
                        friction = p_notional * 0.0002  # Maker limit fee: 0.02%
                        net_pnl = gross_pnl - friction
                        ret_pct = (net_pnl / p_notional) * 100.0 if p_notional > 0 else 0.0

                        self.account_balance += net_pnl
                        self.active_positions[sym]['tp1_hit'] = True
                        self.active_positions[sym]['tp1_order_id'] = None

                        now_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
                        now_ist_str = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime('%Y-%m-%d %H:%M:%S')

                        print(f"\n🎉 [{now_str} UTC / {now_ist_str} IST] EXCHANGE TP1 EXECUTED [{sym}]")
                        print(f"   Banked 50% @ ${tp1_exit_p:.4f} (+{self.tp1_pct*100:.1f}%) | Net PnL: ${net_pnl:+.4f} ({ret_pct:+.2f}%)")
                        print(f"   Runner Leg 2 active with TP2 (+{self.tp2_pct*100:.1f}%) resting on Bybit | Equity: ${self.account_balance:.4f}\n")

                        send_discord_alert(
                            webhook_url=self.webhook_url,
                            title=f"🎯 EXCHANGE TP1 EXECUTED — {sym}",
                            description=f"Bybit filled 50% TP1 Limit Order at **${tp1_exit_p:.4f}** (+{self.tp1_pct*100:.1f}%). Runner Leg 2 active with TP2 (+{self.tp2_pct*100:.1f}%) on exchange.",
                            color=0x00FF00,
                            fields=[
                                {"name": "Symbol", "value": sym, "inline": True},
                                {"name": "Exit Price", "value": f"${tp1_exit_p:.4f}", "inline": True},
                                {"name": "Net PnL", "value": f"${net_pnl:+.4f} ({ret_pct:+.2f}%)", "inline": True},
                                {"name": "Current Equity", "value": f"${self.account_balance:.4f} USDT", "inline": False}
                            ]
                        )

                        trade_record = {
                            'timestamp_utc': now_str,
                            'timestamp_ist': now_ist_str,
                            'symbol': sym,
                            'direction': side,
                            'entry_price': entry_p,
                            'exit_price': tp1_exit_p,
                            'qty': closed_qty,
                            'order_notional': p_notional,
                            'margin_locked': p_margin,
                            'net_pnl': net_pnl,
                            'return_pct': ret_pct,
                            'ending_balance': self.account_balance,
                            'exit_reason': f'TP1 Partial Hit (+{self.tp1_pct*100:.1f}% / 50% Size) [Exchange Limit]',
                            'fraction': 0.50,
                            'bars_held': self.active_positions[sym]['bars_held']
                        }
                        self.trade_history.append(trade_record)
                        try:
                            df_rec = pd.DataFrame([trade_record])
                            write_hdr = not os.path.exists(self.log_file) or os.path.getsize(self.log_file) == 0
                            df_rec.to_csv(self.log_file, mode='a', header=write_hdr, index=False)
                        except Exception as e_w:
                            print(f"⚠️ Log write error: {e_w}")

                    # Update quantity and notional if changed, preserving tp1_hit state!
                    self.active_positions[sym]['qty'] = qty
                    self.active_positions[sym]['order_notional'] = notional
                    self.active_positions[sym]['margin_locked'] = margin_locked

                    # If TP order has not been placed on exchange yet (e.g. cache lag during initial limit fill), retry now:
                    if not self.paper_mode and self.exchange:
                        if self.split_tp:
                            if not self.active_positions[sym].get('tp1_order_id') or (self.active_positions[sym].get('tp1_hit', False) and not self.active_positions[sym].get('tp2_order_id')):
                                self.place_exchange_take_profit_orders(sym)
                        else:
                            if not self.active_positions[sym].get('tp_order_id'):
                                self.place_exchange_take_profit_orders(sym)

        except Exception as e:
            print(f"⚠️ Exchange position sync error: {e}")

    def recover_positions(self):
        if self.paper_mode or not self.exchange:
            return
        mode_label = "BYBIT DEMO API" if self.is_demo else "BYBIT LIVE MAINNET"
        print("=" * 95)
        print(f" 🔍 INITIAL LIVE EXCHANGE SCAN — {mode_label} ".center(95))
        print("=" * 95)
        print("   Checking for existing open positions on exchange...")

        try:
            positions = self.exchange.fetch_positions(params={'category': 'linear'})
            open_positions = [p for p in positions if float(p.get('contracts') or 0.0) > 0]
            active_symbols = {p['symbol'] for p in open_positions}

            # 1. Clean up lingering open limit orders from previous runs (e.g. unfilled entry orders)
            # Do NOT cancel reduceOnly TP orders belonging to currently active positions
            try:
                open_orders = self.exchange.fetch_open_orders(params={'category': 'linear'})
                if open_orders:
                    cancelled_count = 0
                    for o in open_orders:
                        o_id = o['id']
                        o_sym = o['symbol']
                        is_reduce = o.get('reduceOnly', False) or o.get('info', {}).get('reduceOnly', False)
                        # Cancel if symbol has no active position, or if it is an entry order (not reduceOnly)
                        if o_sym not in active_symbols or not is_reduce:
                            try:
                                self.exchange.cancel_order(o_id, o_sym, params={'category': 'linear'})
                                print(f"      - Cancelled lingering order {o_id} for {o_sym}")
                                cancelled_count += 1
                            except Exception as e_c:
                                print(f"      ⚠️ Failed to cancel order {o_id}: {e_c}")
                    if cancelled_count > 0:
                        print(f"   🧹 Cleaned up {cancelled_count} lingering open limit order(s) on exchange.\n")
                    else:
                        print("   ✅ Exchange order book clean (no orphan orders).\n")
            except Exception as e_o:
                print(f"   ⚠️ Open order check note: {e_o}")

            # 2. Adopt active positions and establish exchange TP orders
            if not open_positions:
                print(f"   ✅ No active positions found on {mode_label}. All {self.max_trades} slots open for new entries.\n")
            else:
                print(f"   🚨 DETECTED {len(open_positions)} ACTIVE POSITION(S) ON EXCHANGE:")
                for pos in open_positions:
                    qty = float(pos.get('contracts') or 0.0)
                    sym = pos['symbol']
                    raw_side = (pos.get('side') or pos.get('info', {}).get('side', '')).lower()
                    side = 'LONG' if raw_side in ('buy', 'long') else 'SHORT'
                    entry_p = float(pos.get('entryPrice') or 0.0)
                    mark_p = float(pos.get('markPrice') or entry_p)
                    unrealized_pnl = float(pos.get('unrealizedPnl') or 0.0)
                    notional = qty * entry_p
                    margin_locked = notional / self.leverage if self.leverage > 0 else notional

                    # Fetch current 1m and 5m indicators to establish trailing stops immediately
                    ind = self.fetch_and_compute_symbol(sym)
                    if ind is not None:
                        st_slow = ind['st_slow']
                        htf_st = ind['htf_state']
                    else:
                        st_slow = entry_p * 0.98 if side == 'LONG' else entry_p * 1.02
                        htf_st = 1 if side == 'LONG' else -1

                    sl_p = float(pos.get('stopLoss') or st_slow)

                    tp1_p = entry_p * (1.0 + self.tp1_pct) if side == 'LONG' else entry_p * (1.0 - self.tp1_pct)
                    tp2_p = entry_p * (1.0 + self.tp2_pct) if side == 'LONG' else entry_p * (1.0 - self.tp2_pct)
                    tp_p = entry_p * (1.0 + self.tp_pct) if side == 'LONG' else entry_p * (1.0 - self.tp_pct)

                    self.active_positions[sym] = {
                        'symbol': sym,
                        'direction': side,
                        'entry_price': entry_p,
                        'sl_price': sl_p,
                        'st_slow': st_slow,
                        'tp1_price': tp1_p,
                        'tp2_price': tp2_p,
                        'tp_price': tp_p,
                        'tp1_hit': False,
                        'qty': qty,
                        'order_notional': notional,
                        'margin_locked': margin_locked,
                        'entry_time': time.time(),
                        'bars_held': 0
                    }
                    self.place_exchange_take_profit_orders(sym)

                    htf_tag = "BULLISH" if htf_st == 1 else ("BEARISH" if htf_st == -1 else "NEUTRAL/CHOP")
                    print(f"   • {sym} [{side}]: {qty} contracts @ ${entry_p:.4f} (Mark: ${mark_p:.4f} | UnrPnL: ${unrealized_pnl:+.2f})")
                    print(f"     -> Trailing Stop (Slow ST): ${st_slow:.4f} | SL on Exchange: ${sl_p:.4f} | HTF 5m: {htf_tag}")
                    print(f"     -> Status: ADOPTED for active Dual Supertrend exit management.")

                    send_discord_alert(
                        webhook_url=self.webhook_url,
                        title=f"🔄 ADOPTED ACTIVE POSITION — {sym}",
                        description=f"Adopted existing **{side}** position from {mode_label} for active management.",
                        color=0x00A0FF,
                        fields=[
                            {"name": "Symbol", "value": sym, "inline": True},
                            {"name": "Direction", "value": side, "inline": True},
                            {"name": "Entry Price", "value": f"${entry_p:.4f}", "inline": True},
                            {"name": "Size", "value": f"{qty} (${notional:.2f})", "inline": True},
                            {"name": "Trailing Stop", "value": f"${st_slow:.4f}", "inline": True},
                            {"name": "Stop Loss (Slow ST)", "value": f"${sl_p:.4f}", "inline": True}
                        ]
                    )

                slots_left = max(0, self.max_trades - len(self.active_positions))
                print(f"\n   📊 Active Slots Committed: {len(self.active_positions)}/{self.max_trades} ({slots_left} slots available for new signals)\n")

        except Exception as e:
            print(f"⚠️ Position recovery error: {e}")

    def fetch_and_compute_symbol(self, symbol):
        try:
            ex = self.exchange or self.public_exchange
            if not ex:
                return None
            ohlcv = ex.fetch_ohlcv(symbol, timeframe='1m', limit=200)
            if not ohlcv or len(ohlcv) < 60:
                return None

            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            now_ms = int(time.time() * 1000)

            # Robust closed candle detection: 1m candle starting at ts closes at ts + 60,000 ms
            closed_mask = (df['timestamp'] + 60_000) <= now_ms
            if not closed_mask.any():
                # Fallback to all but the very last candle
                last_closed_idx = max(0, len(df) - 2)
            else:
                last_closed_idx = np.where(closed_mask)[0][-1]

            h = df['high'].values.astype(float)
            l = df['low'].values.astype(float)
            c = df['close'].values.astype(float)

            fast_val_1m, fast_dir_1m = compute_supertrend(h, l, c, period=21, multiplier=1.0)
            slow_val_1m, slow_dir_1m = compute_supertrend(h, l, c, period=14, multiplier=2.0)

            # 5m Multi-Timeframe Supertrend
            df['ts_5m'] = (df['timestamp'] // 300000) * 300000
            closed_5m_groups = [
                (ts_g, g) for ts_g, g in df.groupby('ts_5m')
                if ts_g + 300_000 <= now_ms
            ]
            if len(closed_5m_groups) < 20:
                grps = list(df.groupby('ts_5m'))
                if len(grps) < 25:
                    return None
                closed_5m_groups = grps[:-1]

            bars_5m = []
            for ts_g, g in closed_5m_groups:
                bars_5m.append({
                    'timestamp': ts_g,
                    'open': g['open'].iloc[0],
                    'high': g['high'].max(),
                    'low': g['low'].min(),
                    'close': g['close'].iloc[-1],
                    'volume': g['volume'].sum()
                })
            df5 = pd.DataFrame(bars_5m)
            h5 = df5['high'].values.astype(float)
            l5 = df5['low'].values.astype(float)
            c5 = df5['close'].values.astype(float)

            fast_val_5m, _ = compute_supertrend(h5, l5, c5, period=21, multiplier=1.0)
            slow_val_5m, _ = compute_supertrend(h5, l5, c5, period=14, multiplier=2.0)

            c5_last = c5[-1]
            fast5_last = fast_val_5m[-1]
            slow5_last = slow_val_5m[-1]

            if c5_last > fast5_last and c5_last > slow5_last:
                htf_state = 1
            elif c5_last < fast5_last and c5_last < slow5_last:
                htf_state = -1
            else:
                htf_state = 0

            c1_closed = float(c[last_closed_idx])
            fast1_closed = float(fast_val_1m[last_closed_idx])
            slow1_closed = float(slow_val_1m[last_closed_idx])
            fast1_dir = int(fast_dir_1m[last_closed_idx])
            slow1_dir = int(slow_dir_1m[last_closed_idx])

            # Current bar high/low for catastrophic intra-bar stop check
            cur_low = float(l[-1])
            cur_high = float(h[-1])

            return {
                'symbol': symbol,
                'htf_state': htf_state,
                'close': c1_closed,
                'st_fast': fast1_closed,
                'st_slow': slow1_closed,
                'st_fast_dir': fast1_dir,
                'st_slow_dir': slow1_dir,
                'cur_low': cur_low,
                'cur_high': cur_high,
                'long_ready': (htf_state == 1 and fast1_dir == 1 and slow1_dir == 1 and c1_closed > fast1_closed),
                'short_ready': (htf_state == -1 and fast1_dir == -1 and slow1_dir == -1 and c1_closed < fast1_closed)
            }
        except Exception:
            return None

    def fetch_batch_indicators(self, symbols):
        if not symbols:
            return {}
        results = {}
        with ThreadPoolExecutor(max_workers=min(8, len(symbols))) as executor:
            futures = {executor.submit(self.fetch_and_compute_symbol, sym): sym for sym in symbols}
            for fut in as_completed(futures):
                sym = futures[fut]
                try:
                    res = fut.result()
                    if res is not None:
                        results[sym] = res
                except Exception:
                    pass
        return results

    def get_effective_leverage(self, symbol):
        target_lev = float(self.leverage)
        if self.exchange and symbol in self.exchange.markets:
            limits = self.exchange.markets[symbol].get('limits', {})
            max_lev = limits.get('leverage', {}).get('max')
            if max_lev is not None and float(max_lev) > 0:
                target_lev = min(target_lev, float(max_lev))
        return max(1.0, target_lev)

    def set_leverage(self, symbol):
        if self.paper_mode or not self.exchange:
            return self.leverage
        eff_lev = self.get_effective_leverage(symbol)
        try:
            try:
                self.exchange.set_margin_mode('ISOLATED', symbol)
            except Exception:
                pass
            self.exchange.set_leverage(int(eff_lev), symbol)
        except Exception:
            pass
        return eff_lev

    def place_limit_pullback_order(self, symbol, side, limit_price, st_slow_val):
        # Strict slot and duplicate protection
        if symbol in self.active_positions or symbol in self.pending_orders:
            return None

        total_committed = len(self.active_positions) + len(self.pending_orders)
        if total_committed >= self.max_trades:
            return None

        # Sync fresh available collateral before order calculation
        if not self.paper_mode and self.exchange:
            self.sync_balance()

        eff_lev = self.get_effective_leverage(symbol)
        effective_margin_pct = min(self.margin_pct, 0.90) if self.margin_pct > 0.88 else self.margin_pct
        margin = max(0.50, self.account_balance * effective_margin_pct)
        notional = min(margin * eff_lev, self.max_notional) if self.max_notional is not None else (margin * eff_lev)
        margin = notional / eff_lev if eff_lev > 0 else margin
        if notional < 5.0:
            return None

        qty = notional / limit_price if limit_price > 0 else 0.0

        # Stop Loss is strictly ST_Slow (Slow Supertrend)
        if side == 'LONG':
            sl_price = st_slow_val if st_slow_val < limit_price else limit_price * 0.995
        else:
            sl_price = st_slow_val if st_slow_val > limit_price else limit_price * 1.005

        risk_dist = abs(limit_price - sl_price)
        tp1_price = limit_price * (1.0 + self.tp1_pct) if side == 'LONG' else limit_price * (1.0 - self.tp1_pct)
        tp2_price = limit_price * (1.0 + self.tp2_pct) if side == 'LONG' else limit_price * (1.0 - self.tp2_pct)
        if self.tp_rr is not None and risk_dist > 0:
            tp_price = limit_price + (risk_dist * self.tp_rr) if side == 'LONG' else limit_price - (risk_dist * self.tp_rr)
        else:
            tp_price = limit_price * (1.0 + self.tp_pct) if side == 'LONG' else limit_price * (1.0 - self.tp_pct)

        def fmt_p(p):
            if p is None: return "N/A"
            return f"${p:.6f}" if abs(p) < 0.01 else f"${p:.4f}"

        if self.paper_mode or not self.exchange:
            order_id = f"paper_ord_{int(time.time() * 1000)}"
            self.pending_orders[symbol] = {
                'id': order_id,
                'symbol': symbol,
                'direction': side,
                'limit_price': limit_price,
                'st_slow': st_slow_val,
                'sl_price': sl_price,
                'tp1_price': tp1_price,
                'tp2_price': tp2_price,
                'tp_price': tp_price,
                'tp1_hit': False,
                'margin': margin,
                'notional': notional,
                'qty': qty,
                'created_time': time.time()
            }
            tp_desc = f" | TP1(50%): {fmt_p(tp1_price)} (+{self.tp1_pct*100:.1f}%) | TP2(50%): {fmt_p(tp2_price)} (+{self.tp2_pct*100:.1f}%)" if self.split_tp else (f" | TP(1:{self.tp_rr:.1f} R:R): {fmt_p(tp_price)}" if self.tp_rr is not None else f" | TP(+{self.tp_pct*100:.1f}%): {fmt_p(tp_price)}")
            print(f"📝 [PAPER] Placed Limit {side} {symbol} @ {fmt_p(limit_price)} (Margin: ${margin:.2f} | SL (Slow ST): {fmt_p(sl_price)}{tp_desc})")
            return self.pending_orders[symbol]

        try:
            self.set_leverage(symbol)
            formatted_qty = float(self.exchange.amount_to_precision(symbol, qty))
            formatted_price = float(self.exchange.price_to_precision(symbol, limit_price))
            formatted_sl = float(self.exchange.price_to_precision(symbol, sl_price))
            formatted_tp = float(self.exchange.price_to_precision(symbol, tp_price))

            params = {
                'category': 'linear',
                'timeInForce': 'PostOnly',
                'stopLoss': formatted_sl,
                'takeProfit': formatted_tp
            }

            try:
                order = self.exchange.create_order(
                    symbol=symbol,
                    type='limit',
                    side='buy' if side == 'LONG' else 'sell',
                    amount=formatted_qty,
                    price=formatted_price,
                    params=params
                )
            except Exception as e:
                err_msg = str(e).lower()
                if 'postonly' in err_msg or 'post-only' in err_msg or '110012' in err_msg or 'taker' in err_msg:
                    print(f"   🛡️ [PostOnly Guard] {side} {symbol} limit @ ${formatted_price} would cross book as taker. Rejected to guarantee 0.02% maker fee.")
                    return None
                elif '110007' in err_msg or 'not enough' in err_msg:
                    # Dynamically retry with 88% size to leave room for exchange fees
                    try:
                        reduced_qty = float(self.exchange.amount_to_precision(symbol, formatted_qty * 0.88))
                        order = self.exchange.create_order(
                            symbol=symbol,
                            type='limit',
                            side='buy' if side == 'LONG' else 'sell',
                            amount=reduced_qty,
                            price=formatted_price,
                            params=params
                        )
                        formatted_qty = reduced_qty
                        notional = formatted_qty * formatted_price
                        margin = notional / eff_lev
                    except Exception as e_reb:
                        err_reb = str(e_reb).lower()
                        if 'postonly' in err_reb or 'post-only' in err_reb or '110012' in err_reb or 'taker' in err_reb:
                            print(f"   🛡️ [PostOnly Guard] {side} {symbol} limit @ ${formatted_price} would cross book as taker. Rejected to guarantee 0.02% maker fee.")
                            return None
                        raise e_reb
                elif 'stoploss' in err_msg or 'sl' in err_msg or 'takeprofit' in err_msg:
                    params_fallback = {
                        'category': 'linear',
                        'timeInForce': 'PostOnly'
                    }
                    try:
                        order = self.exchange.create_order(
                            symbol=symbol,
                            type='limit',
                            side='buy' if side == 'LONG' else 'sell',
                            amount=formatted_qty,
                            price=formatted_price,
                            params=params_fallback
                        )
                    except Exception as e2:
                        err_msg2 = str(e2).lower()
                        if 'postonly' in err_msg2 or 'post-only' in err_msg2 or '110012' in err_msg2 or 'taker' in err_msg2:
                            print(f"   🛡️ [PostOnly Guard] {side} {symbol} limit @ ${formatted_price} would cross book as taker. Rejected to guarantee 0.02% maker fee.")
                            return None
                        raise e2
                else:
                    raise e

            self.pending_orders[symbol] = {
                'id': order['id'],
                'symbol': symbol,
                'direction': side,
                'limit_price': formatted_price,
                'st_slow': st_slow_val,
                'sl_price': formatted_sl,
                'tp1_price': tp1_price,
                'tp2_price': tp2_price,
                'tp_price': formatted_tp,
                'tp1_hit': False,
                'margin': margin,
                'notional': notional,
                'qty': formatted_qty,
                'created_time': time.time()
            }

            now_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            tp_desc = f" | TP1(50%): {fmt_p(tp1_price)} (+{self.tp1_pct*100:.1f}%) | TP2(50%): {fmt_p(tp2_price)} (+{self.tp2_pct*100:.1f}%)" if self.split_tp else (f" | TP(1:{self.tp_rr:.1f} R:R): {fmt_p(formatted_tp)}" if self.tp_rr is not None else f" | TP(+{self.tp_pct*100:.1f}%): {fmt_p(formatted_tp)}")
            print(f"\n⚡ [{now_str} UTC] PLACED BYBIT LIMIT {side} [{symbol}]")
            print(f"   Price: {fmt_p(formatted_price)} | SL (Slow ST): {fmt_p(formatted_sl)}{tp_desc}")
            print(f"   Margin: ${margin:.2f} ({self.margin_pct*100:.0f}%) @ {self.leverage:.0f}x | Notional: ${notional:.2f}")

            tp_engine_desc = f"100% Full TP @ 1:{self.tp_rr:.1f} R:R (Attached on Order)" if self.tp_rr is not None else (f"100% Full TP @ +{self.tp_pct*100:.1f}% (Attached on Order)" if not self.split_tp else f"50% @ +{self.tp1_pct*100:.1f}%, 50% @ +{self.tp2_pct*100:.1f}%")

            send_discord_alert(
                webhook_url=self.webhook_url,
                title=f"📥 LIMIT ORDER PLACED — {symbol}",
                description=f"Placed **Limit {side}** on 1m ST_Fast support pullback.",
                color=0x00FFCC,
                fields=[
                    {"name": "Symbol", "value": symbol, "inline": True},
                    {"name": "Limit Price", "value": fmt_p(formatted_price), "inline": True},
                    {"name": "SL (Slow ST)", "value": fmt_p(formatted_sl), "inline": True},
                    {"name": "TP Engine", "value": tp_engine_desc, "inline": False},
                    {"name": "Margin", "value": f"${margin:.2f} ({self.margin_pct*100:.0f}%)", "inline": True},
                    {"name": "Leverage", "value": f"{self.leverage:.0f}x", "inline": True}
                ]
            )
            return self.pending_orders[symbol]

        except Exception as e:
            print(f"❌ Limit Order Failed ({symbol}): {e}")
            return None

    def resync_limit_order(self, symbol, new_price, st_slow_val):
        if symbol not in self.pending_orders:
            return
        order = self.pending_orders[symbol]
        old_price = order['limit_price']
        if abs(new_price - old_price) / old_price < 0.0003:
            return

        if self.paper_mode or not self.exchange:
            order['limit_price'] = new_price
            order['st_slow'] = st_slow_val
            return

        try:
            cancel_success = False
            try:
                self.exchange.cancel_order(order['id'], symbol, params={'category': 'linear'})
                cancel_success = True
            except Exception:
                # Check if order was already filled on Bybit
                try:
                    chk_ord = self.exchange.fetch_order(order['id'], symbol, params={'category': 'linear', 'acknowledged': True})
                    if chk_ord.get('status') == 'closed' or float(chk_ord.get('filled', 0)) > 0:
                        print(f"   ℹ️ Order for {symbol} filled during resync — skipping replacement.")
                        # Will be adopted into self.active_positions by check_pending_fills / sync_exchange_positions
                        return
                except Exception:
                    pass

            del self.pending_orders[symbol]

            # Only place replacement order if old order was cleanly cancelled, position is not already active,
            # and slot limit is respected
            if cancel_success and symbol not in self.active_positions:
                total_committed = len(self.active_positions) + len(self.pending_orders)
                if total_committed < self.max_trades:
                    self.place_limit_pullback_order(symbol, order['direction'], new_price, st_slow_val)
        except Exception as e:
            print(f"⚠️ Resync error ({symbol}): {e}")

    def cancel_pending_order(self, symbol):
        if symbol not in self.pending_orders:
            return
        order = self.pending_orders[symbol]
        if not self.paper_mode and self.exchange:
            try:
                self.exchange.cancel_order(order['id'], symbol, params={'category': 'linear'})
            except Exception:
                pass
        del self.pending_orders[symbol]

    def update_exchange_stop_loss(self, symbol, new_sl):
        """
        Dynamically updates the Stop Loss order on Bybit to trail behind price.
        Uses Bybit V5 private_post_v5_position_trading_stop.
        """
        if self.paper_mode or not self.exchange:
            return
        try:
            formatted_sl = str(self.exchange.price_to_precision(symbol, new_sl))
            market = self.exchange.market(symbol) if self.exchange.markets and symbol in self.exchange.markets else None
            bybit_sym = market['id'] if market else symbol.replace('/', '').replace(':USDT', '')

            self.exchange.private_post_v5_position_trading_stop({
                'category': 'linear',
                'symbol': bybit_sym,
                'stopLoss': formatted_sl,
                'positionIdx': 0
            })
        except Exception:
            pass

    def cancel_exchange_tp_orders(self, symbol):
        """Cancels any active reduceOnly TP limit orders for this symbol on Bybit."""
        if self.paper_mode or not self.exchange:
            return
        if symbol in self.active_positions:
            pos = self.active_positions[symbol]
            for key in ['tp1_order_id', 'tp2_order_id', 'tp_order_id']:
                ord_id = pos.get(key)
                if ord_id:
                    try:
                        self.exchange.cancel_order(ord_id, symbol, params={'category': 'linear'})
                    except Exception:
                        pass
                    pos[key] = None

    def place_exchange_take_profit_orders(self, symbol):
        """
        Places exchange-level Limit Reduce-Only Take Profit orders directly on Bybit:
        - In 50/50 Split Mode:
            Leg 1: 50% quantity @ tp1_price (+1.0%)
            Leg 2: 50% quantity @ tp2_price (+3.0%)
        - In Single TP Mode:
            100% quantity @ tp_price
        Both are resting limit orders on Bybit's exchange orderbook with reduceOnly=True,
        executing with 0 slippage and 0.02% Maker fee directly on Bybit matching engine.
        """
        if self.paper_mode or not self.exchange:
            return
        if symbol not in self.active_positions:
            return

        pos = self.active_positions[symbol]
        side = pos['direction']
        total_qty = pos['qty']
        entry_price = pos['entry_price']
        close_side = 'sell' if side == 'LONG' else 'buy'

        # Rule: If trade uses > 50% of the account margin, do NOT place TP limit orders; trail via Slow ST only
        margin_used = pos.get('margin_locked', 0.0)
        bal = max(self.account_balance, 1.0)
        margin_ratio = margin_used / bal
        if margin_ratio > 0.50 or self.margin_pct > 0.50:
            print(f"🛡️ [High Margin Trade >50%] {symbol} using {margin_ratio*100:.1f}% margin. Skipping TP limit order; trailing SL via Slow ST active.")
            self.cancel_exchange_tp_orders(symbol)
            return

        # Check existing open orders on exchange to avoid duplicates
        existing_orders = []
        try:
            existing_orders = self.exchange.fetch_open_orders(symbol, params={'category': 'linear'})
        except Exception:
            pass

        # Check market minimum quantity to safely support split TP
        min_qty = 0.0
        try:
            market = self.exchange.market(symbol) if self.exchange and self.exchange.markets and symbol in self.exchange.markets else None
            if market and market.get('limits', {}).get('amount', {}).get('min'):
                min_qty = float(market['limits']['amount']['min'])
        except Exception:
            pass

        can_split = self.split_tp and (min_qty <= 0 or (total_qty * 0.50) >= min_qty)

        if can_split:
            tp1_price = pos.get('tp1_price', entry_price * (1.0 + self.tp1_pct) if side == 'LONG' else entry_price * (1.0 - self.tp1_pct))
            tp2_price = pos.get('tp2_price', entry_price * (1.0 + self.tp2_pct) if side == 'LONG' else entry_price * (1.0 - self.tp2_pct))

            half_qty = total_qty * 0.50
            try:
                q1 = float(self.exchange.amount_to_precision(symbol, half_qty))
            except Exception:
                q1 = half_qty
            try:
                q2 = float(self.exchange.amount_to_precision(symbol, total_qty - q1)) if (total_qty - q1) > 0 else q1
            except Exception:
                q2 = total_qty - q1

            try:
                p1 = float(self.exchange.price_to_precision(symbol, tp1_price))
            except Exception:
                p1 = tp1_price
            try:
                p2 = float(self.exchange.price_to_precision(symbol, tp2_price))
            except Exception:
                p2 = tp2_price

            # Leg 1: TP1 (+1.0% / 50% size)
            if not pos.get('tp1_hit', False) and q1 > 0 and not pos.get('tp1_order_id'):
                matched_o1 = None
                for o in existing_orders:
                    if o.get('side', '').lower() == close_side and abs(float(o.get('price') or 0.0) - p1) / p1 < 0.001:
                        matched_o1 = o['id']
                        break

                if matched_o1:
                    pos['tp1_order_id'] = matched_o1
                    print(f"🎯 [Bybit TP1] Reconnected to existing exchange TP1 order @ ${p1} [ID: {matched_o1}]")
                else:
                    try:
                        ord1 = self.exchange.create_order(
                            symbol=symbol,
                            type='limit',
                            side=close_side,
                            amount=q1,
                            price=p1,
                            params={'reduceOnly': True, 'category': 'linear'}
                        )
                        pos['tp1_order_id'] = ord1['id']
                        print(f"🎯 [Bybit Exchange TP1] Placed Limit {close_side.upper()} {q1} {symbol} @ ${p1} (50% Size @ +{self.tp1_pct*100:.1f}%) [ID: {ord1['id']}]")
                    except Exception as e:
                        print(f"⚠️ [Bybit TP1 Notice] Exchange TP1 limit order failed ({e}). Falling back to local monitoring.")

            # Leg 2: TP2 (+3.0% / 50% size)
            if q2 > 0 and not pos.get('tp2_order_id'):
                matched_o2 = None
                for o in existing_orders:
                    if o.get('side', '').lower() == close_side and abs(float(o.get('price') or 0.0) - p2) / p2 < 0.001:
                        matched_o2 = o['id']
                        break

                if matched_o2:
                    pos['tp2_order_id'] = matched_o2
                    print(f"🎯 [Bybit TP2] Reconnected to existing exchange TP2 order @ ${p2} [ID: {matched_o2}]")
                else:
                    try:
                        ord2 = self.exchange.create_order(
                            symbol=symbol,
                            type='limit',
                            side=close_side,
                            amount=q2,
                            price=p2,
                            params={'reduceOnly': True, 'category': 'linear'}
                        )
                        pos['tp2_order_id'] = ord2['id']
                        print(f"🎯 [Bybit Exchange TP2] Placed Limit {close_side.upper()} {q2} {symbol} @ ${p2} (50% Size @ +{self.tp2_pct*100:.1f}%) [ID: {ord2['id']}]")
                    except Exception as e:
                        print(f"⚠️ [Bybit TP2 Notice] Exchange TP2 limit order failed ({e}). Falling back to local monitoring.")

        else:
            tp_target = pos.get('tp_price') or pos.get('tp1_price', entry_price * (1.0 + self.tp_pct) if side == 'LONG' else entry_price * (1.0 - self.tp_pct))
            try:
                p_single = float(self.exchange.price_to_precision(symbol, tp_target))
            except Exception:
                p_single = tp_target
            try:
                q_single = float(self.exchange.amount_to_precision(symbol, total_qty))
            except Exception:
                q_single = total_qty

            matched_single = None
            for o in existing_orders:
                if o.get('side', '').lower() == close_side and abs(float(o.get('price') or 0.0) - p_single) / p_single < 0.001:
                    matched_single = o['id']
                    break

            if matched_single:
                pos['tp_order_id'] = matched_single
                print(f"🎯 [Bybit TP] Reconnected to existing exchange TP order @ ${p_single} [ID: {matched_single}]")
            elif not pos.get('tp_order_id'):
                try:
                    ord_single = self.exchange.create_order(
                        symbol=symbol,
                        type='limit',
                        side=close_side,
                        amount=q_single,
                        price=p_single,
                        params={'reduceOnly': True, 'category': 'linear'}
                    )
                    pos['tp_order_id'] = ord_single['id']
                    print(f"🎯 [Bybit Exchange TP] Placed Limit {close_side.upper()} {q_single} {symbol} @ ${p_single} (100% Size @ +{self.tp_pct*100:.1f}%) [ID: {ord_single['id']}]")
                except Exception as e:
                    err_str = str(e).lower()
                    if '110017' in err_str:
                        time.sleep(0.3)
                        try:
                            ord_single = self.exchange.create_order(
                                symbol=symbol,
                                type='limit',
                                side=close_side,
                                amount=q_single,
                                price=p_single,
                                params={'reduceOnly': True, 'category': 'linear'}
                            )
                            pos['tp_order_id'] = ord_single['id']
                            print(f"🎯 [Bybit Exchange TP] Placed Limit {close_side.upper()} {q_single} {symbol} @ ${p_single} (100% Size @ +{self.tp_pct*100:.1f}%) [ID: {ord_single['id']}]")
                        except Exception as e_retry:
                            print(f"⚠️ [Bybit TP Notice] Exchange TP limit order failed ({e_retry}). Falling back to local monitoring.")
                    else:
                        print(f"⚠️ [Bybit TP Notice] Exchange TP limit order failed ({e}). Falling back to local monitoring.")

    def check_pending_fills(self):
        for sym in list(self.pending_orders.keys()):
            # If already adopted by sync_exchange_positions, simply clean up pending record
            if sym in self.active_positions:
                del self.pending_orders[sym]
                continue

            order = self.pending_orders[sym]
            filled = False
            fill_price = order['limit_price']

            if self.paper_mode or not self.exchange:
                try:
                    ex = self.public_exchange or self.exchange
                    if ex:
                        tk = ex.fetch_ticker(sym)
                        cur_p = float(tk['last'])
                        if (order['direction'] == 'LONG' and cur_p <= order['limit_price']) or \
                           (order['direction'] == 'SHORT' and cur_p >= order['limit_price']):
                            filled = True
                            fill_price = order['limit_price']
                except Exception:
                    pass
            else:
                try:
                    # Pass acknowledged=True to satisfy Bybit CCXT requirement
                    live_ord = self.exchange.fetch_order(order['id'], sym, params={'category': 'linear', 'acknowledged': True})
                    st = live_ord.get('status')
                    filled_qty = float(live_ord.get('filled') or 0.0)
                    if st == 'closed' or filled_qty > 0:
                        filled = True
                        fill_price = float(live_ord.get('average') or live_ord.get('price') or order['limit_price'])
                    elif st in ('canceled', 'rejected', 'expired'):
                        del self.pending_orders[sym]
                        continue
                except Exception:
                    continue

            if filled:
                self.active_positions[sym] = {
                    'symbol': sym,
                    'direction': order['direction'],
                    'entry_price': fill_price,
                    'st_slow': order['st_slow'],
                    'sl_price': order['sl_price'],
                    'tp1_price': order.get('tp1_price'),
                    'tp2_price': order.get('tp2_price'),
                    'tp_price': order.get('tp_price'),
                    'tp1_hit': False,
                    'qty': order['qty'],
                    'margin_locked': order['margin'],
                    'order_notional': order['notional'],
                    'bars_held': 0,
                    'entry_time': time.time()
                }
                del self.pending_orders[sym]

                now_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
                print(f"\n🎉 [{now_str} UTC] LIMIT ORDER FILLED [{sym}]")
                print(f"   Filled: {order['direction']} @ ${fill_price:.4f} | Size: ${order['notional']:.2f}")

                send_discord_alert(
                    webhook_url=self.webhook_url,
                    title=f"🚀 POSITION OPENED (FILLED) — {sym}",
                    description=f"Limit order filled **{order['direction']}** ({len(self.active_positions)}/{self.max_trades} Active Slots).",
                    color=0x00FF00,
                    fields=[
                        {"name": "Symbol", "value": sym, "inline": True},
                        {"name": "Fill Price", "value": f"${fill_price:.4f}", "inline": True},
                        {"name": "Stop Loss (Slow ST)", "value": f"${order['sl_price']:.4f}", "inline": True},
                        {"name": "Take Profit", "value": f"${order.get('tp_price', 0):.4f}", "inline": True},
                        {"name": "Margin", "value": f"${order['margin']:.2f} ({self.margin_pct*100:.0f}%)", "inline": True},
                        {"name": "Notional", "value": f"${order['notional']:.2f}", "inline": True}
                    ]
                )

                # Confirm exchange Stop Loss on Slow ST
                self.update_exchange_stop_loss(sym, order['sl_price'])
                if self.split_tp:
                    time.sleep(0.2)
                    self.place_exchange_take_profit_orders(sym)

    def close_position(self, symbol, reason, exit_fraction=1.0):
        if symbol not in self.active_positions:
            return
        pos = self.active_positions[symbol]
        side = pos['direction']
        total_qty = pos['qty']
        entry_price = pos['entry_price']
        total_notional = pos['order_notional']
        total_margin = pos['margin_locked']

        # Determine exact quantity to close
        target_close_qty = total_qty * exit_fraction
        if exit_fraction >= 1.0 or target_close_qty >= total_qty:
            exit_fraction = 1.0
            close_qty = total_qty
        else:
            if self.exchange:
                try:
                    close_qty = float(self.exchange.amount_to_precision(symbol, target_close_qty))
                except Exception:
                    close_qty = target_close_qty
            else:
                close_qty = target_close_qty

            if close_qty <= 0:
                return
            if close_qty >= total_qty:
                exit_fraction = 1.0
                close_qty = total_qty

        portion_notional = total_notional * (close_qty / total_qty) if total_qty > 0 else total_notional * exit_fraction
        portion_margin = total_margin * (close_qty / total_qty) if total_qty > 0 else total_margin * exit_fraction

        exit_price = entry_price
        if self.paper_mode or not self.exchange:
            try:
                ex = self.public_exchange or ccxt.bybit({'options': {'defaultType': 'future'}})
                tk = ex.fetch_ticker(symbol)
                exit_price = float(tk['last'])
            except Exception:
                pass
        else:
            try:
                # Cancel existing exchange TP limit orders so they do not conflict with market close
                if exit_fraction >= 1.0:
                    self.cancel_exchange_tp_orders(symbol)
                elif exit_fraction == 0.50 and pos.get('tp1_order_id'):
                    try:
                        self.exchange.cancel_order(pos['tp1_order_id'], symbol, params={'category': 'linear'})
                    except Exception:
                        pass
                    pos['tp1_order_id'] = None

                formatted_qty = float(self.exchange.amount_to_precision(symbol, close_qty))
                close_side = 'sell' if side == 'LONG' else 'buy'
                ord_close = self.exchange.create_order(
                    symbol=symbol,
                    type='market',
                    side=close_side,
                    amount=formatted_qty,
                    params={'reduceOnly': True, 'category': 'linear'}
                )
                exit_price = float(ord_close.get('average') or ord_close.get('price') or entry_price)
            except Exception as e:
                err_str = str(e).lower()
                if '110017' in err_str or 'position is zero' in err_str:
                    pass
                else:
                    print(f"❌ Position Close Error ({symbol}): {e}")

            # If closing 100%, cancel any remaining open limit or conditional orders for this symbol on the exchange
            if exit_fraction >= 1.0:
                try:
                    open_orders = self.exchange.fetch_open_orders(symbol, params={'category': 'linear'})
                    for o in open_orders:
                        try:
                            self.exchange.cancel_order(o['id'], symbol, params={'category': 'linear'})
                        except Exception:
                            pass
                except Exception:
                    pass

        if exit_fraction >= 1.0 and symbol in self.pending_orders:
            del self.pending_orders[symbol]

        gross_pnl = (exit_price - entry_price) * close_qty if side == 'LONG' else (entry_price - exit_price) * close_qty
        friction = portion_notional * 0.00075
        net_pnl = gross_pnl - friction
        return_pct = (net_pnl / portion_notional) * 100.0 if portion_notional > 0 else 0.0

        self.account_balance += net_pnl
        now_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        now_ist_str = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime('%Y-%m-%d %H:%M:%S')

        action_label = "PARTIAL EXIT (50%)" if exit_fraction < 1.0 else "POSITION CLOSED"
        print(f"\n🛑 [{now_str} UTC / {now_ist_str} IST] {action_label} [{symbol}] | Reason: {reason}")
        print(f"   Closed Qty: {close_qty} / {total_qty} | Entry: ${entry_price:.4f} | Exit: ${exit_price:.4f}")
        print(f"   Net PnL: ${net_pnl:+.4f} ({return_pct:+.2f}%) | Updated Equity: ${self.account_balance:.4f}\n")

        color = 0x00FF00 if net_pnl > 0 else 0xFF0000
        send_discord_alert(
            webhook_url=self.webhook_url,
            title=f"🛑 {action_label} — {symbol}",
            description=f"{action_label} via **{reason}**.",
            color=color,
            fields=[
                {"name": "Symbol", "value": symbol, "inline": True},
                {"name": "Closed Size", "value": f"${portion_notional:.2f} ({exit_fraction*100:.0f}%)", "inline": True},
                {"name": "Entry Price", "value": f"${entry_price:.4f}", "inline": True},
                {"name": "Exit Price", "value": f"${exit_price:.4f}", "inline": True},
                {"name": "Net PnL ($)", "value": f"${net_pnl:+.4f}", "inline": True},
                {"name": "Return (%)", "value": f"{return_pct:+.2f}%", "inline": True},
                {"name": "Reason", "value": reason, "inline": True},
                {"name": "Current Equity", "value": f"${self.account_balance:.4f} USDT", "inline": False}
            ]
        )

        trade_record = {
            'timestamp_utc': now_str,
            'timestamp_ist': now_ist_str,
            'symbol': symbol,
            'direction': side,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'qty': close_qty,
            'order_notional': portion_notional,
            'margin_locked': portion_margin,
            'net_pnl': net_pnl,
            'return_pct': return_pct,
            'ending_balance': self.account_balance,
            'exit_reason': reason,
            'fraction': exit_fraction,
            'bars_held': pos['bars_held']
        }
        self.trade_history.append(trade_record)
        try:
            df_rec = pd.DataFrame([trade_record])
            write_hdr = not os.path.exists(self.log_file) or os.path.getsize(self.log_file) == 0
            df_rec.to_csv(self.log_file, mode='a', header=write_hdr, index=False)
        except Exception as e:
            print(f"⚠️ Log write error: {e}")

        if exit_fraction >= 1.0 or (pos['qty'] - close_qty) <= 0.00001 or (total_notional - portion_notional) < 1.0:
            del self.active_positions[symbol]
            self.last_exit_ts[symbol] = time.time()
            self.last_exit_is_loss[symbol] = (net_pnl < 0)
        else:
            pos['qty'] -= close_qty
            pos['order_notional'] -= portion_notional
            pos['margin_locked'] -= portion_margin
            pos['tp1_hit'] = True

        self.sync_balance()

    def eod_flatten(self):
        print("\n🌙 [EOD 8:00 PM IST] Initiating Automated End-of-Day Flattening...")
        for sym in list(self.pending_orders.keys()):
            print(f"   Cancelling pending order: {sym}")
            self.cancel_pending_order(sym)

        for sym in list(self.active_positions.keys()):
            print(f"   Flattening open position: {sym}")
            self.close_position(sym, reason='Session Close (EOD Flat)')

        send_discord_alert(
            webhook_url=self.webhook_url,
            title="🌙 EOD FLATTEN COMPLETE (8:00 PM IST)",
            description=f"All positions flattened flat for the night. Current Equity: **${self.account_balance:.2f} USDT**.",
            color=0x99AAB5
        )
        print(f"✅ EOD Flatten Complete. All slots flat. Current Equity: ${self.account_balance:.2f} USDT\n")

    def handle_shutdown(self, sig, frame):
        print("\n\n🛑 Manual Shutdown Signal Received (Ctrl+C / SIGTERM)...")
        self.is_running = False

        for sym in list(self.pending_orders.keys()):
            print(f"   Cancelling pending order: {sym}")
            self.cancel_pending_order(sym)

        if len(self.active_positions) > 0:
            print("   Closing active positions flat on PC shutdown...")
            for sym in list(self.active_positions.keys()):
                self.close_position(sym, reason='Manual Shutdown (PC Power Off)')

        print(f"💾 Trade history saved to: {self.log_file}")
        print("👋 Dual Supertrend 1m Live Engine cleanly terminated.")
        sys.exit(0)

    def run_live(self):
        mode_str = "PAPER SIMULATION" if self.paper_mode else ("BYBIT DEMO API" if self.is_demo else "BYBIT LIVE MAINNET")
        print("=" * 95)
        print(" ⚡ DUAL SUPERTREND 1m LOCAL PC LIVE TRADING ENGINE ⚡ ".center(95))
        print(f" [Mode: {mode_str} | Margin: {self.margin_pct*100:.0f}% @ {self.leverage:.0f}x | Slots: {self.max_trades}] ".center(95))
        print(f" [Trading Window: 1:00 PM to 9:00 PM IST | EOD Auto-Flatten: {self.session_close_eod}] ".center(95))
        print("=" * 95)
        print(f"💰 Account Balance   : ${self.account_balance:.2f} USDT")
        print(f"🎯 Target Candidates : Top {self.top_n} Dynamic Gainers (Min $3M 24h Turnover + 5 Quality Tags)")
        print(f"📊 Strategy Stack    : HTF = 5m Macro Filter | LTF = 1m Limit Pullbacks on ST_Fast(21, 1)")
        if self.split_tp:
            tp_desc_mode = f"50/50 Split (TP1: +{self.tp1_pct*100:.1f}%, TP2: +{self.tp2_pct*100:.1f}%) + 1m ST_Slow Trailing SL"
        elif self.tp_rr is not None:
            tp_desc_mode = f"100% Full TP @ 1:{self.tp_rr:.1f} R:R (2x SL Dist) on Bybit Exchange + 1m ST_Slow Trailing SL"
        else:
            tp_desc_mode = f"100% Full TP (+{self.tp_pct*100:.1f}%) on Bybit Exchange + 1m ST_Slow Trailing SL"
        print(f"🎯 Profit Engine     : {tp_desc_mode}")
        print(f"🛡️ Risk Guards       : Min SL Dist: {self.min_sl_dist:.2f}% | Cooldown: {self.cooldown_bars} bars | SL: Slow ST Trailing (No -3% SL)")
        print(f"💾 Local Trade Log   : {self.log_file}")
        print("=" * 95)

        send_discord_alert(
            webhook_url=self.webhook_url,
            title="🚀 DUAL SUPERTREND 1m LIVE ENGINE ONLINE",
            description=f"Running in **{mode_str}** mode on Local PC.\nTrading Window: **1:00 PM – 9:00 PM IST**.",
            color=0x00FF00,
            fields=[
                {"name": "Starting Equity", "value": f"${self.account_balance:.2f} USDT", "inline": True},
                {"name": "Margin Sizing", "value": f"{self.margin_pct*100:.0f}% @ {self.leverage:.0f}x", "inline": True},
                {"name": "Max Slots", "value": f"{self.max_trades} Concurrent", "inline": True},
                {"name": "Profit Engine", "value": tp_desc_mode, "inline": False}
            ]
        )

        eod_executed_today = False
        first_iteration = True

        while self.is_running:
            try:
                now_utc = datetime.now(timezone.utc)
                now_ist = now_utc + timedelta(hours=5, minutes=30)
                min_of_day_ist = now_ist.hour * 60 + now_ist.minute

                in_session = (self.session_start_min <= min_of_day_ist <= self.session_end_min) if self.session_filter else True

                # EOD flattening trigger
                if self.session_filter and self.session_close_eod and (min_of_day_ist >= self.session_end_min or min_of_day_ist < self.session_start_min):
                    if not eod_executed_today and (len(self.active_positions) > 0 or len(self.pending_orders) > 0):
                        self.eod_flatten()
                        eod_executed_today = True

                    time_str = f"{now_ist.strftime('%H:%M:%S')} IST ({now_utc.strftime('%H:%M:%S')} UTC)"
                    sys.stdout.write(f"\r🌙 [{time_str}] Outside trading session (1:00 PM – 9:00 PM IST). Waiting... ")
                    sys.stdout.flush()
                    time.sleep(15)
                    continue
                else:
                    eod_executed_today = False

                if not first_iteration:
                    # Align to 1m candle close
                    sec = time.time() % 60
                    sleep_secs = (60.0 - sec) + 1.0
                    time.sleep(max(0.5, sleep_secs))
                else:
                    first_iteration = False

                # 1. Live Exchange Synchronization
                self.sync_balance()
                self.sync_exchange_positions()
                self.check_pending_fills()

                # 2. Refresh top gainer candidates every 15 mins
                if time.time() - self.last_scan_time >= 900 or not self.candidates:
                    self.candidates = scan_top_gainers_live(min_turnover=self.min_turnover, top_n=self.top_n, proxy_url=self.proxy_url)
                    self.last_scan_time = time.time()
                    if self.candidates:
                        c_list = ", ".join([f"{c['symbol'].split('/')[0]} (+{c['change_pct']:.1f}%)" for c in self.candidates[:5]])
                        print(f"\n📡 [{now_ist.strftime('%H:%M')} IST] Top Gainers Refreshed: {c_list}", flush=True)

                # 3. Fetch indicators in parallel across active positions and candidates
                symbols_to_eval = list(set(list(self.active_positions.keys()) + [c['symbol'] for c in self.candidates]))
                indicators_by_symbol = self.fetch_batch_indicators(symbols_to_eval)

                # 4. Check exits on active positions using closed 1m candle and Supertrend rules
                for sym in list(self.active_positions.keys()):
                    pos = self.active_positions[sym]
                    pos['bars_held'] += 1

                    ind = indicators_by_symbol.get(sym)
                    if ind is None:
                        continue

                    curr_c = ind['close']
                    st_slow = ind['st_slow']
                    st_slow_dir = ind.get('st_slow_dir', 1 if pos['direction'] == 'LONG' else -1)
                    htf_st = ind['htf_state']
                    cur_l = ind.get('cur_low', curr_c)
                    cur_h = ind.get('cur_high', curr_c)
                    side = pos['direction']

                    # Dynamically trail exchange stop loss at 1m ST_Slow on Bybit
                    if side == 'LONG':
                        if st_slow > pos.get('sl_price', 0):
                            pos['sl_price'] = st_slow
                            self.update_exchange_stop_loss(sym, st_slow)
                    else:
                        if pos.get('sl_price') is None or st_slow < pos['sl_price']:
                            pos['sl_price'] = st_slow
                            self.update_exchange_stop_loss(sym, st_slow)

                    entry_p = pos['entry_price']

                    # Optional Catastrophic Hard Stop (Only if explicitly passed via CLI)
                    cat_sl = pos.get('catastrophic_sl')
                    if cat_sl is not None:
                        cat_hit = False
                        if (side == 'LONG' and (curr_c <= cat_sl or cur_l <= cat_sl)) or \
                           (side == 'SHORT' and (curr_c >= cat_sl or cur_h >= cat_sl)):
                            cat_hit = True

                        if cat_hit:
                            self.close_position(sym, reason='Catastrophic Hard Stop Hit', exit_fraction=1.0)
                            continue

                    # 2. Check Take Profit (Only if trade uses <= 50% margin)
                    margin_used = pos.get('margin_locked', 0.0)
                    bal = max(self.account_balance, 1.0)
                    is_high_margin = (margin_used / bal > 0.50) or (self.margin_pct > 0.50)

                    if not is_high_margin:
                        # 2. Check 50/50 Split Take Profit
                        if self.split_tp:
                            tp1_target = pos.get('tp1_price', entry_p * (1.0 + self.tp1_pct) if side == 'LONG' else entry_p * (1.0 - self.tp1_pct))
                            tp2_target = pos.get('tp2_price', entry_p * (1.0 + self.tp2_pct) if side == 'LONG' else entry_p * (1.0 - self.tp2_pct))

                            # Leg 1: 50% Take Profit at 1.0%
                            if not pos.get('tp1_hit', False):
                                tp1_hit = False
                                if side == 'LONG' and (curr_c >= tp1_target or cur_h >= tp1_target):
                                    tp1_hit = True
                                elif side == 'SHORT' and (curr_c <= tp1_target or cur_l <= tp1_target):
                                    tp1_hit = True

                                if tp1_hit:
                                    self.close_position(sym, reason=f'TP1 Partial Hit (+{self.tp1_pct*100:.1f}% / 50% Size)', exit_fraction=0.50)
                                    if sym not in self.active_positions:
                                        continue

                            # Leg 2: 50% Take Profit at 3.0% (only if TP1 has already hit)
                            if pos.get('tp1_hit', False):
                                tp2_hit = False
                                if side == 'LONG' and (curr_c >= tp2_target or cur_h >= tp2_target):
                                    tp2_hit = True
                                elif side == 'SHORT' and (curr_c <= tp2_target or cur_l <= tp2_target):
                                    tp2_hit = True

                                if tp2_hit:
                                    self.close_position(sym, reason=f'TP2 Final Hit (+{self.tp2_pct*100:.1f}% / Remaining 50%)', exit_fraction=1.0)
                                    continue

                        else:
                            tp_target = pos.get('tp_price')
                            if tp_target is not None:
                                tp_hit = False
                                if side == 'LONG' and (curr_c >= tp_target or cur_h >= tp_target):
                                    tp_hit = True
                                elif side == 'SHORT' and (curr_c <= tp_target or cur_l <= tp_target):
                                    tp_hit = True

                                if tp_hit:
                                    self.close_position(sym, reason=f'Take Profit Hit (+{self.tp_pct*100:.1f}%)', exit_fraction=1.0)
                                    continue

                    # 3. Dynamic Intrabar Trailing Stop at Slow ST (Touch of line, candle close, or direction flip)
                    st_trail_hit = False
                    if (side == 'LONG' and (cur_l <= st_slow or curr_c < st_slow or st_slow_dir != 1)) or \
                       (side == 'SHORT' and (cur_h >= st_slow or curr_c > st_slow or st_slow_dir != -1)):
                        st_trail_hit = True

                    if st_trail_hit:
                        suffix = " (Runner Leg 2)" if pos.get('tp1_hit', False) else ""
                        self.close_position(sym, reason=f'LTF ST_Slow Trailing Stop{suffix}', exit_fraction=1.0)
                        continue

                    # 4. HTF Macro Trend Invalidation (5m macro filter no longer aligned)
                    htf_invalid = False
                    if (side == 'LONG' and htf_st != 1) or (side == 'SHORT' and htf_st != -1):
                        htf_invalid = True

                    if htf_invalid:
                        suffix = " (Runner Leg 2)" if pos.get('tp1_hit', False) else ""
                        self.close_position(sym, reason=f'HTF Macro Trend Invalidation{suffix}', exit_fraction=1.0)
                        continue

                # 5. Calculate slot availability under strict 5 max trades ceiling
                if len(self.active_positions) >= self.max_trades:
                    # Active positions already fill or exceed max trades - cancel all pending orders
                    for sym in list(self.pending_orders.keys()):
                        self.cancel_pending_order(sym)
                    slots_available = 0
                else:
                    total_committed = len(self.active_positions) + len(self.pending_orders)
                    slots_available = max(0, self.max_trades - total_committed)

                # 5b. Cancel pending orders if symbol fell out of top gainer candidates
                cand_sym_set = set(c['symbol'] for c in self.candidates)
                for p_sym in list(self.pending_orders.keys()):
                    if p_sym not in cand_sym_set and p_sym not in self.active_positions:
                        print(f"   🧹 [Scanner Rotation] {p_sym.split('/')[0]} fell out of Top Movers. Cancelling pending order.")
                        self.cancel_pending_order(p_sym)

                # 6. Place or resync limit orders for candidates
                for cand in self.candidates:
                    sym = cand['symbol']
                    # Skip candidate if already open as an active position
                    if sym in self.active_positions:
                        if sym in self.pending_orders:
                            self.cancel_pending_order(sym)
                        continue

                    if sym in self.last_exit_ts:
                        mins_since = (time.time() - self.last_exit_ts[sym]) / 60.0
                        is_loss = self.last_exit_is_loss.get(sym, False)
                        req_cooldown = self.loss_cooldown_bars if is_loss else self.cooldown_bars
                        if mins_since < req_cooldown:
                            continue

                    ind = indicators_by_symbol.get(sym)
                    if ind is None:
                        continue

                    desired_side = None
                    if self.direction in ['both', 'long'] and ind['long_ready']:
                        desired_side = 'LONG'
                    elif self.direction in ['both', 'short'] and ind['short_ready']:
                        desired_side = 'SHORT'

                    if desired_side is None:
                        if sym in self.pending_orders:
                            self.cancel_pending_order(sym)
                        continue

                    dist_pct = abs(ind['st_fast'] - ind['st_slow']) / ind['st_fast'] * 100.0
                    if dist_pct < self.min_sl_dist:
                        if sym in self.pending_orders:
                            self.cancel_pending_order(sym)
                        continue

                    if sym in self.pending_orders:
                        self.resync_limit_order(sym, ind['st_fast'], ind['st_slow'])
                    elif slots_available > 0 and (len(self.active_positions) + len(self.pending_orders) < self.max_trades):
                        ord_res = self.place_limit_pullback_order(sym, desired_side, ind['st_fast'], ind['st_slow'])
                        if ord_res:
                            slots_available = max(0, slots_available - 1)

                # Status bar
                time_str = f"{now_ist.strftime('%H:%M:%S')} IST"
                act_desc = ", ".join([f"{s.split('/')[0]} (${p['entry_price']:.3f})" for s, p in self.active_positions.items()]) or "NONE"
                pend_desc = ", ".join([f"{s.split('/')[0]} (@${p['limit_price']:.3f})" for s, p in self.pending_orders.items()]) or "NONE"

                sys.stdout.write(
                    f"\r[{time_str}] Equity: ${self.account_balance:.2f} | "
                    f"Active ({len(self.active_positions)}/{self.max_trades}): [{act_desc}] | "
                    f"Pending ({len(self.pending_orders)}): [{pend_desc}]   "
                )
                sys.stdout.flush()
                gc.collect()

            except Exception as e:
                print(f"\n⚠️ Live cycle exception: {e}")
                time.sleep(5)


# ============================================================================
#  8. MAIN CLI ENTRY POINT
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Multi-Timeframe Dual Supertrend Limit-Pullback System (1min.py)",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('--start_date', '-d', type=str, default='2026-08-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end_date', '-e', type=str, default=None, help='End date (YYYY-MM-DD)')
    parser.add_argument('--duration', type=str, default='14d', help='Duration (e.g. 14d, 7d, 30d)')
    parser.add_argument('--htf', type=str, default='5m', help='Higher Timeframe (e.g. 5m, 15m, 30m, 1h; Default: 5m)')
    parser.add_argument('--ltf', type=str, default='1m', help='Lower Timeframe (e.g. 1m, 3m, 5m; Default: 1m)')
    parser.add_argument('--top_n', type=int, default=3, help='Number of dynamic top gainers/movers to scan (Default: 3)')
    parser.add_argument('--min_turnover', type=float, default=3_000_000.0, help='Min 24h turnover USD (Default: $3,000,000)')
    parser.add_argument('--direction', type=str, default='both', choices=['both', 'long', 'short'],
                        help='Trade direction allowed (Default: both)')
    parser.add_argument('--long', '--long_only', dest='direction', action='store_const', const='long',
                        help='Trade LONG positions only')
    parser.add_argument('--short', '--short_only', dest='direction', action='store_const', const='short',
                        help='Trade SHORT positions only')
    parser.add_argument('--both', dest='direction', action='store_const', const='both',
                        help='Trade BOTH Long and Short positions (Default)')
    parser.add_argument('--max_trades', type=int, default=3, help='Maximum concurrent trades (Default: 3 concurrent slots)')
    parser.add_argument('--catastrophic_sl', type=float, default=None, help='Optional hard catastrophic stop loss (Default: None = Disabled, exits strictly at Slow ST)')
    parser.add_argument('--min_sl_dist', type=float, default=0.70,
                        help='Minimum %% distance between ST_Fast and ST_Slow (Default: 0.70%%; prevents fee churn)')
    parser.add_argument('--cooldown', type=int, default=15,
                        help='Post-exit cooldown in LTF bars before re-entering same symbol (Default: 15)')
    parser.add_argument('--loss_cooldown', type=int, default=60,
                        help='Cooldown bars after a STOP LOSS exit before re-entering same symbol (Default: 60 bars)')
    parser.add_argument('--session_max_dd', type=float, default=None,
                        help='Trailing max drawdown fraction from session peak equity before halting session (e.g. 0.15 = 15%%)')
    parser.add_argument('--tp_pct', type=float, default=0.006,
                        help='Direct Take Profit target fraction for single-TP mode (Default: 0.006 = 0.6%% price move)')
    parser.add_argument('--tp1_pct', type=float, default=0.006,
                        help='TP1 price target fraction for Leg 1 (Default: 0.006 = 0.6%% price move, +6%% on margin @ 10x)')
    parser.add_argument('--tp2_pct', type=float, default=0.030,
                        help='TP2 price target fraction for Leg 2 (Default: 0.030 = 3.0%% price move, +30%% on margin @ 10x)')
    parser.add_argument('--full_tp', '--single_tp', dest='split_tp', action='store_false', default=False,
                        help='Enable 100%% Full Take Profit at +0.6%% with Trailing SL (Default: True)')
    parser.add_argument('--split_tp', action='store_true', default=False,
                        help='Enable 50/50 Split Take Profit (50%% @ TP1, 50%% @ TP2 + Trailing SL; Default: False)')
    parser.add_argument('--tp_rr', type=float, default=0.75,
                        help='Optional R:R Take Profit multiplier (Default: 0.75 R:R)')
    parser.add_argument('--be_rr', type=float, default=None,
                        help='Optional R:R Breakeven ratchet trigger (Default: None)')
    parser.add_argument('--no_compounding', action='store_true', default=False,
                        help='Disable dynamic compounding (fix margin to 90%% of initial balance)')
    parser.add_argument('--initial_balance', type=float, default=10.0, help='Initial balance in USD (Default: $10.00)')
    parser.add_argument('--margin_pct', type=float, default=0.15, help='Margin fraction per trade (Default: 0.15 = 15%% compounding)')
    parser.add_argument('--leverage', type=float, default=10.0, help='Leverage (Default: 10x)')
    parser.add_argument('--max_notional', type=float, default=500.0,
                        help='Maximum position notional size cap in USDT (Default: $500.00; guards against slippage & excessive risk)')
    parser.add_argument('--poll_interval', type=int, default=15, help='PIT candidate scan interval in minutes (Default: 15m)')
    parser.add_argument('--universe_size', type=int, default=80, help='Universe candidate pool size for Option B (Default: 80)')
    parser.add_argument('--option_a', dest='option_a', action='store_true', default=True,
                        help='Use Option A: Day-by-Day Historical Universe Discovery (Default: True)')
    parser.add_argument('--option_b', dest='option_a', action='store_false',
                        help='Use Option B: Static liquid perpetual pool')
    parser.add_argument('--proxy', type=str, default=None, help='Proxy URL')
    parser.add_argument('--export_csv', action='store_true', default=True, help='Export trade log CSV')
    parser.add_argument('--session_filter', action='store_true', default=True,
                        help='Restrict trade entries to session hours (Default: True, 1:00 PM to 9:00 PM IST)')
    parser.add_argument('--no_session_filter', dest='session_filter', action='store_false',
                        help='Disable session filter and trade 24/7')
    parser.add_argument('--session_start_ist', type=str, default='13:00',
                        help='Session start time in IST (HH:MM; Default: 13:00 = 1:00 PM IST)')
    parser.add_argument('--session_end_ist', type=str, default='21:00',
                        help='Session end time in IST (HH:MM; Default: 21:00 = 9:00 PM IST)')
    parser.add_argument('--session_close_eod', action='store_true', default=True,
                        help='Force close active positions at session end (9:00 PM IST; Default: True)')
    parser.add_argument('--no_session_close_eod', dest='session_close_eod', action='store_false',
                        help='Keep active positions open overnight with trailing stops')
    parser.add_argument('--live', action='store_true', default=False,
                        help='Launch real-time Local PC Live Trading Engine connected to Bybit V5')
    parser.add_argument('--paper', action='store_true', default=False,
                        help='Run live engine in Paper Trading mode (simulated execution with live market data)')
    parser.add_argument('--demo', dest='demo', action='store_true', default=None,
                        help='Use CCXT Demo Trading URL (api-demo.bybit.com)')
    parser.add_argument('--mainnet', dest='demo', action='store_false',
                        help='Use Bybit Live Mainnet API endpoint directly')
    parser.add_argument('--api_key', type=str, default=None, help='Bybit API Key (defaults to .env)')
    parser.add_argument('--api_secret', type=str, default=None, help='Bybit API Secret (defaults to .env)')
    parser.add_argument('--discord_webhook', type=str, default=None, help='Discord Webhook URL for live alerts')

    args = parser.parse_args()

    compound = not args.no_compounding
    proxy_url = args.proxy or os.environ.get('HTTPS_PROXY') or os.environ.get('HTTP_PROXY')

    if args.live:
        print("\n" + "=" * 95)
        print(" 🚀 INITIALIZING BYBIT V5 LIVE TRADING ENGINE (1min.py) 🚀 ".center(95))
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
        return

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

    # Parse timeframes
    if args.htf.endswith('h'):
        htf_mins = int(args.htf.rstrip('h')) * 60
    elif args.htf.endswith('m'):
        htf_mins = int(args.htf.rstrip('m'))
    else:
        htf_mins = int(args.htf)

    if args.ltf.endswith('h'):
        ltf_mins = int(args.ltf.rstrip('h')) * 60
    elif args.ltf.endswith('m'):
        ltf_mins = int(args.ltf.rstrip('m'))
    else:
        ltf_mins = int(args.ltf)

    sizing_mode = "Compounding" if compound else "Fixed (Non-compounding)"
    print("=" * 95)
    print(" ⚡ MULTI-TIMEFRAME DUAL SUPERTREND LIMIT-PULLBACK SCALPING SYSTEM ⚡ ".center(95))
    print(" [ZERO HTF LOOKAHEAD | DUAL SUPERTREND 5m/1m | 1m DYNAMIC LIMIT PULLBACKS] ".center(95))
    print("=" * 95)
    print(f"🗓️  Period          : {start_date_str} to {end_date_str} ({duration_days} Days)")
    print(f"⏱️  Timeframe Stack : HTF = {args.htf} ({htf_mins}m Macro Filter) | LTF = {args.ltf} ({ltf_mins}m Execution)")
    print(f"💰  Capital         : ${args.initial_balance:.2f} USDT | {sizing_mode} {args.margin_pct * 100:.0f}% Margin @ {args.leverage:.0f}x Leverage")
    print(f"🎯  Direction       : {args.direction.upper()} | Target Pool: Top {args.top_n} PIT Movers every {args.poll_interval}m (Min Turnover ${args.min_turnover:,.0f})")
    universe_mode_str = f"Option A (Dynamic Day-by-Day Top {args.top_n} Gainers Discovery)" if args.option_a else f"Option B (Static Top {args.universe_size} Liquid Perpetual Pool)"
    print(f"🌟  Universe Engine : {universe_mode_str}")
    cat_sl_banner = f"-{args.catastrophic_sl * 100:.1f}%" if args.catastrophic_sl is not None else "Disabled (Slow ST Trailing Only)"
    print(f"🛡️  Max Trades      : {args.max_trades} Concurrent Slots | Catastrophic SL: {cat_sl_banner}")
    print(f"⚙️  Filters & Guard : Min SL Dist: {args.min_sl_dist:.2f}% | Cooldown: {args.cooldown} bars | TP R:R: {args.tp_rr} | BE R:R: {args.be_rr}")
    sess_status = f"ENABLED ({args.session_start_ist} to {args.session_end_ist} IST"
    if args.session_close_eod:
        sess_status += " | EOD Force Close)"
    else:
        sess_status += " | Trailing Stops Active Overnight)"
    if not args.session_filter:
        sess_status = "DISABLED (24/7 Trading)"
    print(f"⏰  Session Filter  : {sess_status}")
    print(f"📉  Friction Model  : Maker Fee (0.02% Entry) + Taker Fee (0.055% Exit) + Slippage (0.02% Exit, 0.05% SL) + Funding")
    print("=" * 95)

    # 1. Load or fetch 1m universe
    t0_data = time.time()
    universe_raw = load_or_fetch_1m_universe(
        start_date_str=start_date_str,
        duration_days=duration_days,
        universe_size=args.universe_size,
        proxy_url=proxy_url,
        option_a=args.option_a,
        top_n=args.top_n
    )

    if not universe_raw:
        print("[Error] No valid market data loaded. Exiting.")
        return

    print(f"⚙️ Computing Multi-Timeframe Dual Supertrends & Aligning Zero-Lookahead Matrices for {len(universe_raw)} symbols...")
    t0_calc = time.time()
    dfs_by_symbol = {}
    for sym, raw_df in universe_raw.items():
        if len(raw_df) >= 1440:
            df_proc = compute_all_indicators_mtf(raw_df.copy(), ltf_mins=ltf_mins, htf_mins=htf_mins)
            if df_proc is not None:
                dfs_by_symbol[sym] = df_proc

    calc_elapsed = time.time() - t0_calc
    print(f"✅ Pre-computed MTF matrices in {calc_elapsed:.2f}s ({len(dfs_by_symbol)} symbols ready).\n")

    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in dfs_by_symbol.items()
    }

    # 2. Run Scalping Simulation
    print(f"🚀 Launching Dynamic Limit-Pullback Scalping Simulation across {len(dfs_by_symbol)} symbols...\n")
    t0_sim = time.time()
    trades, ending_balance, cb_tripped, order_stats = run_scalping_simulation(
        symbol_records=symbol_records,
        start_ms=start_ms,
        end_ms=end_ms,
        ltf_mins=ltf_mins,
        top_n=args.top_n,
        min_turnover=args.min_turnover,
        poll_interval_mins=args.poll_interval,
        direction=args.direction,
        catastrophic_sl_pct=args.catastrophic_sl,
        min_sl_dist_pct=args.min_sl_dist,
        cooldown_bars=args.cooldown,
        loss_cooldown_bars=args.loss_cooldown,
        session_max_dd=args.session_max_dd,
        split_tp=args.split_tp,
        tp1_pct=args.tp1_pct,
        tp2_pct=args.tp2_pct,
        tp_pct=args.tp_pct,
        tp_mult=args.tp_rr,
        be_mult=args.be_rr,
        initial_equity=args.initial_balance,
        margin_pct=args.margin_pct,
        leverage=args.leverage,
        max_notional=args.max_notional,
        max_concurrent_trades=args.max_trades,
        compound=compound,
        session_filter=args.session_filter,
        session_start_ist=args.session_start_ist,
        session_end_ist=args.session_end_ist,
        session_close_eod=args.session_close_eod
    )
    sim_elapsed = time.time() - t0_sim

    # 3. Calculate and Render Performance Metrics
    m = calculate_scalping_metrics(trades, args.initial_balance, ending_balance)

    print("=" * 95)
    print(" 📊 PERFORMANCE REPORT — MULTI-TIMEFRAME DUAL SUPERTREND LIMIT SCALPER 📊 ".center(95))
    print("=" * 95)
    print(f"   • Starting Balance   : ${args.initial_balance:.2f} USDT")
    print(f"   • Ending Balance     : ${ending_balance:.2f} USDT")
    print(f"   • Net Profit         : ${m['net_profit']:+.2f} ({m['roi_pct']:+.2f}%)")
    print(f"   • Total Trades       : {m['total_trades']} (Longs: {m['long_trades']} | Shorts: {m['short_trades']})")
    print(f"   • Win Rate           : {m['win_rate']:.1f}% ({m['wins']} Wins / {m['losses']} Losses)")
    if m['long_trades'] > 0:
        print(f"     - Long Win Rate    : {m['long_win_rate']:.1f}%")
    if m['short_trades'] > 0:
        print(f"     - Short Win Rate   : {m['short_win_rate']:.1f}%")
    print(f"   • Profit Factor      : {m['profit_factor']:.2f}")
    print(f"   • Max Drawdown       : {m['max_dd_pct']:.1f}%")
    print(f"   • Avg Trade Hold     : {m['avg_bars_held']:.1f} bars (~{m['avg_bars_held'] * ltf_mins:.0f} minutes)")
    print(f"\n📡 ORDER RATE LIMIT & API METRICS:")
    print(f"   • Limit Orders Placed: {order_stats['orders_placed']:,}")
    print(f"   • Minute Resyncs     : {order_stats['orders_resynced']:,}")
    print(f"   • Orders Cancelled   : {order_stats['orders_cancelled']:,}")
    print(f"   • Orders Filled      : {order_stats['orders_filled']:,}")
    print(f"\n💸 FRICTION BREAKDOWN (Total Deductions: ${m['total_friction']:.2f}):")
    print(f"   • Exchange Fees      : ${m['total_fees']:.2f} (Maker 0.02% Entry + Taker 0.055% Exit)")
    print(f"   • Slippage Cost      : ${m['total_slip']:.2f}")
    print(f"   • 8-Hour Funding     : ${m['total_funding']:.2f}")
    print("=" * 95)

    if trades:
        tdf = pd.DataFrame(trades)
        print("\n🔍 RECENT TRADES SAMPLE:")
        cols = ['id', 'symbol', 'direction', 'entry_time', 'exit_time', 'entry_time_ist', 'exit_time_ist', 'net_pnl', 'ending_balance', 'exit_reason']
        available_cols = [c for c in cols if c in tdf.columns]
        print(tdf[available_cols].tail(10).to_string(index=False))

        print("\n📊 EXIT REASONS BREAKDOWN:")
        print(tdf['exit_reason'].value_counts().to_string())

        if args.export_csv:
            os.makedirs('backtest_results', exist_ok=True)
            csv_path = f"backtest_results/dual_supertrend_{args.ltf}_{args.direction}_{start_date_str}_{duration_days}d.csv"
            tdf.to_csv(csv_path, index=False)
            print(f"\n💾 Full trade log exported to: {csv_path}")


if __name__ == '__main__':
    main()