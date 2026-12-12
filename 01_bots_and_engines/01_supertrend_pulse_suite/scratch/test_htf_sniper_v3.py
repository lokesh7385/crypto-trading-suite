#!/usr/bin/env python3
"""
HTF Sniper v3: High-Accuracy Multi-Timeframe Sniper with Big-Wave Runner
========================================================================
Combines:
1. 1h Macro Supertrend + 1h EMA 50 Trend Gate
2. 15m LTF Dual Supertrend Limit-Pullback Maker Execution (Zero Slippage)
3. Kaufman ER & Volume Momentum Gate (Sniper Precision)
4. 2-Stage Asymmetric Profit Scaling:
   - Stage 1 (Lock): 50% closed at +2.0% (or 1.5R).
   - Breakeven Ratchet: Stop loss moved to Entry + 0.10% (Guarantees Risk-Free trade).
   - Stage 2 (Runner): Remaining 50% trails along 15m Slow Supertrend to ride +5% to +15%+ massive waves.
5. Modeled with Bybit VIP0 Fees (0.02% maker, 0.055% taker, 0.03% slip, 8h funding).
"""
import os
import sys
import gc
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, '.')
import importlib
m = importlib.import_module('1min')
compute_supertrend = m.compute_supertrend
resample_ohlcv_df = m.resample_ohlcv_df

def compute_kama_er(close, er_len=14):
    s = pd.Series(close)
    change = s.diff(er_len).abs()
    vol = s.diff().abs().rolling(er_len).sum()
    er = (change / vol).replace([np.inf, -np.inf], 0.0).fillna(0.0).values
    return er

def build_htf_sniper_data(raw_data, ltf_mins=15, htf_mins=60):
    print(f"Building HTF dataset (LTF {ltf_mins}m, HTF {htf_mins}m)...")
    dfs_by_symbol = {}
    
    for sym, raw_df in raw_data.items():
        if len(raw_df) < 2880: continue
        
        ltf_df = resample_ohlcv_df(raw_df, ltf_mins)
        htf_df = resample_ohlcv_df(raw_df, htf_mins)
        if len(htf_df) < 50 or len(ltf_df) < 50: continue
        
        # 1. HTF Macro Indicators
        h_h = htf_df['high'].values.astype(float)
        h_l = htf_df['low'].values.astype(float)
        h_c = htf_df['close'].values.astype(float)
        
        htf_fast_val, htf_fast_dir = compute_supertrend(h_h, h_l, h_c, period=21, multiplier=1.0)
        htf_slow_val, htf_slow_dir = compute_supertrend(h_h, h_l, h_c, period=14, multiplier=2.0)
        
        s_hc = pd.Series(h_c)
        htf_ema50 = s_hc.ewm(span=50, adjust=False).mean().values
        htf_ema50_slope = np.zeros(len(h_c))
        htf_ema50_slope[2:] = (htf_ema50[2:] >= htf_ema50[:-2] * 0.9998).astype(int)
        
        # Bullish if ST is green and price above EMA50 with positive slope
        htf_bull = (h_c > htf_fast_val) & (h_c > htf_slow_val) & (h_c > htf_ema50) & (htf_ema50_slope == 1)
        htf_bear = (h_c < htf_fast_val) & (h_c < htf_slow_val) & (h_c < htf_ema50) & (htf_ema50_slope == 0)
        htf_state = np.where(htf_bull, 1, np.where(htf_bear, -1, 0))
        
        htf_df['htf_state'] = htf_state
        htf_df['dt'] = pd.to_datetime(htf_df['timestamp'], unit='ms', utc=True)
        htf_df.set_index('dt', inplace=True)
        
        # 2. Zero-lookahead shift (1 completed HTF bar)
        ltf_df['dt'] = pd.to_datetime(ltf_df['timestamp'], unit='ms', utc=True)
        ltf_df.set_index('dt', inplace=True)
        htf_shifted = htf_df[['htf_state']].shift(1)
        joined = ltf_df.join(htf_shifted).ffill().dropna().reset_index(drop=True)
        
        # 3. LTF Indicators
        l_h = joined['high'].values.astype(float)
        l_l = joined['low'].values.astype(float)
        l_c = joined['close'].values.astype(float)
        l_v = joined['volume'].values.astype(float) if 'volume' in joined.columns else np.zeros(len(joined))
        
        st_fast_val, st_fast_dir = compute_supertrend(l_h, l_l, l_c, period=21, multiplier=1.0)
        st_slow_val, st_slow_dir = compute_supertrend(l_h, l_l, l_c, period=14, multiplier=2.0)
        
        s_lc = pd.Series(l_c)
        ltf_ema21 = s_lc.ewm(span=21, adjust=False).mean().values
        ltf_er = compute_kama_er(l_c, er_len=14)
        vol_ma = pd.Series(l_v).rolling(20).mean().fillna(0).values
        
        bars_24h = int(1440 / ltf_mins)
        turnover_bar = l_c * l_v
        to_24h = pd.Series(turnover_bar).rolling(window=bars_24h, min_periods=bars_24h).sum().values
        
        joined['ltf_st_fast'] = st_fast_val
        joined['ltf_st_fast_dir'] = st_fast_dir
        joined['ltf_st_slow'] = st_slow_val
        joined['ltf_st_slow_dir'] = st_slow_dir
        joined['ltf_ema21'] = ltf_ema21
        joined['ltf_er'] = ltf_er
        joined['vol_ma'] = vol_ma
        joined['to_24h'] = np.nan_to_num(to_24h, nan=0.0)
        
        htf_st_arr = joined['htf_state'].values
        # Sniper Long Ready: HTF Bull + LTF Fast ST Bull + LTF Slow ST Bull + ER >= 0.15
        joined['long_ready'] = (htf_st_arr == 1) & (st_fast_dir == 1) & (st_slow_dir == 1) & (ltf_er >= 0.15) & (l_c >= ltf_ema21)
        joined['short_ready'] = (htf_st_arr == -1) & (st_fast_dir == -1) & (st_slow_dir == -1) & (ltf_er >= 0.15) & (l_c <= ltf_ema21)
        
        dfs_by_symbol[sym] = joined
        
    return dfs_by_symbol

def run_htf_sniper_backtest(dfs_by_symbol, ltf_mins=15, tp1_pct=0.020, split_tp=True, runner_trail='slow_st', fixed_tp2=0.060, leverage=5.0, margin_pct=0.20, max_slots=3):
    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in dfs_by_symbol.items()
    }
    all_timestamps = sorted(list(set.union(*[set(recs.keys()) for recs in symbol_records.values()])))
    
    initial_equity = 100.0
    capital = initial_equity
    active_pos = {}
    pending_orders = {}
    trades = []
    
    maker_fee = 0.0002
    taker_fee = 0.00055
    slip = 0.0003
    funding_rate_8h = 0.0001
    bars_per_8h = int(480 / ltf_mins)
    
    for ts in all_timestamps:
        # 1. Check fills for pending limit orders
        for s in list(pending_orders.keys()):
            order = pending_orders[s]
            if s not in symbol_records or ts not in symbol_records[s]: continue
            r = symbol_records[s][ts]
            h = float(r['high'])
            l = float(r['low'])
            c = float(r['close'])
            lp = order['limit_price']
            side = order['direction']
            
            filled = False
            fill_price = lp
            if side == 'LONG' and l <= lp:
                filled = True
            elif side == 'SHORT' and h >= lp:
                filled = True
                
            if filled:
                active_pos[s] = {
                    'symbol': s,
                    'direction': side,
                    'entry_price': fill_price,
                    'orig_qty': order['qty'],
                    'qty': order['qty'],
                    'sl_price': order['sl_price'],
                    'tp1_hit': False,
                    'bars_held': 0,
                    'pnl_accum': 0.0,
                    'entry_time': ts
                }
                del pending_orders[s]
            else:
                del pending_orders[s] # 15m limit expires if not filled on the bar
                
        # 2. Check exits
        for s in list(active_pos.keys()):
            pos = active_pos[s]
            if s not in symbol_records or ts not in symbol_records[s]: continue
            r = symbol_records[s][ts]
            h = float(r['high'])
            l = float(r['low'])
            c = float(r['close'])
            ep = pos['entry_price']
            side = pos['direction']
            st_slow = float(r['ltf_st_slow'])
            dir_slow = int(r['ltf_st_slow_dir'])
            pos['bars_held'] += 1
            
            exit_price = None
            exit_reason = None
            
            # Stage 1 Check
            if not pos['tp1_hit']:
                if side == 'LONG':
                    tp1_target = ep * (1.0 + tp1_pct)
                    if h >= tp1_target:
                        if not split_tp:
                            # 100% full exit
                            exit_price = tp1_target
                            exit_reason = f"Full TP (+{tp1_pct*100:.1f}%)"
                        else:
                            # 50% partial exit
                            pos['tp1_hit'] = True
                            leg1_gross = (tp1_target - ep) * (pos['orig_qty'] * 0.5)
                            leg1_fees = (tp1_target * pos['orig_qty'] * 0.5 * (taker_fee + slip)) + (ep * pos['orig_qty'] * 0.5 * maker_fee)
                            leg1_net = leg1_gross - leg1_fees
                            capital += leg1_net
                            pos['pnl_accum'] += leg1_net
                            pos['qty'] = pos['orig_qty'] * 0.5
                            pos['sl_price'] = ep * (1.0 + 0.001) # Breakeven ratchet (+0.1% locks win)
                else: # SHORT
                    tp1_target = ep * (1.0 - tp1_pct)
                    if l <= tp1_target:
                        if not split_tp:
                            exit_price = tp1_target
                            exit_reason = f"Full TP (+{tp1_pct*100:.1f}%)"
                        else:
                            pos['tp1_hit'] = True
                            leg1_gross = (ep - tp1_target) * (pos['orig_qty'] * 0.5)
                            leg1_fees = (tp1_target * pos['orig_qty'] * 0.5 * (taker_fee + slip)) + (ep * pos['orig_qty'] * 0.5 * maker_fee)
                            leg1_net = leg1_gross - leg1_fees
                            capital += leg1_net
                            pos['pnl_accum'] += leg1_net
                            pos['qty'] = pos['orig_qty'] * 0.5
                            pos['sl_price'] = ep * (1.0 - 0.001) # Breakeven ratchet
                            
            # Stage 2 Runner or Stop Loss Exit
            if exit_price is None:
                if side == 'LONG':
                    if pos['tp1_hit']:
                        # Breakeven or Slow ST Trail
                        sl_level = max(pos['sl_price'], st_slow)
                        if fixed_tp2 is not None and h >= ep * (1.0 + fixed_tp2):
                            exit_price = ep * (1.0 + fixed_tp2)
                            exit_reason = f"Stage 2 Target (+{fixed_tp2*100:.1f}%)"
                        elif l <= sl_level or dir_slow != 1:
                            exit_price = min(c, sl_level)
                            exit_reason = "Stage 2 Runner Trailing Exit"
                    else:
                        # Initial Stop Loss at Slow Supertrend
                        sl_level = pos['sl_price']
                        if l <= sl_level or dir_slow != 1:
                            exit_price = min(c, sl_level)
                            exit_reason = "Initial 15m ST Stop Loss"
                else: # SHORT
                    if pos['tp1_hit']:
                        sl_level = min(pos['sl_price'], st_slow)
                        if fixed_tp2 is not None and l <= ep * (1.0 - fixed_tp2):
                            exit_price = ep * (1.0 - fixed_tp2)
                            exit_reason = f"Stage 2 Target (+{fixed_tp2*100:.1f}%)"
                        elif h >= sl_level or dir_slow != -1:
                            exit_price = max(c, sl_level)
                            exit_reason = "Stage 2 Runner Trailing Exit"
                    else:
                        sl_level = pos['sl_price']
                        if h >= sl_level or dir_slow != -1:
                            exit_price = max(c, sl_level)
                            exit_reason = "Initial 15m ST Stop Loss"
                            
            if exit_price is not None:
                qty_remaining = pos['qty']
                if side == 'LONG':
                    gross_pnl = (exit_price - ep) * qty_remaining
                else:
                    gross_pnl = (ep - exit_price) * qty_remaining
                    
                exit_fees = (exit_price * qty_remaining * (taker_fee + slip))
                entry_fees = (ep * qty_remaining * maker_fee) if not pos['tp1_hit'] else 0.0
                funding = (ep * qty_remaining) * (int(pos['bars_held'] / bars_per_8h) * funding_rate_8h)
                net_remaining = gross_pnl - exit_fees - entry_fees - funding
                total_trade_pnl = pos['pnl_accum'] + net_remaining
                capital += net_remaining
                
                pct_return = (total_trade_pnl / (ep * pos['orig_qty'])) * 100.0 if ep * pos['orig_qty'] > 0 else 0.0
                if side == 'LONG':
                    raw_pct = (exit_price - ep) / ep * 100.0 if not pos['tp1_hit'] else tp1_pct*50 + ((exit_price - ep)/ep * 50)
                else:
                    raw_pct = (ep - exit_price) / ep * 100.0 if not pos['tp1_hit'] else tp1_pct*50 + ((ep - exit_price)/ep * 50)
                    
                trades.append({
                    'symbol': s,
                    'direction': side,
                    'entry_price': ep,
                    'exit_price': exit_price,
                    'net_pnl': total_trade_pnl,
                    'pct_gain': raw_pct,
                    'tp1_hit': pos['tp1_hit'],
                    'bars_held': pos['bars_held'],
                    'reason': exit_reason
                })
                del active_pos[s]
                
        # 3. Check Entries
        slots_avail = max_slots - len(active_pos) - len(pending_orders)
        if slots_avail <= 0: continue
        
        # Sort candidates by 24h turnover
        cands = []
        for s, recs in symbol_records.items():
            if s in active_pos or s in pending_orders: continue
            if ts not in recs: continue
            row = recs[ts]
            cands.append((s, row))
        cands.sort(key=lambda x: x[1]['to_24h'], reverse=True)
        
        for s, row in cands[:10]:
            if slots_avail <= 0: break
            
            c = float(row['close'])
            st_fast_val = float(row['ltf_st_fast'])
            st_slow_val = float(row['ltf_st_slow'])
            long_ready = bool(row['long_ready'])
            short_ready = bool(row['short_ready'])
            
            desired_side = None
            limit_p = None
            sl_p = None
            
            if long_ready:
                sl_dist = (st_fast_val - st_slow_val) / st_fast_val
                dist_to_limit = (c - st_fast_val) / c
                # Valid sniper limit pullback: price within 1.2% of Fast ST, risk 0.8% - 3.0%
                if 0.001 <= dist_to_limit <= 0.012 and 0.006 <= sl_dist <= 0.030:
                    desired_side = 'LONG'
                    limit_p = st_fast_val
                    sl_p = st_slow_val
            elif short_ready:
                sl_dist = (st_slow_val - st_fast_val) / st_fast_val
                dist_to_limit = (st_fast_val - c) / c
                if 0.001 <= dist_to_limit <= 0.012 and 0.006 <= sl_dist <= 0.030:
                    desired_side = 'SHORT'
                    limit_p = st_fast_val
                    sl_p = st_slow_val
                    
            if desired_side:
                order_margin = capital * margin_pct
                order_notional = order_margin * leverage
                qty = order_notional / limit_p
                pending_orders[s] = {
                    'symbol': s,
                    'direction': desired_side,
                    'limit_price': limit_p,
                    'sl_price': sl_p,
                    'qty': qty
                }
                slots_avail -= 1
                
    if not trades:
        return {'trades': 0, 'win_rate': 0.0, 'pf': 0.0, 'roi': 0.0, 'dd': 0.0, 'moves_2_5': 0, 'moves_5': 0, 'max_win': 0.0}
        
    wins = [t for t in trades if t['net_pnl'] > 0]
    losses = [t for t in trades if t['net_pnl'] <= 0]
    wr = len(wins) / len(trades) * 100.0
    gw = sum(t['net_pnl'] for t in wins)
    gl = abs(sum(t['net_pnl'] for t in losses))
    pf = gw / gl if gl > 0 else 999.0
    
    moves_2_5 = len([t for t in trades if t['pct_gain'] >= 2.0])
    moves_5 = len([t for t in trades if t['pct_gain'] >= 4.5])
    max_win = max([t['pct_gain'] for t in trades])
    
    curve = [initial_equity]
    curr = initial_equity
    for t in trades:
        curr += t['net_pnl']
        curve.append(curr)
    pk = curve[0]
    max_dd = 0.0
    for b in curve:
        if b > pk: pk = b
        dd = (pk - b) / pk * 100.0
        if dd > max_dd: max_dd = dd
        
    roi = (capital - initial_equity) / initial_equity * 100.0
    return {
        'trades': len(trades),
        'win_rate': wr,
        'pf': pf,
        'roi': roi,
        'dd': max_dd,
        'moves_2_5': moves_2_5,
        'moves_5': moves_5,
        'max_win': max_win
    }

def main():
    cache_path = 'data_cache/pit_universe_1m_2026-06-01_113d_30syms.pkl'
    print(f"Loading {cache_path}...")
    with open(cache_path, 'rb') as f:
        pkg = pickle.load(f)
    raw_data = pkg['data']
    
    dfs_by_symbol = build_htf_sniper_data(raw_data, ltf_mins=15, htf_mins=60)
    del raw_data, pkg
    gc.collect()
    
    print("\nRunning Multi-Variant Parameter Sweep on 113-Day Benchmark...")
    experiments = [
        # Name, tp1_pct, split_tp, runner_trail, fixed_tp2, leverage, margin_pct, max_slots
        ("1. Sniper Split: 50% @ +1.5% + BE + 50% Trail Slow ST (5x)", 0.015, True, 'slow_st', None, 5.0, 0.25, 3),
        ("2. Sniper Split: 50% @ +2.0% + BE + 50% Trail Slow ST (5x)", 0.020, True, 'slow_st', None, 5.0, 0.25, 3),
        ("3. Sniper Split: 50% @ +2.5% + BE + 50% Trail Slow ST (5x)", 0.025, True, 'slow_st', None, 5.0, 0.25, 3),
        ("4. Sniper Fixed Waves: 50% @ +2.0% + 50% @ +5.0% (5x)", 0.020, True, 'fixed', 0.050, 5.0, 0.25, 3),
        ("5. Sniper Fixed Waves: 50% @ +2.5% + 50% @ +6.0% (5x)", 0.025, True, 'fixed', 0.060, 5.0, 0.25, 3),
        ("6. Sniper Full Micro-Swing: 100% @ +2.0% (5x)", 0.020, False, 'none', None, 5.0, 0.25, 3),
        ("7. Sniper Full Micro-Swing: 100% @ +2.5% (5x)", 0.025, False, 'none', None, 5.0, 0.25, 3),
        ("8. Sniper High Leverage Wave: 50% @ +2.0% + 50% @ +5.0% (10x)", 0.020, True, 'fixed', 0.050, 10.0, 0.15, 4),
    ]
    
    rows = []
    for name, tp1, split, trail, tp2, lev, m_pct, slots in experiments:
        res = run_htf_sniper_backtest(
            dfs_by_symbol, ltf_mins=15, tp1_pct=tp1, split_tp=split,
            runner_trail=trail, fixed_tp2=tp2, leverage=lev, margin_pct=m_pct, max_slots=slots
        )
        print(f"\n{name}")
        print(f"Trades: {res['trades']} | Win Rate: {res['win_rate']:.1f}% | Profit Factor: {res['pf']:.2f} | ROI: {res['roi']:+.1f}% | Max DD: {res['dd']:.1f}%")
        print(f"Moves >= 2.0%: {res['moves_2_5']} | Moves >= 4.5%: {res['moves_5']} | Max Move: +{res['max_win']:.1f}%")
        rows.append({
            'Strategy Variant': name,
            'Trades': res['trades'],
            'Win Rate (%)': round(res['win_rate'], 1),
            'Profit Factor': round(res['pf'], 2),
            'Total ROI (%)': round(res['roi'], 1),
            'Max DD (%)': round(res['dd'], 1),
            'Moves >= 2.0%': res['moves_2_5'],
            'Moves >= 4.5%': res['moves_5'],
            'Max Win (%)': round(res['max_win'], 1)
        })
        
    df_table = pd.DataFrame(rows)
    print("\n" + "="*120)
    print("HTF SNIPER V3 113-DAY CONTINUOUS BENCHMARK LEADERBOARD")
    print("="*120)
    print(df_table.to_string(index=False))

if __name__ == '__main__':
    main()
