#!/usr/bin/env python3
import os
import sys
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scratch.test_dual_triple_supertrend_top3 import compute_supertrend, resample_df

def load_universe(tf_mins=15):
    cache_path = 'data_cache/pit_universe_1m_2026-06-01_90d_30syms.pkl'
    with open(cache_path, 'rb') as f:
        data = pickle.load(f)['data']

    processed = {}
    bars_24h = int(1440 / tf_mins)

    for sym, df_1m in data.items():
        if len(df_1m) < 2000:
            continue
        df = resample_df(df_1m, tf_mins)
        if len(df) < 500:
            continue

        c = df['close'].values.astype(float)
        h = df['high'].values.astype(float)
        l = df['low'].values.astype(float)
        o = df['open'].values.astype(float)
        ts = df['timestamp'].values

        ret_24h = pd.Series(c).pct_change(periods=bars_24h).values * 100.0
        ema50 = pd.Series(c).ewm(span=50).mean().values

        st1_val, st1_dir = compute_supertrend(h, l, c, period=21, multiplier=1.0)
        st2_val, st2_dir = compute_supertrend(h, l, c, period=14, multiplier=2.0)
        st3_val, st3_dir = compute_supertrend(h, l, c, period=12, multiplier=2.5)

        dual_green = (st1_dir == 1) & (st2_dir == 1)
        dual_trigger = dual_green & (~np.roll(dual_green, 1))
        dual_trigger[0] = False

        triple_green = (st1_dir == 1) & (st2_dir == 1) & (st3_dir == 1)
        triple_trigger = triple_green & (~np.roll(triple_green, 1))
        triple_trigger[0] = False

        processed[sym] = {
            'df': df, 'ts': ts, 'open': o, 'high': h, 'low': l, 'close': c,
            'ret_24h': ret_24h, 'ema50': ema50,
            'st1_val': st1_val, 'st1_dir': st1_dir,
            'st2_val': st2_val, 'st2_dir': st2_dir,
            'st3_val': st3_val, 'st3_dir': st3_dir,
            'dual_trigger': dual_trigger,
            'triple_trigger': triple_trigger,
        }
    return processed, bars_24h

def test_variants(tf_mins=15):
    p_data, b24 = load_universe(tf_mins=tf_mins)
    symbols = list(p_data.keys())
    all_ts = set()
    for s in symbols:
        all_ts.update(p_data[s]['ts'])
    master_ts = sorted(list(all_ts))
    ts_indices = {s: {t: i for i, t in enumerate(p_data[s]['ts'])} for s in symbols}

    for min_gain in [0.0, 10.0]:
        for exit_m in ['trail_st1', 'fixed_pct_2.0', 'fixed_1.5rr']:
            for st_type in ['dual', 'triple']:
                initial_capital = 10000.0
                equity = initial_capital
                active_pos = {}
                trades = []
                warmup = b24 + 60
                
                for t_step in range(warmup, len(master_ts) - 2):
                    cur_ts = master_ts[t_step]
                    closed = []
                    for sym, pos in active_pos.items():
                        s_data = p_data[sym]
                        idx = ts_indices[sym].get(cur_ts)
                        if idx is None: continue
                        cur_h = s_data['high'][idx]
                        cur_l = s_data['low'][idx]
                        cur_c = s_data['close'][idx]
                        entry_p = pos['entry_price']
                        bars_held = idx - pos['entry_idx']
                        
                        exit_trig = False
                        exit_p = cur_c
                        
                        if exit_m == 'trail_st1':
                            st1_v = s_data['st1_val'][idx]
                            st1_d = s_data['st1_dir'][idx]
                            if cur_l <= st1_v or st1_d == -1:
                                exit_trig = True
                                exit_p = min(cur_c, st1_v)
                        elif exit_m == 'fixed_pct_2.0':
                            tp_p = entry_p * 1.025
                            sl_p = entry_p * 0.975
                            if cur_h >= tp_p:
                                exit_trig = True; exit_p = tp_p
                            elif cur_l <= sl_p:
                                exit_trig = True; exit_p = sl_p
                        elif exit_m == 'fixed_1.5rr':
                            if cur_h >= pos['tp_price']:
                                exit_trig = True; exit_p = pos['tp_price']
                            elif cur_l <= pos['sl_price']:
                                exit_trig = True; exit_p = pos['sl_price']
                        
                        if bars_held >= 96 and not exit_trig:
                            exit_trig = True; exit_p = cur_c
                            
                        if exit_trig:
                            raw_ret = (exit_p - entry_p) / entry_p
                            net_ret = raw_ret - 0.0017 # fees + slippage
                            pnl = pos['position_size'] * net_ret
                            equity += pnl
                            trades.append(net_ret)
                            closed.append(sym)
                    
                    for sym in closed:
                        del active_pos[sym]
                        
                    if len(active_pos) >= 3:
                        continue
                        
                    # find candidates
                    gains = []
                    for s in symbols:
                        if s in active_pos: continue
                        idx = ts_indices[s].get(cur_ts)
                        if idx is not None:
                            g = p_data[s]['ret_24h'][idx]
                            if not np.isnan(g) and g >= min_gain:
                                gains.append((s, g, idx))
                    if not gains: continue
                    gains.sort(key=lambda x: x[1], reverse=True)
                    for cand, g, idx_c in gains[:3]:
                        if len(active_pos) >= 3: break
                        trig = p_data[cand]['dual_trigger'][idx_c] if st_type == 'dual' else p_data[cand]['triple_trigger'][idx_c]
                        if trig:
                            exec_t = t_step + 1
                            if exec_t >= len(master_ts): break
                            e_ts = master_ts[exec_t]
                            e_idx = ts_indices[cand].get(e_ts)
                            if e_idx is None: continue
                            ep = p_data[cand]['open'][e_idx]
                            sl_val = p_data[cand]['st2_val'][idx_c]
                            sl_p = max(sl_val, ep * 0.965)
                            sl_p = min(sl_p, ep * 0.995)
                            tp_p = ep + 1.5 * (ep - sl_p)
                            active_pos[cand] = {
                                'entry_time': e_ts, 'entry_idx': e_idx, 'entry_price': ep,
                                'position_size': equity * 0.20,
                                'sl_price': sl_p, 'tp_price': tp_p
                            }
                
                n = len(trades)
                if n > 0:
                    tr = np.array(trades)
                    wr = (tr > 0).mean() * 100
                    gw = tr[tr > 0].sum()
                    gl = abs(tr[tr <= 0].sum())
                    pf = gw / gl if gl > 0 else 0
                    roi = (equity - initial_capital) / initial_capital * 100
                    print(f"TF={tf_mins}m | Gain>{min_gain}% | {st_type:<6} | Exit={exit_m:<15} | Trades={n:>4} | WR={wr:>4.1f}% | PF={pf:>4.2f} | ROI={roi:>+5.1f}%")

if __name__ == '__main__':
    test_variants(15)
    test_variants(5)
