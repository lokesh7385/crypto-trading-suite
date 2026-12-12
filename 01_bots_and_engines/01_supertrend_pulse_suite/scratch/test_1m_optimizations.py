import pickle, sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from datetime import datetime, timezone
import importlib

from scratch.test_timeframes import resample_ohlcv
m = importlib.import_module('1min')
compute_supertrend = m.compute_supertrend
calculate_scalping_metrics = m.calculate_scalping_metrics

with open('data_cache/pit_universe_1m_2026-08-01_14d_20syms.pkl', 'rb') as f:
    bundle = pickle.load(f)
universe_raw = bundle['data']

def test_1m_setup(
    htf_mins=5,
    min_sl_dist_pct=0.0,
    tp_mult=None,
    be_mult=None,
    cooldown_bars=0,
    direction='both'
):
    dfs_by_symbol = {}
    for sym, raw_df in universe_raw.items():
        if len(raw_df) < 1440:
            continue
        
        ltf_df = raw_df.copy()
        htf_df = resample_ohlcv(raw_df, htf_mins)
        if len(htf_df) < 30 or len(ltf_df) < 30:
            continue
            
        h_h = htf_df['high'].values.astype(float)
        h_l = htf_df['low'].values.astype(float)
        h_c = htf_df['close'].values.astype(float)
        htf_fast_val, htf_fast_dir = compute_supertrend(h_h, h_l, h_c, period=21, multiplier=1.0)
        htf_slow_val, htf_slow_dir = compute_supertrend(h_h, h_l, h_c, period=14, multiplier=2.0)
        
        is_strong_bull = (h_c > htf_fast_val) & (h_c > htf_slow_val)
        is_strong_bear = (h_c < htf_fast_val) & (h_c < htf_slow_val)
        htf_state = np.where(is_strong_bull, 1, np.where(is_strong_bear, -1, 0))
        
        htf_df['htf_state'] = htf_state
        htf_df['dt'] = pd.to_datetime(htf_df['timestamp'], unit='ms', utc=True)
        htf_df.set_index('dt', inplace=True)
        
        ltf_df['dt'] = pd.to_datetime(ltf_df['timestamp'], unit='ms', utc=True)
        ltf_df.set_index('dt', inplace=True)
        htf_shifted = htf_df[['htf_state']].shift(1)
        joined = ltf_df.join(htf_shifted).ffill().dropna().reset_index(drop=True)
        
        l_h = joined['high'].values.astype(float)
        l_l = joined['low'].values.astype(float)
        l_c = joined['close'].values.astype(float)
        l_v = joined['volume'].values.astype(float)
        
        st_fast_val, st_fast_dir = compute_supertrend(l_h, l_l, l_c, period=21, multiplier=1.0)
        st_slow_val, st_slow_dir = compute_supertrend(l_h, l_l, l_c, period=14, multiplier=2.0)
        
        joined['ltf_st_fast'] = st_fast_val
        joined['ltf_st_fast_dir'] = st_fast_dir
        joined['ltf_st_slow'] = st_slow_val
        joined['ltf_st_slow_dir'] = st_slow_dir
        
        bars_24h = 1440
        s_close = pd.Series(l_c)
        chg_24h = s_close.pct_change(periods=bars_24h).values * 100.0
        turnover_bar = l_c * l_v
        to_24h = pd.Series(turnover_bar).rolling(window=bars_24h, min_periods=bars_24h).sum().values
        
        joined['chg_24h'] = np.nan_to_num(chg_24h, nan=0.0)
        joined['to_24h'] = np.nan_to_num(to_24h, nan=0.0)
        
        htf_st_arr = joined['htf_state'].values
        joined['long_ready'] = (htf_st_arr == 1) & (st_fast_dir == 1) & (st_slow_dir == 1)
        joined['short_ready'] = (htf_st_arr == -1) & (st_fast_dir == -1) & (st_slow_dir == -1)
        
        dfs_by_symbol[sym] = joined

    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in dfs_by_symbol.items()
    }
    
    all_timestamps = sorted(list(set.union(*[set(recs.keys()) for recs in symbol_records.values()])))
    start_ms = int(datetime(2026, 8, 1, tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(datetime(2026, 8, 15, tzinfo=timezone.utc).timestamp() * 1000)
    
    initial_equity = 10.0
    current_balance = initial_equity
    active_positions = {}
    pending_orders = {}
    last_exit_ts = {}
    executed_trades = []
    
    maker_fee_rate = 0.0002
    taker_fee_rate = 0.00055
    normal_slippage = 0.0002
    sl_slippage = 0.0005
    funding_rate_8h = 0.0001
    bars_per_8h = 480
    leverage = 10.0
    margin_pct = 0.10
    min_margin = 5.0 / leverage
    min_notional = 5.0
    max_notional = 500.0
    max_trades = 3
    
    current_candidates = []
    last_poll_ts = None

    def process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate):
        nonlocal current_balance
        entry_price = pos['entry_price']
        order_notional = pos['order_notional']
        qty = pos['qty']
        bars_held = pos['bars_held']
        side = pos['direction']

        entry_fee = order_notional * maker_fee_rate
        exit_notional = exit_price * qty
        exit_fee = exit_notional * taker_fee_rate
        total_fees = entry_fee + exit_fee

        total_slippage = exit_notional * exit_slip_rate
        funding_drag = order_notional * (int(bars_held / bars_per_8h) * funding_rate_8h)
        total_friction = total_fees + total_slippage + funding_drag

        if side == 'LONG':
            gross_pnl = (exit_price - entry_price) * qty
        else:
            gross_pnl = (entry_price - exit_price) * qty

        net_pnl = gross_pnl - total_friction
        return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

        current_balance += net_pnl
        cum_roi_pct = ((current_balance - initial_equity) / initial_equity) * 100.0
        last_exit_ts[pos['symbol']] = ts

        executed_trades.append({
            'symbol': pos['symbol'],
            'direction': side,
            'entry_time': datetime.fromtimestamp(pos['entry_time'] / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M'),
            'exit_time': datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M'),
            'entry_price': entry_price,
            'exit_price': exit_price,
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

    def check_and_exit_position(sym, row, ts):
        pos = active_positions[sym]
        o_price = float(row['open'])
        c_price = float(row['close'])
        h_price = float(row['high'])
        l_price = float(row['low'])
        htf_st = int(row['htf_state'])
        ltf_slow_val = float(row['ltf_st_slow'])

        pos['bars_held'] += 1
        entry_price = pos['entry_price']
        side = pos['direction']
        cat_sl = pos['catastrophic_sl']
        risk_dist = pos['risk_dist']

        # Breakeven ratchet
        if be_mult is not None and not pos['be_active']:
            be_target = entry_price + (risk_dist * be_mult) if side == 'LONG' else entry_price - (risk_dist * be_mult)
            if (side == 'LONG' and h_price >= be_target) or (side == 'SHORT' and l_price <= be_target):
                pos['be_active'] = True

        exit_price = None
        exit_reason = None
        exit_slip_rate = normal_slippage

        # TP
        if tp_mult is not None and pos.get('tp_price') is not None:
            if side == 'LONG' and h_price >= pos['tp_price']:
                exit_price = pos['tp_price'] * (1.0 - normal_slippage)
                exit_reason = f'Take Profit Hit (1:{tp_mult})'
            elif side == 'SHORT' and l_price <= pos['tp_price']:
                exit_price = pos['tp_price'] * (1.0 + normal_slippage)
                exit_reason = f'Take Profit Hit (1:{tp_mult})'

        # Breakeven exit
        if exit_price is None and pos['be_active']:
            be_sl = entry_price * 1.0005 if side == 'LONG' else entry_price * 0.9995
            if side == 'LONG' and l_price <= be_sl:
                exit_price = min(o_price, be_sl) * (1.0 - normal_slippage)
                exit_reason = 'Breakeven Exit'
            elif side == 'SHORT' and h_price >= be_sl:
                exit_price = max(o_price, be_sl) * (1.0 + normal_slippage)
                exit_reason = 'Breakeven Exit'

        if exit_price is None:
            if side == 'LONG':
                if l_price <= cat_sl:
                    exit_slip_rate = sl_slippage
                    exit_price = min(o_price, cat_sl) * (1.0 - sl_slippage)
                    exit_reason = 'Catastrophic Stop (-3.0%)'
                elif htf_st != 1:
                    exit_price = c_price * (1.0 - normal_slippage)
                    exit_reason = 'HTF Macro Invalidation'
                elif c_price < ltf_slow_val:
                    exit_price = c_price * (1.0 - normal_slippage)
                    exit_reason = 'LTF Slow Supertrend Trailing Exit'
            else:
                if h_price >= cat_sl:
                    exit_slip_rate = sl_slippage
                    exit_price = max(o_price, cat_sl) * (1.0 + sl_slippage)
                    exit_reason = 'Catastrophic Stop (-3.0%)'
                elif htf_st != -1:
                    exit_price = c_price * (1.0 + normal_slippage)
                    exit_reason = 'HTF Macro Invalidation'
                elif c_price > ltf_slow_val:
                    exit_price = c_price * (1.0 + normal_slippage)
                    exit_reason = 'LTF Slow Supertrend Trailing Exit'

        if exit_price is not None:
            process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate)
            del active_positions[sym]

    for ts in all_timestamps:
        if ts < start_ms:
            continue
        if ts > end_ms and len(active_positions) == 0:
            break

        for active_sym in list(active_positions.keys()):
            sym_dict = symbol_records.get(active_sym)
            if sym_dict is not None and ts in sym_dict:
                row = sym_dict[ts]
                check_and_exit_position(active_sym, row, ts)
                if current_balance < 2.0:
                    break

        if current_balance < 2.0:
            break

        # PIT Discovery every 15 mins
        minute_of_day = (ts // (60 * 1000)) % (24 * 60)
        if (minute_of_day % 15 == 0) or last_poll_ts is None:
            last_poll_ts = ts
            candidates = []
            for sym, recs in symbol_records.items():
                if ts not in recs:
                    continue
                r = recs[ts]
                to24 = float(r.get('to_24h', 0.0))
                chg24 = float(r.get('chg_24h', 0.0))
                if to24 >= 3_000_000.0:
                    candidates.append((sym, chg24, to24))

            candidates.sort(key=lambda x: x[1], reverse=True)
            current_candidates = [x[0] for x in candidates[:10]]

        # Fill check
        for sym in list(pending_orders.keys()):
            order = pending_orders[sym]
            sym_dict = symbol_records.get(sym)
            if sym_dict is None or ts not in sym_dict:
                del pending_orders[sym]
                continue

            row = sym_dict[ts]
            o_price = float(row['open'])
            h_price = float(row['high'])
            l_price = float(row['low'])
            limit_price = order['limit_price']
            side = order['direction']

            htf_st = int(row['htf_state'])
            fast_dir = int(row['ltf_st_fast_dir'])
            slow_dir = int(row['ltf_st_slow_dir'])

            is_valid = (side == 'LONG' and htf_st == 1 and fast_dir == 1 and slow_dir == 1) or \
                       (side == 'SHORT' and htf_st == -1 and fast_dir == -1 and slow_dir == -1)

            if not is_valid or sym not in current_candidates:
                del pending_orders[sym]
                continue

            filled = False
            fill_price = None

            if side == 'LONG' and l_price <= limit_price:
                fill_price = limit_price
                filled = True
            elif side == 'SHORT' and h_price >= limit_price:
                fill_price = limit_price
                filled = True

            if filled:
                st_slow_val = float(row['ltf_st_slow'])
                risk_dist = abs(fill_price - st_slow_val)
                risk_pct = (risk_dist / fill_price) * 100.0

                if risk_pct < min_sl_dist_pct:
                    # Cancel order if SL distance is too small (eaten by friction)
                    del pending_orders[sym]
                    continue

                order_notional = order['order_notional']
                qty = order_notional / fill_price if fill_price > 0 else 0.0
                cat_sl = fill_price * (1.0 - 0.03) if side == 'LONG' else fill_price * (1.0 + 0.03)
                
                tp_price = None
                if tp_mult is not None and risk_dist > 0:
                    tp_price = fill_price + (risk_dist * tp_mult) if side == 'LONG' else fill_price - (risk_dist * tp_mult)

                active_positions[sym] = {
                    'symbol': sym,
                    'direction': side,
                    'entry_price': fill_price,
                    'entry_time': ts,
                    'margin_locked': order['margin_locked'],
                    'order_notional': order_notional,
                    'qty': qty,
                    'catastrophic_sl': cat_sl,
                    'tp_price': tp_price,
                    'risk_dist': risk_dist,
                    'be_active': False,
                    'bars_held': 0
                }
                del pending_orders[sym]

        # Order placement
        if start_ms <= ts <= end_ms:
            if current_balance < max(2.0, min_margin):
                break

            total_committed = len(active_positions) + len(pending_orders)

            for target_sym in current_candidates:
                if total_committed >= max_trades:
                    break
                if target_sym in active_positions:
                    continue

                if cooldown_bars > 0 and target_sym in last_exit_ts:
                    bars_since = (ts - last_exit_ts[target_sym]) // (60 * 1000)
                    if bars_since < cooldown_bars:
                        continue

                sym_dict = symbol_records.get(target_sym)
                if sym_dict is None or ts not in sym_dict:
                    continue

                row = sym_dict[ts]
                long_ready = bool(row['long_ready'])
                short_ready = bool(row['short_ready'])
                st_fast_val = float(row['ltf_st_fast'])

                desired_side = None
                if direction in ['both', 'long'] and long_ready:
                    desired_side = 'LONG'
                elif direction in ['both', 'short'] and short_ready:
                    desired_side = 'SHORT'

                if desired_side is None:
                    if target_sym in pending_orders:
                        del pending_orders[target_sym]
                    continue

                margin_locked = min(max(min_margin, current_balance * margin_pct), current_balance * 0.90)
                order_notional = min(margin_locked * leverage, max_notional)
                if order_notional < min_notional:
                    continue

                pending_orders[target_sym] = {
                    'symbol': target_sym,
                    'direction': desired_side,
                    'limit_price': st_fast_val,
                    'margin_locked': margin_locked,
                    'order_notional': order_notional,
                    'placed_time': ts
                }

    return calculate_scalping_metrics(executed_trades, initial_equity, current_balance)

if __name__ == '__main__':
    print("\n--- Testing 1m Setups with Minimum Stop Distance, Cooldown & Targets ---")
    tests = [
        ("1m HTF 5m (Pure Trail Baseline)", dict(htf_mins=5, min_sl_dist_pct=0.0, tp_mult=None, be_mult=None, cooldown_bars=0, direction='both')),
        ("1m HTF 15m (Pure Trail)", dict(htf_mins=15, min_sl_dist_pct=0.0, tp_mult=None, be_mult=None, cooldown_bars=0, direction='both')),
        ("1m HTF 30m (Pure Trail)", dict(htf_mins=30, min_sl_dist_pct=0.0, tp_mult=None, be_mult=None, cooldown_bars=0, direction='both')),
        ("1m HTF 15m + MinSL 0.3% + Cooldown 15m", dict(htf_mins=15, min_sl_dist_pct=0.3, tp_mult=None, be_mult=None, cooldown_bars=15, direction='both')),
        ("1m HTF 15m + MinSL 0.5% + Cooldown 15m", dict(htf_mins=15, min_sl_dist_pct=0.5, tp_mult=None, be_mult=None, cooldown_bars=15, direction='both')),
        ("1m HTF 15m + MinSL 0.4% + TP 1.5 + BE 1.0", dict(htf_mins=15, min_sl_dist_pct=0.4, tp_mult=1.5, be_mult=1.0, cooldown_bars=15, direction='both')),
        ("1m HTF 30m + MinSL 0.4% + TP 1.5 + BE 1.0", dict(htf_mins=30, min_sl_dist_pct=0.4, tp_mult=1.5, be_mult=1.0, cooldown_bars=15, direction='both')),
        ("1m HTF 30m (Long Only) + MinSL 0.4% + TP 1.5 + BE 1.0", dict(htf_mins=30, min_sl_dist_pct=0.4, tp_mult=1.5, be_mult=1.0, cooldown_bars=15, direction='long')),
    ]

    for label, kw in tests:
        res = test_1m_setup(**kw)
        print(f"{label:50s} | Net: {res['net_profit']:+6.2f} ({res['roi_pct']:+6.1f}%) | WR: {res['win_rate']:4.1f}% | PF: {res['profit_factor']:4.2f} | DD: {res['max_dd_pct']:4.1f}% | Trades: {res['total_trades']:4d} | Friction: ${res['total_friction']:.2f}")

