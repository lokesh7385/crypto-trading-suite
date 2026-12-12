import pickle, time, sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from datetime import datetime, timezone
import importlib
mod = importlib.import_module("15_min")
compute_af_pulse_indicators = mod.compute_af_pulse_indicators
compute_psar = mod.compute_psar
calculate_metrics = mod.calculate_metrics

# Load cached 30-day and 14-day datasets
with open('data_cache/pit_universe_5m_2026-08-01_30d_80syms.pkl', 'rb') as f:
    bundle_30d = pickle.load(f)
universe_raw_30d = bundle_30d['data']

with open('data_cache/pit_universe_5m_2026-08-01_14d_80syms.pkl', 'rb') as f:
    bundle_14d = pickle.load(f)
universe_raw_14d = bundle_14d['data']

def build_indicators_with_filters(raw_data, pending_max_bars=12, atr_clearance=0.15, rsi_max=75.0, slope_filter=True):
    processed = {}
    for sym, df in raw_data.items():
        if len(df) < 288:
            continue
        d = compute_af_pulse_indicators(df.copy())
        close = d['close'].values.astype(float)
        high = d['high'].values.astype(float)
        low = d['low'].values.astype(float)
        open_p = d['open'].values.astype(float)
        vol = d['volume'].values.astype(float) if 'volume' in d.columns else np.zeros(len(d))
        n = len(d)

        s_close = pd.Series(close)
        ema50 = s_close.ewm(span=50, adjust=False).mean().values
        atr = d['atr'].values
        flip_up = d['flip_up'].values
        flip_dn = d['flip_dn'].values
        dir_arr = d['dir'].values

        # RSI 14
        delta = s_close.diff()
        gain = (delta.where(delta > 0, 0)).ewm(alpha=1/14, adjust=False).mean()
        loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/14, adjust=False).mean()
        rs = gain / (loss.replace(0, 1e-9))
        rsi = (100 - (100 / (1 + rs))).values

        long_signal = np.zeros(n, dtype=bool)
        pending_bullish = False
        pending_bar_count = 0

        for i in range(1, n):
            if flip_dn[i]:
                pending_bullish = False
                pending_bar_count = 0
            elif flip_up[i]:
                req_clear = ema50[i] + (atr_clearance * atr[i] if atr_clearance > 0 else 0)
                pass_slope = (ema50[i] >= ema50[i - 3] * 0.9995) if (slope_filter and i >= 3) else True
                pass_rsi = (rsi[i] <= rsi_max) if rsi_max else True

                if close[i] > req_clear and pass_slope and pass_rsi:
                    long_signal[i] = True
                    pending_bullish = False
                    pending_bar_count = 0
                else:
                    pending_bullish = True
                    pending_bar_count = 0
            elif pending_bullish and dir_arr[i] == 1:
                pending_bar_count += 1
                if pending_max_bars and pending_bar_count > pending_max_bars:
                    pending_bullish = False
                else:
                    req_clear = ema50[i] + (atr_clearance * atr[i] if atr_clearance > 0 else 0)
                    pass_slope = (ema50[i] >= ema50[i - 3] * 0.9995) if (slope_filter and i >= 3) else True
                    pass_rsi = (rsi[i] <= rsi_max) if rsi_max else True

                    if close[i] > req_clear and close[i - 1] <= req_clear and pass_slope and pass_rsi:
                        long_signal[i] = True
                        pending_bullish = False

        chg_24h = s_close.pct_change(periods=288).values * 100.0
        turnover_bar = close * vol
        to_24h = pd.Series(turnover_bar).rolling(window=288, min_periods=288).sum().values

        d['ema_50'] = ema50
        d['chg_24h'] = np.nan_to_num(chg_24h, nan=0.0)
        d['to_24h'] = np.nan_to_num(to_24h, nan=0.0)
        d['long_signal'] = long_signal
        processed[sym] = d
    return processed

def run_sim(
    universe_processed,
    start_dt_str='2026-08-01',
    duration_days=30,
    tp_mult=1.5,
    sl_pct=0.05,
    be_trigger_pct=0.04,   # Move SL to BE when price reaches +4%
    be_lock_pct=0.003,      # Lock in +0.3% (covers friction)
    trail_after_5pct=False, # If price reaches +5% (1:1), lock in +2.5%
    top_n=10,
    poll_interval_mins=15
):
    symbol_records = {
        sym: {int(r['timestamp']): r for r in df.to_dict('records')}
        for sym, df in universe_processed.items()
    }
    all_timestamps = sorted(list(set.union(*[set(recs.keys()) for recs in symbol_records.values()])))

    dt_start = datetime.strptime(start_dt_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    dt_end = dt_start + pd.Timedelta(days=duration_days)
    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)

    initial_equity = 10.0
    current_balance = initial_equity
    active_positions = {}
    executed_trades = []

    taker_fee_rate = 0.00055
    normal_slippage = 0.0002
    sl_slippage = 0.0005
    funding_rate_8h = 0.0001
    bars_per_8h = 96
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

        total_fees = (order_notional + exit_price * qty) * taker_fee_rate
        total_slippage = order_notional * normal_slippage + (exit_price * qty) * exit_slip_rate
        funding_drag = order_notional * (int(bars_held / bars_per_8h) * funding_rate_8h)
        total_friction = total_fees + total_slippage + funding_drag

        gross_pnl = (exit_price - entry_price) * qty
        net_pnl = gross_pnl - total_friction
        return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

        current_balance += net_pnl
        cum_roi_pct = ((current_balance - initial_equity) / initial_equity) * 100.0

        executed_trades.append({
            'symbol': pos['symbol'],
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

    def check_and_exit_symbol(sym, row, ts):
        pos = active_positions[sym]
        o_price = float(row['open'])
        c_price = float(row['close'])
        h_price = float(row['high'])
        l_price = float(row['low'])

        pos['bars_held'] += 1
        pos['peak_price'] = max(pos.get('peak_price', pos['entry_price']), h_price)

        entry_price = pos['entry_price']
        initial_risk = entry_price * sl_pct
        tp_price = entry_price + (initial_risk * tp_mult)

        # 1. Breakeven ratchet logic
        if be_trigger_pct is not None:
            if h_price >= entry_price * (1.0 + be_trigger_pct):
                be_sl = entry_price * (1.0 + be_lock_pct)
                if be_sl > pos['sl_price']:
                    pos['sl_price'] = be_sl
                    pos['be_active'] = True

        # 2. Trail after 1:1 (+5.0%)
        if trail_after_5pct:
            if h_price >= entry_price * 1.050:
                trail_sl = entry_price * 1.025 # Lock in +2.5%
                if trail_sl > pos['sl_price']:
                    pos['sl_price'] = trail_sl
                    pos['locked_5pct'] = True

        curr_sl = pos['sl_price']
        liq_price = entry_price * 0.90

        exit_price = None
        exit_reason = None
        exit_slip_rate = normal_slippage

        if l_price <= curr_sl:
            exit_slip_rate = sl_slippage
            if o_price < curr_sl:
                exit_price = max(liq_price, o_price * (1.0 - sl_slippage))
                exit_reason = 'Stop Loss (Gap Fill)'
            else:
                exit_price = curr_sl * (1.0 - sl_slippage)
                if pos.get('locked_5pct'):
                    exit_reason = 'Profit Lock Hit (+2.5%)'
                elif pos.get('be_active'):
                    exit_reason = 'Breakeven SL Hit'
                else:
                    exit_reason = 'Safety Stop Loss'

        elif h_price >= tp_price:
            exit_price = tp_price * (1.0 - normal_slippage)
            exit_reason = f'Take Profit Target Hit (1:{tp_mult})'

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
                check_and_exit_symbol(active_sym, row, ts)
                if current_balance < 2.0:
                    break

        if current_balance < 2.0:
            break

        minute_of_day = (ts // (60 * 1000)) % (24 * 60)
        if (minute_of_day % poll_interval_mins == 0) or last_poll_ts is None:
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
            current_candidates = [x[0] for x in candidates[:top_n]]

        if start_ms <= ts <= end_ms:
            if current_balance < max(2.0, min_margin):
                break

            for target_sym in current_candidates:
                if len(active_positions) >= max_trades:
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

                margin_locked = min(max(min_margin, current_balance * margin_pct), current_balance * 0.90)
                order_notional = min(margin_locked * leverage, max_notional)
                if order_notional < min_notional:
                    continue

                qty = order_notional / entry_price if entry_price > 0 else 0.0
                sl_price = entry_price - (entry_price * sl_pct)

                active_positions[target_sym] = {
                    'symbol': target_sym,
                    'direction': 'LONG',
                    'entry_price': entry_price,
                    'entry_time': ts,
                    'margin_locked': margin_locked,
                    'order_notional': order_notional,
                    'qty': qty,
                    'sl_price': sl_price,
                    'peak_price': entry_price,
                    'bars_held': 0,
                    'be_active': False,
                    'locked_5pct': False
                }

    # Close remaining
    for sym in list(active_positions.keys()):
        sym_dict = symbol_records.get(sym)
        if sym_dict is not None and len(sym_dict) > 0:
            last_ts = max(sym_dict.keys())
            last_row = sym_dict[last_ts]
            last_c = float(last_row['close'])
            active_positions[sym]['bars_held'] += 1
            exit_price = last_c * (1.0 - normal_slippage)
            process_exit(active_positions[sym], last_row, last_ts, exit_price, 'End of Data', normal_slippage)
            del active_positions[sym]

    return calculate_metrics(executed_trades, initial_equity, current_balance)

print("\nEvaluating Filter & Exit combinations on 30-day dataset...")
test_matrix = [
    # Label, (pending_max_bars, atr_clearance, rsi_max, slope_filter), (be_trigger, be_lock, trail_5pct)
    ("1. Baseline 1:1.5 (No BE, No Filter)", (None, 0.0, None, False), (None, 0.0, False)),
    ("2. BE +4.0% Ratchet Only", (None, 0.0, None, False), (0.040, 0.003, False)),
    ("3. BE +4.0% + Lock +2.5% at +5.0%", (None, 0.0, None, False), (0.040, 0.003, True)),
    ("4. BE +4.5% + Lock +2.5% at +5.0%", (None, 0.0, None, False), (0.045, 0.003, True)),
    ("5. BE +5.0% (1:1 lock)", (None, 0.0, None, False), (0.050, 0.003, False)),
    ("6. Filter (Freshness <= 12 bars) + BE +4.0%", (12, 0.0, None, False), (0.040, 0.003, False)),
    ("7. Filter (Freshness <= 12 + ATR 0.15) + BE +4.0%", (12, 0.15, None, False), (0.040, 0.003, False)),
    ("8. Filter (Freshness <= 12 + RSI<=75) + BE +4.0%", (12, 0.0, 75.0, False), (0.040, 0.003, False)),
    ("9. Full Filter Stack + BE +4.0%", (12, 0.15, 75.0, True), (0.040, 0.003, False)),
    ("10. Full Filter Stack + BE +4.0% + Trail", (12, 0.15, 75.0, True), (0.040, 0.003, True)),
    ("11. Full Filter Stack + BE +4.5% + Trail", (12, 0.15, 75.0, True), (0.045, 0.003, True)),
    ("12. Full Filter Stack + BE +5.0%", (12, 0.15, 75.0, True), (0.050, 0.003, False)),
]

output_30d = []
for label, (f_bars, f_atr, f_rsi, f_slope), (be_trig, be_lock, trail_5) in test_matrix:
    proc = build_indicators_with_filters(universe_raw_30d, pending_max_bars=f_bars, atr_clearance=f_atr, rsi_max=f_rsi, slope_filter=f_slope)
    m = run_sim(proc, duration_days=30, be_trigger_pct=be_trig, be_lock_pct=be_lock, trail_after_5pct=trail_5)
    output_30d.append({
        'Strategy': label,
        'Net Profit': f"${m['net_profit']:+.2f}",
        'ROI': f"{m['roi_pct']:+.1f}%",
        'Win Rate': f"{m['win_rate']:.1f}%",
        'Profit Factor': f"{m['profit_factor']:.2f}",
        'Max DD': f"{m['max_dd_pct']:.1f}%",
        'Trades': m['total_trades']
    })

print("\n" + "=" * 105)
print(" 🏆 30-DAY OPTIMIZATION RESULTS FOR 1:1.5 RISK-TO-REWARD 🏆 ".center(105))
print("=" * 105)
df_30d = pd.DataFrame(output_30d)
print(df_30d.to_string(index=False))

# Now run same on 14-day
output_14d = []
for label, (f_bars, f_atr, f_rsi, f_slope), (be_trig, be_lock, trail_5) in test_matrix:
    proc = build_indicators_with_filters(universe_raw_14d, pending_max_bars=f_bars, atr_clearance=f_atr, rsi_max=f_rsi, slope_filter=f_slope)
    m = run_sim(proc, duration_days=14, be_trigger_pct=be_trig, be_lock_pct=be_lock, trail_after_5pct=trail_5)
    output_14d.append({
        'Strategy': label,
        'Net Profit': f"${m['net_profit']:+.2f}",
        'ROI': f"{m['roi_pct']:+.1f}%",
        'Win Rate': f"{m['win_rate']:.1f}%",
        'Profit Factor': f"{m['profit_factor']:.2f}",
        'Max DD': f"{m['max_dd_pct']:.1f}%",
        'Trades': m['total_trades']
    })

print("\n" + "=" * 105)
print(" 🏆 14-DAY OPTIMIZATION RESULTS FOR 1:1.5 RISK-TO-REWARD 🏆 ".center(105))
print("=" * 105)
df_14d = pd.DataFrame(output_14d)
print(df_14d.to_string(index=False))
