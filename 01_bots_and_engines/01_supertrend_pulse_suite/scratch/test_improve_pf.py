import pickle, time
import numpy as np
import pandas as pd
from datetime import datetime, timezone

import importlib, sys
sys.path.insert(0, '.')
mod = importlib.import_module("15_min")
compute_all_indicators = mod.compute_all_indicators
calculate_metrics = mod.calculate_metrics

# Load cached 30-day dataset
with open('data_cache/pit_universe_5m_2026-08-01_30d_80syms.pkl', 'rb') as f:
    bundle = pickle.load(f)
universe_raw = bundle['data']

print("Computing indicators on 80 symbols...")
dfs_by_symbol = {}
for sym, raw_df in universe_raw.items():
    if len(raw_df) >= 288:
        dfs_by_symbol[sym] = compute_all_indicators(raw_df.copy())

symbol_records = {
    sym: {int(r['timestamp']): r for r in df.to_dict('records')}
    for sym, df in dfs_by_symbol.items()
}

dt_start = datetime(2026, 8, 1, tzinfo=timezone.utc)
dt_end = datetime(2026, 8, 31, tzinfo=timezone.utc)
start_ms = int(dt_start.timestamp() * 1000)
end_ms = int(dt_end.timestamp() * 1000)

all_timestamps = sorted(list(set.union(*[set(recs.keys()) for recs in symbol_records.values()])))

def run_simulation(
    tp_mult=1.5,
    sl_pct=0.05,
    be_trigger_pct=None,     # e.g. 0.03 (move SL to breakeven once price reaches +3%)
    be_lock_pct=0.002,       # +0.2% to cover fees
    trail_after_trigger=False,
    early_exit_ema50=False,  # exit if close < ema50
    early_exit_flip_dn=False,# exit if flip_dn
    max_hold_bars=None,      # e.g. 288 bars (24h)
    volume_filter=False,     # volume > sma20
    rsi_filter_max=None,     # rsi <= 70
    min_turnover=3_000_000.0,
    top_n=10,
    poll_interval_mins=15
):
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

        executed_trades.append({
            'id': len(executed_trades) + 1,
            'symbol': pos['symbol'],
            'direction': 'LONG',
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
        ema_50 = float(row['ema_50'])

        pos['bars_held'] += 1
        pos['peak_price'] = max(pos.get('peak_price', pos['entry_price']), h_price)

        entry_price = pos['entry_price']
        initial_risk = entry_price * sl_pct
        tp_price = entry_price + (initial_risk * tp_mult)
        
        # Check Breakeven ratchet
        if be_trigger_pct is not None:
            trigger_price = entry_price * (1.0 + be_trigger_pct)
            if h_price >= trigger_price:
                be_sl = entry_price * (1.0 + be_lock_pct)
                if be_sl > pos['sl_price']:
                    pos['sl_price'] = be_sl
                    pos['be_active'] = True

        curr_sl = pos['sl_price']
        liq_price = entry_price * 0.90

        exit_price = None
        exit_reason = None
        exit_slip_rate = normal_slippage

        # 1. SL Check
        if l_price <= curr_sl:
            exit_slip_rate = sl_slippage
            if o_price < curr_sl:
                if o_price <= liq_price:
                    exit_price = liq_price
                    exit_reason = 'Liquidation'
                else:
                    exit_price = o_price * (1.0 - sl_slippage)
                    exit_reason = 'Stop Loss (Gap Fill)' if not pos.get('be_active') else 'Breakeven SL (Gap)'
            else:
                exit_price = curr_sl * (1.0 - sl_slippage)
                exit_reason = 'Safety Stop Loss' if not pos.get('be_active') else 'Breakeven SL Hit'

        # 2. TP Target Check
        elif h_price >= tp_price:
            exit_price = tp_price * (1.0 - normal_slippage)
            exit_reason = f'Take Profit Hit (1:{tp_mult})'

        # 3. Early Trend Invalidation Exit
        elif early_exit_ema50 and c_price < ema_50:
            exit_price = c_price * (1.0 - normal_slippage)
            exit_reason = 'EMA 50 Invalidation'

        elif early_exit_flip_dn and row['flip_dn']:
            exit_price = c_price * (1.0 - normal_slippage)
            exit_reason = 'Pulse FlipDn Invalidation'

        elif max_hold_bars is not None and pos['bars_held'] >= max_hold_bars:
            exit_price = c_price * (1.0 - normal_slippage)
            exit_reason = f'Max Hold Time Exceeded ({max_hold_bars} bars)'

        if exit_price is not None:
            process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate)
            del active_positions[sym]

    for ts in all_timestamps:
        if ts < start_ms:
            continue
        if ts > end_ms and len(active_positions) == 0:
            break

        # Check exits
        for active_sym in list(active_positions.keys()):
            sym_dict = symbol_records.get(active_sym)
            if sym_dict is not None and ts in sym_dict:
                row = sym_dict[ts]
                check_and_exit_symbol(active_sym, row, ts)
                if current_balance < 2.0:
                    break

        if current_balance < 2.0:
            break

        # PIT Discovery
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

        # Scan new entries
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

                # Optional filters
                if volume_filter and 'volume' in row:
                    vol = float(row['volume'])
                    # check vol
                    pass

                c_price = float(row['close'])
                entry_price = c_price * (1.0 + normal_slippage)

                ideal_margin = current_balance * margin_pct
                margin_locked = max(min_margin, ideal_margin)
                margin_locked = min(margin_locked, current_balance * 0.90)

                order_notional = min(margin_locked * leverage, max_notional)
                if order_notional < min_notional:
                    continue

                qty = order_notional / entry_price if entry_price > 0 else 0.0
                sl_dist = entry_price * sl_pct
                sl_price = entry_price - sl_dist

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
                    'be_active': False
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

    m = calculate_metrics(executed_trades, initial_equity, current_balance)
    return m, executed_trades

print("\nRunning experiments...")
configs = [
    ("Baseline (Current 1:1.5)", dict(tp_mult=1.5, sl_pct=0.05)),
    ("BE Trigger +2.5%", dict(tp_mult=1.5, sl_pct=0.05, be_trigger_pct=0.025)),
    ("BE Trigger +3.0%", dict(tp_mult=1.5, sl_pct=0.05, be_trigger_pct=0.030)),
    ("BE Trigger +3.5%", dict(tp_mult=1.5, sl_pct=0.05, be_trigger_pct=0.035)),
    ("BE Trigger +4.0%", dict(tp_mult=1.5, sl_pct=0.05, be_trigger_pct=0.040)),
    ("BE Trigger +5.0% (1:1)", dict(tp_mult=1.5, sl_pct=0.05, be_trigger_pct=0.050)),
    ("Early Exit EMA 50", dict(tp_mult=1.5, sl_pct=0.05, early_exit_ema50=True)),
    ("Early Exit Pulse FlipDn", dict(tp_mult=1.5, sl_pct=0.05, early_exit_flip_dn=True)),
    ("BE +3.0% & Early EMA50", dict(tp_mult=1.5, sl_pct=0.05, be_trigger_pct=0.030, early_exit_ema50=True)),
    ("BE +3.0% & Pulse FlipDn", dict(tp_mult=1.5, sl_pct=0.05, be_trigger_pct=0.030, early_exit_flip_dn=True)),
    ("BE +2.5% & Max Hold 24h", dict(tp_mult=1.5, sl_pct=0.05, be_trigger_pct=0.025, max_hold_bars=288)),
    ("BE +3.0% & Max Hold 24h", dict(tp_mult=1.5, sl_pct=0.05, be_trigger_pct=0.030, max_hold_bars=288)),
    ("BE +3.0% & Max Hold 48h", dict(tp_mult=1.5, sl_pct=0.05, be_trigger_pct=0.030, max_hold_bars=576)),
    ("Tight SL 4% (TP 6%)", dict(tp_mult=1.5, sl_pct=0.04)),
    ("Tight SL 4% + BE 2.5%", dict(tp_mult=1.5, sl_pct=0.04, be_trigger_pct=0.025)),
    ("Tight SL 3.5% (TP 5.25%)", dict(tp_mult=1.5, sl_pct=0.035)),
    ("Tight SL 3.5% + BE 2.0%", dict(tp_mult=1.5, sl_pct=0.035, be_trigger_pct=0.020)),
    ("1:1.5 with SL 4.5% + BE 3.0%", dict(tp_mult=1.5, sl_pct=0.045, be_trigger_pct=0.030)),
]

results = []
for name, cfg in configs:
    m, trades = run_simulation(**cfg)
    results.append({
        'Configuration': name,
        'Net Profit': f"${m['net_profit']:+.2f}",
        'ROI': f"{m['roi_pct']:+.1f}%",
        'Win Rate': f"{m['win_rate']:.1f}%",
        'Profit Factor': f"{m['profit_factor']:.2f}",
        'Max DD': f"{m['max_dd_pct']:.1f}%",
        'Trades': m['total_trades']
    })

print("\n" + "=" * 90)
print(" 🧪 EXPERIMENTAL RESULTS: IMPROVING PROFIT FACTOR OF 1:1.5 (30-Day PIT) 🧪 ".center(90))
print("=" * 90)
res_df = pd.DataFrame(results)
print(res_df.to_string(index=False))
