import pickle, sys
sys.path.insert(0, '.')
from scratch.optimize_1_to_1_5 import universe_raw_30d, universe_raw_14d, build_indicators_with_filters
from datetime import datetime, timezone
import pandas as pd
import importlib
mod = importlib.import_module("15_min")
calculate_metrics = mod.calculate_metrics

def run_split_tp_sim(raw_data, duration_days=30, tp1_ratio=1.0, tp2_ratio=1.5, sl_pct=0.05, split_pct=0.50):
    proc = build_indicators_with_filters(raw_data, pending_max_bars=12, atr_clearance=0.15, rsi_max=75.0, slope_filter=True)
    symbol_records = {sym: {int(r['timestamp']): r for r in df.to_dict('records')} for sym, df in proc.items()}
    all_timestamps = sorted(list(set.union(*[set(recs.keys()) for recs in symbol_records.values()])))

    dt_start = datetime.strptime('2026-08-01', '%Y-%m-%d').replace(tzinfo=timezone.utc)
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

    def process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate, exit_fraction=1.0):
        nonlocal current_balance
        entry_price = pos['entry_price']
        exit_qty = pos['qty'] * exit_fraction
        order_notional = pos['order_notional'] * exit_fraction
        bars_held = pos['bars_held']

        total_fees = (order_notional + exit_price * exit_qty) * taker_fee_rate
        total_slippage = order_notional * normal_slippage + (exit_price * exit_qty) * exit_slip_rate
        funding_drag = order_notional * (int(bars_held / bars_per_8h) * funding_rate_8h)
        total_friction = total_fees + total_slippage + funding_drag

        gross_pnl = (exit_price - entry_price) * exit_qty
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

        if exit_fraction >= 1.0:
            return True
        else:
            pos['qty'] -= exit_qty
            pos['order_notional'] -= order_notional
            pos['margin_locked'] -= (pos['margin_locked'] * exit_fraction)
            return False

    def check_and_exit_symbol(sym, row, ts):
        pos = active_positions[sym]
        o_price = float(row['open'])
        c_price = float(row['close'])
        h_price = float(row['high'])
        l_price = float(row['low'])

        pos['bars_held'] += 1
        entry_price = pos['entry_price']
        initial_risk = entry_price * sl_pct
        tp1_price = entry_price + (initial_risk * tp1_ratio)
        tp2_price = entry_price + (initial_risk * tp2_ratio)

        # Partial TP check
        if not pos['tp1_hit'] and h_price >= tp1_price:
            pos['tp1_hit'] = True
            pos['sl_price'] = entry_price * 1.003 # move to BE + 0.3%
            process_exit(pos, row, ts, tp1_price * (1.0 - normal_slippage), f'Partial TP 1 ({split_pct*100:.0f}%)', normal_slippage, exit_fraction=split_pct)

        # Full or remaining exit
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
                exit_reason = 'Breakeven SL Hit' if pos['tp1_hit'] else 'Safety Stop Loss'
        elif h_price >= tp2_price:
            exit_price = tp2_price * (1.0 - normal_slippage)
            exit_reason = f'Final TP Hit (1:{tp2_ratio})'

        if exit_price is not None:
            process_exit(pos, row, ts, exit_price, exit_reason, exit_slip_rate, exit_fraction=1.0)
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
                    'bars_held': 0,
                    'tp1_hit': False
                }

    for sym in list(active_positions.keys()):
        sym_dict = symbol_records.get(sym)
        if sym_dict is not None and len(sym_dict) > 0:
            last_ts = max(sym_dict.keys())
            last_row = sym_dict[last_ts]
            last_c = float(last_row['close'])
            process_exit(active_positions[sym], last_row, last_ts, last_c * (1.0 - normal_slippage), 'End of Data', normal_slippage, exit_fraction=1.0)
            del active_positions[sym]

    return calculate_metrics(executed_trades, initial_equity, current_balance)

print("Running Split TP Simulations...")
m30 = run_split_tp_sim(universe_raw_30d, duration_days=30, tp1_ratio=1.0, tp2_ratio=1.5, split_pct=0.50)
m14 = run_split_tp_sim(universe_raw_14d, duration_days=14, tp1_ratio=1.0, tp2_ratio=1.5, split_pct=0.50)
print(f"Partial TP (50% @ 1:1, 50% @ 1:1.5 with BE):")
print(f"  30-Day: Net {m30['net_profit']:+.2f} ({m30['roi_pct']:+.1f}%) | PF: {m30['profit_factor']:.2f} | WR: {m30['win_rate']:.1f}% | DD: {m30['max_dd_pct']:.1f}% | Trades: {m30['total_trades']}")
print(f"  14-Day: Net {m14['net_profit']:+.2f} ({m14['roi_pct']:+.1f}%) | PF: {m14['profit_factor']:.2f} | WR: {m14['win_rate']:.1f}% | DD: {m14['max_dd_pct']:.1f}% | Trades: {m14['total_trades']}")
