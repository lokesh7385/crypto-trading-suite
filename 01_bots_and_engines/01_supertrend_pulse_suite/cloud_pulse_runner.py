#!/usr/bin/env python3
"""
AlgoForex PULSE — 24/7 Production Cloud Execution Runner (15m Compounding Engine)
================================================================================
Trades 15-minute candles on Bybit USDT Linear Perpetuals with an Hourly Top-Gainer Scanner,
Aurora Band 3 Dynamic Ratchet Trailing Stop-Loss, Supertrend (10, 8.0) Directional Gate,
Continuous 10% Margin Trade-by-Trade Compounding Engine, $5.00 Hard Circuit Breaker,
Bybit Demo/Live API integration via CCXT, and Discord Webhook Notifications.

Author: AlgoForex Global / Antigravity Quant Team
License: Mozilla Public License 2.0
"""

import argparse
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

def load_env_file(env_path='.env'):
    """Built-in zero-dependency fallback .env loader."""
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


try:
    import ccxt
    HAS_CCXT = True
except ImportError:
    HAS_CCXT = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


# ============================================================================
#  1. DISCORD NOTIFICATION ENGINE
# ============================================================================
def send_discord_alert(webhook_url, title, description, color=0x00FF00, fields=None):
    """
    Sends rich Discord webhook embed alerts.
    Colors: 0x00FF00 (Green - Entry/Profit), 0xFF0000 (Red - Loss/Circuit Breaker),
            0x0099FF (Blue - Info/Start), 0xFFA500 (Orange - SL Ratchet)
    """
    if not webhook_url or not HAS_REQUESTS:
        return

    embed = {
        "title": title,
        "description": description,
        "color": color,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "footer": {"text": "AlgoForex PULSE — 24/7 Render Cloud Runner"}
    }
    if fields:
        embed["fields"] = fields

    payload = {"embeds": [embed]}

    try:
        requests.post(webhook_url, json=payload, timeout=5)
    except Exception as e:
        print(f"⚠️ Discord alert failed to send: {e}")


# ============================================================================
#  2. INDICATOR COMPUTATION ENGINE (15-Minute Timeframe)
# ============================================================================
def compute_supertrend(high, low, close, period=10, multiplier=8.0):
    """
    Computes Supertrend (10, 8.0) on active candles.
    Returns (st_values, st_direction) where 1 = Bullish (Green), -1 = Bearish (Red).
    """
    n = len(close)
    if n == 0:
        return np.array([]), np.array([])

    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))

    atr = np.zeros(n)
    if n >= period:
        atr[period - 1] = np.mean(tr[:period])
        for i in range(period, n):
            atr[i] = (atr[i-1] * (period - 1) + tr[i]) / period

    hl2 = (high + low) / 2.0
    basic_ub = hl2 + multiplier * atr
    basic_lb = hl2 - multiplier * atr

    final_ub = np.zeros(n)
    final_lb = np.zeros(n)
    st = np.zeros(n)
    st_dir = np.ones(n, dtype=int)

    for i in range(1, n):
        if basic_ub[i] < final_ub[i-1] or close[i-1] > final_ub[i-1]:
            final_ub[i] = basic_ub[i]
        else:
            final_ub[i] = final_ub[i-1]

        if basic_lb[i] > final_lb[i-1] or close[i-1] < final_lb[i-1]:
            final_lb[i] = basic_lb[i]
        else:
            final_lb[i] = final_lb[i-1]

        if st_dir[i-1] == 1:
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


def compute_af_pulse_indicators(df, er_len=28, fast_len=2, slow_len=20, atr_len=14,
                                trig_mult=0.5, st_period=10, st_multiplier=8.0):
    """
    Computes AF PULSE indicators + Aurora Band 3 + Supertrend (10, 8.0).
    """
    close = df['close'].values.astype(float)
    high = df['high'].values.astype(float)
    low = df['low'].values.astype(float)
    n = len(df)

    if n == 0:
        return df

    # 1. Adaptive Baseline (KAMA 28, 2, 20)
    net_move = np.zeros(n)
    total_move = np.zeros(n)
    er = np.zeros(n)

    diff1 = np.abs(np.diff(close, prepend=close[0]))
    for i in range(n):
        if i >= er_len:
            net_move[i] = abs(close[i] - close[i - er_len])
            total_move[i] = np.sum(diff1[i - er_len + 1 : i + 1])
            er[i] = net_move[i] / total_move[i] if total_move[i] > 0 else 0.0

    fast_sc = 2.0 / (fast_len + 1.0)
    slow_sc = 2.0 / (slow_len + 1.0)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

    baseline = np.full(n, np.nan)
    sma_base = pd.Series(close).rolling(window=er_len, min_periods=1).mean().values

    for i in range(n):
        if i < er_len - 1:
            baseline[i] = sma_base[i]
        elif i == er_len - 1:
            baseline[i] = sma_base[i]
        else:
            baseline[i] = baseline[i-1] + sc[i] * (close[i] - baseline[i-1])

    # ATR (14)
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))

    atr_val = np.zeros(n)
    if n >= atr_len:
        atr_val[atr_len - 1] = np.mean(tr[:atr_len])
        for i in range(atr_len, n):
            atr_val[i] = (atr_val[i-1] * (atr_len - 1) + tr[i]) / atr_len

    # Aurora Band 3 (Outer ATR Layer)
    u3 = baseline + 2.2 * atr_val
    d3 = baseline - 2.2 * atr_val

    # Trend State with Hysteresis
    dir_arr = np.zeros(n, dtype=int)
    for i in range(1, n):
        d = dir_arr[i-1]
        b = baseline[i]
        a = atr_val[i]
        c = close[i]
        if c > b + a * trig_mult:
            d = 1
        elif c < b - a * trig_mult:
            d = -1
        dir_arr[i] = d

    flip_up = np.zeros(n, dtype=bool)
    flip_dn = np.zeros(n, dtype=bool)
    for i in range(1, n):
        flip_up[i] = (dir_arr[i] == 1) and (dir_arr[i-1] != 1)
        flip_dn[i] = (dir_arr[i] == -1) and (dir_arr[i-1] != -1)

    # Supertrend (10, 8.0)
    st_val, st_dir = compute_supertrend(high, low, close, period=st_period, multiplier=st_multiplier)

    df['baseline'] = baseline
    df['atr'] = atr_val
    df['u3'] = u3
    df['d3'] = d3
    df['dir'] = dir_arr
    df['flip_up'] = flip_up
    df['flip_dn'] = flip_dn
    df['st'] = st_val
    df['st_dir'] = st_dir

    return df


# ============================================================================
#  3. HOURLY TOP-GAINER SCANNER ENGINE
# ============================================================================
def scan_top_gainers(exchange, min_turnover=3_000_000, top_n=3):
    """
    Scans Bybit USDT Linear Perpetuals for pairs with 24h Turnover >= $3,000,000 USDT.
    Sorts by 24h percentage change descending and returns candidate tickers.
    """
    try:
        tickers = exchange.fetch_tickers()
        candidates = []

        for sym, t in tickers.items():
            if not ('/USDT' in sym):
                continue
            
            turnover = t.get('quoteVolume')
            if turnover is None and 'info' in t:
                turnover = t['info'].get('turnover24h') or t['info'].get('volume24h')
            try:
                turnover = float(turnover) if turnover is not None else 0.0
            except (ValueError, TypeError):
                turnover = 0.0

            if turnover < min_turnover:
                continue

            change = t.get('percentage')
            if change is None and 'info' in t:
                change = t['info'].get('price24hPcnt') or t['info'].get('change24h')
            try:
                change = float(change) if change is not None else 0.0
                if abs(change) <= 1.5:
                    change_pct = change * 100.0
                else:
                    change_pct = change
            except (ValueError, TypeError):
                change_pct = 0.0

            last_price = t.get('last') or t.get('close') or 0.0
            candidates.append({
                'symbol': sym,
                'change_pct': change_pct,
                'turnover': turnover,
                'last_price': last_price
            })

        candidates.sort(key=lambda x: x['change_pct'], reverse=True)
        return candidates[:top_n]

    except Exception as e:
        print(f"⚠️ Scanner fetch error: {e}")
        return []


# ============================================================================
#  4. BYBIT CCXT CLIENT & ORDER ENGINE
# ============================================================================
class BybitClient:
    def __init__(self, api_key=None, api_secret=None, is_demo=True, paper_mode=False):
        self.paper_mode = paper_mode or not (api_key and api_secret)
        self.exchange = None

        if HAS_CCXT and not self.paper_mode:
            try:
                self.exchange = ccxt.bybit({
                    'apiKey': api_key,
                    'secret': api_secret,
                    'enableRateLimit': True,
                    'options': {'defaultType': 'future'}
                })
                if is_demo:
                    self.exchange.enable_demo_trading(True)
                print(f"✅ Connected to Bybit API ({'DEMO MODE' if is_demo else 'LIVE MAINNET'})")
            except Exception as e:
                print(f"⚠️ Bybit API connection failed: {e}. Defaulting to Paper Mode.")
                self.paper_mode = True
        else:
            print("ℹ️ Running in Paper Trading / Dry-Run Simulation Mode.")

    def set_leverage_and_margin(self, symbol, leverage=10):
        if self.paper_mode or not self.exchange:
            return True
        try:
            try:
                self.exchange.set_margin_mode('ISOLATED', symbol)
            except Exception:
                pass
            self.exchange.set_leverage(leverage, symbol)
            return True
        except Exception:
            return False

    def fetch_ohlcv(self, symbol, timeframe='15m', limit=200):
        if self.paper_mode or not self.exchange:
            ex = ccxt.bybit({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
            return ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        return self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

    def fetch_balance(self):
        if self.paper_mode or not self.exchange:
            return None
        try:
            bal = self.exchange.fetch_balance()
            if 'USDT' in bal:
                return float(bal['USDT'].get('free') or bal['USDT'].get('total') or 10.0)
            return None
        except Exception:
            return None

    def place_market_order(self, symbol, side, notional=10.0, sl_price=None):
        if self.paper_mode or not self.exchange:
            return {'id': f'paper_{int(time.time())}', 'status': 'open'}

        try:
            ticker = self.exchange.fetch_ticker(symbol)
            price = ticker['last']
            raw_qty = notional / price
            formatted_qty = float(self.exchange.amount_to_precision(symbol, raw_qty))

            params = {}
            if sl_price:
                params['stopLoss'] = float(self.exchange.price_to_precision(symbol, sl_price))

            order = self.exchange.create_order(
                symbol=symbol,
                type='market',
                side=side.lower(),
                amount=formatted_qty,
                params=params
            )
            return order
        except Exception as e:
            print(f"❌ Order placement error: {e}")
            return None

    def close_position(self, symbol, side, qty):
        if self.paper_mode or not self.exchange:
            return True
        try:
            close_side = 'sell' if side == 'LONG' else 'buy'
            formatted_qty = float(self.exchange.amount_to_precision(symbol, qty))
            self.exchange.create_order(symbol, 'market', close_side, formatted_qty, params={'reduceOnly': True})
            return True
        except Exception as e:
            print(f"❌ Error closing position for {symbol}: {e}")
            return False


# ============================================================================
#  5. LIVE EXECUTION CONTROLLER & 24/7 CLOUD RUNNER
# ============================================================================
class PulseCloudRunner:
    def __init__(self, symbol='BTC/USDT:USDT', timeframe='15m', paper_mode=True,
                 is_demo=True, api_key=None, api_secret=None, webhook_url=None,
                 initial_balance=10.0, circuit_breaker_floor=5.0, min_turnover=3_000_000):

        self.client = BybitClient(api_key=api_key, api_secret=api_secret, is_demo=is_demo, paper_mode=paper_mode)
        self.watch_symbol = symbol
        self.timeframe = timeframe
        self.webhook_url = webhook_url
        self.min_turnover = min_turnover
        self.circuit_breaker_floor = circuit_breaker_floor

        self.account_balance = initial_balance
        self.circuit_breaker_tripped = False
        self.active_position = None
        self.last_scan_time = 0
        self.scan_interval_sec = 3600
        self.trade_history = []

    def send_start_notification(self):
        mode_str = "PAPER TRADING (Simulation)" if self.client.paper_mode else "BYBIT DEMO API" if self.client.exchange else "LIVE MAINNET"
        send_discord_alert(
            webhook_url=self.webhook_url,
            title="🚀 AlgoForex PULSE — Cloud Runner Online",
            description=f"24/7 Render Cloud Runner started successfully in **{mode_str}** mode.",
            color=0x0099FF,
            fields=[
                {"name": "Watch Symbol", "value": self.watch_symbol, "inline": True},
                {"name": "Timeframe", "value": self.timeframe, "inline": True},
                {"name": "Account Balance", "value": f"${self.account_balance:.4f} USDT", "inline": True},
                {"name": "Circuit Breaker", "value": f"${self.circuit_breaker_floor:.2f} Floor", "inline": True},
                {"name": "Turnover Floor", "value": f"${self.min_turnover:,.0f} USDT", "inline": True}
            ]
        )

    def check_circuit_breaker(self):
        if self.account_balance < self.circuit_breaker_floor:
            if not self.circuit_breaker_tripped:
                self.circuit_breaker_tripped = True
                msg = f"⚠️ **CRITICAL CIRCUIT BREAKER TRIPPED!** Account balance dropped to **${self.account_balance:.4f} USDT**, below the **${self.circuit_breaker_floor:.2f}** hard limit. All trading HALTED immediately!"
                print(f"\n{msg}\n")
                send_discord_alert(
                    webhook_url=self.webhook_url,
                    title="🚨 CIRCUIT BREAKER KILL-SWITCH ACTIVATED",
                    description=msg,
                    color=0xFF0000,
                    fields=[
                        {"name": "Current Equity", "value": f"${self.account_balance:.4f} USDT", "inline": True},
                        {"name": "Hard Limit Floor", "value": f"${self.circuit_breaker_floor:.2f} USDT", "inline": True}
                    ]
                )
            return True
        return False

    def update_scanner(self):
        now = time.time()
        # Position Lock Rule: Do not switch watch pairs while position is open
        if self.active_position is not None or self.circuit_breaker_tripped:
            return

        if now - self.last_scan_time >= self.scan_interval_sec:
            print(f"\n🔍 Running Hourly Top-Gainer Scanner (Min Turnover ${self.min_turnover:,.0f} USDT)...")
            gainers = scan_top_gainers(
                exchange=self.client.exchange if self.client.exchange else ccxt.bybit({'options': {'defaultType': 'future'}}),
                min_turnover=self.min_turnover,
                top_n=3
            )
            self.last_scan_time = now

            if gainers:
                top_gainer = gainers[0]['symbol']
                print(f"🏆 Top Gainers Scanned: {[g['symbol'] + ' (' + f'{g['change_pct']:+.2f}%' + ')' for g in gainers]}")
                if top_gainer != self.watch_symbol:
                    print(f"🔄 Switching watch pair to top gainer: {top_gainer}")
                    self.watch_symbol = top_gainer
            else:
                print(f"ℹ️ Scanner found no >${self.min_turnover:,.0f} turnover gainers. Keeping current: {self.watch_symbol}")

    def check_position_monitoring(self, df):
        if self.active_position is None:
            return

        last_row = df.iloc[-1]
        c_price = last_row['close']
        h_price = last_row['high']
        l_price = last_row['low']

        pos = self.active_position
        pos['bars_held'] += 1

        entry_price = pos['entry_price']
        direction = pos['direction']
        curr_sl = pos['sl_price']
        qty = pos['qty']
        order_notional = pos['order_notional']
        margin_locked = pos['margin_locked']
        bars_held = pos['bars_held']

        band_upper = last_row['u3']
        band_lower = last_row['d3']

        # Dynamic Ratchet Trailing SL (never loosens)
        if direction == 'LONG':
            new_sl = max(curr_sl, band_lower)
        else:
            new_sl = min(curr_sl, band_upper)
        
        # Send Notification if SL Ratcheted Significantly in Profit
        if (direction == 'LONG' and new_sl > curr_sl) or (direction == 'SHORT' and new_sl < curr_sl):
            pos['sl_price'] = new_sl

        curr_sl = pos['sl_price']
        exit_price = None
        exit_reason = None

        if direction == 'LONG':
            if l_price <= curr_sl:
                exit_price = curr_sl
                exit_reason = 'Trailing SL (Band 3)'
            elif last_row['flip_dn']:
                exit_price = c_price
                exit_reason = 'Opposite Flip (FlipDn)'

        elif direction == 'SHORT':
            if h_price >= curr_sl:
                exit_price = curr_sl
                exit_reason = 'Trailing SL (Band 3)'
            elif last_row['flip_up']:
                exit_price = c_price
                exit_reason = 'Opposite Flip (FlipUp)'

        if exit_price is not None:
            friction = order_notional * 0.0013
            gross_pnl = (exit_price - entry_price) * qty if direction == 'LONG' else (entry_price - exit_price) * qty
            net_pnl = gross_pnl - friction
            return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

            self.account_balance += net_pnl

            print(f"\n🚨 POSITION EXITED [{self.watch_symbol}] | Reason: {exit_reason}")
            print(f"   Side: {direction} | Entry: ${entry_price:.4f} | Exit: ${exit_price:.4f} | Held: {bars_held} bars")
            print(f"   Net PnL: ${net_pnl:+.4f} ({return_pct:+.2f}%) | Account Balance: ${self.account_balance:.4f}\n")

            self.client.close_position(self.watch_symbol, direction, qty)

            color = 0x00FF00 if net_pnl > 0 else 0xFF0000
            send_discord_alert(
                webhook_url=self.webhook_url,
                title=f"🛑 POSITION EXITED — {self.watch_symbol}",
                description=f"Position closed via **{exit_reason}**.",
                color=color,
                fields=[
                    {"name": "Side", "value": direction, "inline": True},
                    {"name": "Entry Price", "value": f"${entry_price:.4f}", "inline": True},
                    {"name": "Exit Price", "value": f"${exit_price:.4f}", "inline": True},
                    {"name": "Net PnL ($)", "value": f"${net_pnl:+.4f}", "inline": True},
                    {"name": "Return (%)", "value": f"{return_pct:+.2f}%", "inline": True},
                    {"name": "Bars Held", "value": f"{bars_held} bars", "inline": True},
                    {"name": "Updated Balance", "value": f"${self.account_balance:.4f} USDT", "inline": False}
                ]
            )

            self.trade_history.append({
                'symbol': self.watch_symbol,
                'direction': direction,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'net_pnl': net_pnl,
                'exit_reason': exit_reason,
                'bars_held': bars_held
            })
            self.active_position = None

            # Circuit Breaker Check immediately after trade exit
            self.check_circuit_breaker()

    def evaluate_signals_and_execute(self, df):
        if self.circuit_breaker_tripped or self.check_circuit_breaker():
            return

        if len(df) < 50 or self.active_position is not None:
            return

        last = df.iloc[-2]  # Last COMPLETED candle
        c_price = last['close']
        u3_val = last['u3']
        d3_val = last['d3']
        st_dir_val = last['st_dir']

        long_signal = last['flip_up'] and (st_dir_val == 1)
        short_signal = last['flip_dn'] and (st_dir_val == -1)

        if long_signal or short_signal:
            pos_dir = 'LONG' if long_signal else 'SHORT'
            entry_price = c_price

            # Sizing Math: Continuous 10% Margin Compounding @ 10x Isolated Leverage
            margin_locked = self.account_balance * 0.10
            order_notional = margin_locked * 10.0
            qty = order_notional / entry_price if entry_price > 0 else 0.0

            # Initial SL with hard 3.0% maximum safety cap
            if pos_dir == 'LONG':
                sl_price = max(d3_val, entry_price * 0.97)
                if sl_price >= entry_price:
                    sl_price = entry_price * 0.985
            else:
                sl_price = min(u3_val, entry_price * 1.03)
                if sl_price <= entry_price:
                    sl_price = entry_price * 1.015

            print(f"\n⚡ NEW SIGNAL DETECTED [{self.watch_symbol}] | Side: {pos_dir}")
            print(f"   Entry: ${entry_price:.4f} | Initial Trailing SL (Band 3): ${sl_price:.4f}")
            print(f"   Notional: ${order_notional:.2f} (${margin_locked:.2f} Margin @ 10x Leverage)")

            self.client.set_leverage_and_margin(self.watch_symbol, leverage=10)

            order = self.client.place_market_order(
                symbol=self.watch_symbol,
                side=pos_dir,
                notional=order_notional,
                sl_price=sl_price
            )

            if order:
                self.active_position = {
                    'symbol': self.watch_symbol,
                    'direction': pos_dir,
                    'entry_price': entry_price,
                    'sl_price': sl_price,
                    'qty': qty,
                    'order_notional': order_notional,
                    'margin_locked': margin_locked,
                    'bars_held': 0,
                    'entry_time': time.time()
                }

                send_discord_alert(
                    webhook_url=self.webhook_url,
                    title=f"⚡ TRADE ENTERED — {self.watch_symbol}",
                    description=f"Entered **{pos_dir}** position on {self.timeframe} candle close.",
                    color=0x00FF00 if pos_dir == 'LONG' else 0xFFA500,
                    fields=[
                        {"name": "Side", "value": pos_dir, "inline": True},
                        {"name": "Entry Price", "value": f"${entry_price:.4f}", "inline": True},
                        {"name": "Initial Band 3 SL", "value": f"${sl_price:.4f}", "inline": True},
                        {"name": "Notional Size", "value": f"${order_notional:.2f}", "inline": True},
                        {"name": "Locked Margin", "value": f"${margin_locked:.2f}", "inline": True},
                        {"name": "Current Equity", "value": f"${self.account_balance:.4f} USDT", "inline": True}
                    ]
                )

    def print_status_bar(self, df):
        if len(df) == 0:
            return
        last = df.iloc[-1]
        now_str = datetime.now(timezone.utc).strftime('%H:%M:%S')
        trend_str = "BULLISH ▲" if last['dir'] == 1 else "BEARISH ▼" if last['dir'] == -1 else "NEUTRAL ●"
        st_str = "BULLISH ▲" if last['st_dir'] == 1 else "BEARISH ▼"

        cb_str = "TRIPPED ⚠️" if self.circuit_breaker_tripped else "SAFE ✅"
        pos_str = f"ACTIVE [{self.active_position['direction']} @ ${self.active_position['entry_price']:.4f} | SL: ${self.active_position['sl_price']:.4f}]" if self.active_position else "FLAT"

        sys.stdout.write(
            f"\r[{now_str} UTC] Watch: {self.watch_symbol:<14} | Price: ${last['close']:<9.2f} | "
            f"Pulse: {trend_str:<9} | ST(10,8): {st_str:<9} | Equity: ${self.account_balance:<7.2f} | CB: {cb_str:<6} | Pos: {pos_str}"
        )
        sys.stdout.flush()

    def run_loop(self):
        tf_mins = 15 if self.timeframe == '15m' else 5 if self.timeframe == '5m' else 1
        tf_secs = tf_mins * 60

        print("=" * 85)
        print(" ⚡ ALGOFOREX PULSE — 24/7 PRODUCTION CLOUD EXECUTION RUNNER ⚡ ".center(85))
        print("=" * 85)
        print(f" Default Watch Symbol : {self.watch_symbol}")
        print(f" Timeframe Interval   : {self.timeframe}")
        print(f" Top-Gainer Scanner   : Active (Scans every 60 mins for >${self.min_turnover:,.0f} turnover pairs)")
        print(f" Account Risk Model   : ${self.account_balance:.2f} USDT Equity | 10% Margin Compounding @ 10x Isolated")
        print(f" Circuit Breaker Floor: ${self.circuit_breaker_floor:.2f} Hard Kill-Switch")
        print(f" Execution Strategy   : Pure Trailing Stop-Loss (No Fixed TP Targets)")
        print(f" Exit Triggers        : Dynamic Ratchet Trailing SL (Band 3) OR Opposite Trend Flip")
        print(f" Mode                 : {'PAPER TRADING (Simulation)' if self.client.paper_mode else 'BYBIT DEMO / LIVE'}")
        print("=" * 85 + "\n")

        self.send_start_notification()
        self.update_scanner()

        while True:
            try:
                if not self.circuit_breaker_tripped:
                    self.update_scanner()

                    # Fetch live balance if available from Bybit
                    live_bal = self.client.fetch_balance()
                    if live_bal is not None and live_bal > 0:
                        self.account_balance = live_bal

                    ohlcv = self.client.fetch_ohlcv(self.watch_symbol, timeframe=self.timeframe, limit=200)
                    if ohlcv and len(ohlcv) >= 50:
                        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                        df = compute_af_pulse_indicators(df)

                        self.check_position_monitoring(df)
                        self.evaluate_signals_and_execute(df)
                        self.print_status_bar(df)

                now_sec = time.time()
                sleep_time = tf_secs - (now_sec % tf_secs) + 2.0
                time.sleep(max(5.0, sleep_time))

            except KeyboardInterrupt:
                print("\n\n🛑 Runner stopped gracefully by user.")
                break
            except Exception as e:
                print(f"\n⚠️ Error in polling loop: {e}. Retrying in 15 seconds...")
                time.sleep(15.0)


# ============================================================================
#  6. MAIN CLI ENTRY POINT
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="AlgoForex PULSE — 24/7 Production Cloud Execution Runner",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('--symbol', type=str, default='BTC/USDT:USDT',
                        help='Initial watch pair symbol (default: BTC/USDT:USDT)')
    parser.add_argument('--timeframe', type=str, default='15m', choices=['1m', '5m', '15m'],
                        help='Strategy timeframe interval (default: 15m)')
    parser.add_argument('--paper', action='store_true', default=False,
                        help='Force paper trading mode')
    parser.add_argument('--live', action='store_true',
                        help='Enable live/demo execution using Bybit API keys')
    parser.add_argument('--min_turnover', type=float, default=3_000_000,
                        help='Minimum 24h turnover filter for top gainers scanner (default: $3,000,000 USDT)')

    args = parser.parse_args()

    api_key = os.getenv('BYBIT_API_KEY')
    api_secret = os.getenv('BYBIT_API_SECRET')
    is_demo = os.getenv('BYBIT_DEMO', 'true').lower() in ('true', '1', 'yes')
    webhook_url = os.getenv('DISCORD_WEBHOOK_URL')

    paper_mode = args.paper or not (api_key and api_secret)

    try:
        init_bal = float(os.getenv('INITIAL_BALANCE', '10.0'))
    except ValueError:
        init_bal = 10.0

    try:
        cb_floor = float(os.getenv('CIRCUIT_BREAKER_FLOOR', '5.0'))
    except ValueError:
        cb_floor = 5.0

    runner = PulseCloudRunner(
        symbol=args.symbol,
        timeframe=args.timeframe,
        paper_mode=paper_mode,
        is_demo=is_demo,
        api_key=api_key,
        api_secret=api_secret,
        webhook_url=webhook_url,
        initial_balance=init_bal,
        circuit_breaker_floor=cb_floor,
        min_turnover=args.min_turnover
    )

    runner.run_loop()


if __name__ == '__main__':
    main()
