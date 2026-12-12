#!/usr/bin/env python3
"""
AlgoForex PULSE — 5m Strategy 1 Multi-Trade Production Cloud Runner
==================================================================
Rank: #1 OVERALL CHAMPION (Top-3 Gainers Multi-Trade Engine)

Execution Architecture:
- Concurrency: Multi-position execution (up to 3 concurrent trades, 1 per top-gainer coin).
- Network: Fully proxied routing (Scanner + Market Data + Orders) to bypass CloudFront 403 blocks.
- Entry Trigger: EMA 4 crosses above EMA 13 in the direction of the EMA 50 trend.
- Refined Filters:
  1. Upper 60% Close: (close - low) >= 0.40 * (high - low)
  2. Macro Slope Gate: EMA 50 >= 0.9995 * EMA 50[3]
  3. Smart Climax / Volume Exception: RSI(14) <= 75.0 OR Volume > 2.0 * SMA(Volume, 20)
  4. ATR Clearance Gate: close >= EMA 50 + (0.15 * ATR) (prevents line-hovering chop)
  5. Anti-Doji Volatility Energy: (high - low) >= 0.30 * ATR (prevents dead noise crosses)
- Exits:
  1. Primary: 5m Candle Close below EMA 50 (EMA 50 Trend Invalidation).
  2. Disaster Hard Stop: -5.0% Safety Stop Loss registered directly on Bybit.
- Risk & Sizing:
  - 10% Dynamic Margin compounding @ 10x Isolated Leverage per position.
  - Guardrails: Min $5.00 Notional ($0.50 Margin) | Max $500.00 Notional ($50.00 Margin).
  - Hard Kill-Switch: $5.00 Equity Circuit Breaker.
"""

import argparse
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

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
#  1. DISCORD ALERT ENGINE
# ============================================================================
def send_discord_alert(webhook_url, title, description, color=0x00FF00, fields=None):
    if not webhook_url or not HAS_REQUESTS:
        return
    payload = {
        "embeds": [{
            "title": title,
            "description": description,
            "color": color,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "footer": {"text": "AlgoForex PULSE — 5m Multi-Trade Strategy 1"},
            "fields": fields or []
        }]
    }
    try:
        requests.post(webhook_url, json=payload, timeout=5)
    except Exception as e:
        print(f"⚠️ Discord alert error: {e}")


# ============================================================================
#  2. STRATEGY 1 INDICATOR ENGINE (Refined Filter Stack)
# ============================================================================
def compute_strategy_1_indicators(df, ema_fast=4, ema_mid=13, ema_slow=50, atr_period=14,
                                  atr_buffer=0.15, min_bar_atr=0.30):
    close = df['close'].values.astype(float)
    high = df['high'].values.astype(float)
    low = df['low'].values.astype(float)
    volume = df['volume'].values.astype(float) if 'volume' in df.columns else np.zeros(len(df))
    n = len(df)

    if n < ema_slow + 5:
        df['ema_fast'] = close
        df['ema_mid'] = close
        df['ema_slow'] = close
        df['atr'] = np.zeros(n)
        df['long_signal'] = False
        return df

    ema4 = pd.Series(close).ewm(span=ema_fast, adjust=False).mean().values
    ema13 = pd.Series(close).ewm(span=ema_mid, adjust=False).mean().values
    ema50 = pd.Series(close).ewm(span=ema_slow, adjust=False).mean().values

    # True Range & ATR (14)
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    atr = np.zeros(n)
    if n >= atr_period:
        atr[atr_period - 1] = np.mean(tr[:atr_period])
        for i in range(atr_period, n):
            atr[i] = (atr[i - 1] * (atr_period - 1) + tr[i]) / atr_period

    # RSI (14)
    delta = pd.Series(close).diff()
    gain = (delta.where(delta > 0, 0)).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / (loss.replace(0, 1e-9))
    rsi = (100 - (100 / (1 + rs))).values

    # Volume 20-period SMA
    vol_sma20 = pd.Series(volume).rolling(window=20, min_periods=1).mean().values

    long_signal = np.zeros(n, dtype=bool)

    for i in range(5, n):
        bullish_cross = (ema4[i - 1] <= ema13[i - 1]) and (ema4[i] > ema13[i])
        bullish_trend = close[i] > ema50[i]

        bar_rng = high[i] - low[i]
        upper_40 = ((close[i] - low[i]) >= (0.40 * bar_rng)) if bar_rng > 0 else True
        not_dumping = ema50[i] >= (ema50[i - 3] * 0.9995)
        smart_climax = (rsi[i] <= 75.0) or (volume[i] > 2.0 * vol_sma20[i])

        # ATR Clearance Gate (Prevents hovering line-chop right above EMA 50)
        atr_clearance = (close[i] >= ema50[i] + (atr_buffer * atr[i])) if atr_buffer > 0 else True

        # Anti-Doji Volatility Filter (Requires candle energy, prevents micro-doji lag crosses)
        anti_doji = (bar_rng >= min_bar_atr * atr[i]) if min_bar_atr > 0 else True

        if (bullish_cross and bullish_trend and upper_40 and
                not_dumping and smart_climax and atr_clearance and anti_doji):
            long_signal[i] = True

    df['ema_fast'] = ema4
    df['ema_mid'] = ema13
    df['ema_slow'] = ema50
    df['atr'] = atr
    df['rsi'] = rsi
    df['vol_sma20'] = vol_sma20
    df['long_signal'] = long_signal
    return df


# ============================================================================
#  3. LIVE TOP-3 GAINER SCANNER (Proxied to Bypass CloudFront)
# ============================================================================
def scan_top_gainers(min_turnover=3_000_000, top_n=3, proxy_url=None):
    now_utc = datetime.now(timezone.utc)
    now_ist = now_utc + timedelta(hours=5, minutes=30)
    time_str = f"{now_utc.strftime('%H:%M:%S')} UTC / {now_ist.strftime('%H:%M:%S')} IST"
    print(f"\n[{time_str}] 🔍 Scanning Top {top_n} Gainers (Min Turnover ${min_turnover:,.0f} USDT)...")

    url = "https://api.bybit.com/v5/market/tickers?category=linear"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json"
    }
    proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None
    IGNORE_TAGS = {'ST', 'DELIST', 'DELISTING', 'PREMARKET', 'SETTLING'}

    try:
        resp = requests.get(url, headers=headers, proxies=proxies, timeout=10)
        data = resp.json()
        if data.get('retCode') != 0:
            print(f"⚠️ Bybit API error: {data.get('retMsg')}")
            return []

        tickers = data.get('result', {}).get('list', [])
        candidates = []

        for t in tickers:
            symbol = t.get('symbol', '')
            if not symbol.endswith('USDT'):
                continue

            base_coin = symbol[:-4].upper()
            if any(tag in base_coin for tag in ['ST_', '_ST', 'DELIST']):
                continue

            raw_tag = str(t.get('deliveryFeeRate', '')) + str(t.get('tag', ''))
            if any(tag in raw_tag.upper() for tag in IGNORE_TAGS):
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
#  4. PROXIED BYBIT CLIENT (Dual Public/Private Handlers)
# ============================================================================
class ProxiedBybitClient:
    def __init__(self, api_key=None, api_secret=None, is_demo=True, paper_mode=False, proxy_url=None):
        self.paper_mode = paper_mode or not (api_key and api_secret)
        self.data_exchange = None
        self.order_exchange = None

        if HAS_CCXT:
            proxy_dict = {'http': proxy_url, 'https': proxy_url} if proxy_url else None
            safe_proxy = (proxy_url.split('@')[-1] if '@' in proxy_url else proxy_url) if proxy_url else "Direct"

            # 1. Market Data Client (Proxied for CloudFront bypass)
            data_cfg = {
                'enableRateLimit': True,
                'options': {'defaultType': 'future', 'adjustForTimeDifference': True}
            }
            if proxy_dict:
                data_cfg['proxies'] = proxy_dict

            self.data_exchange = ccxt.bybit(data_cfg)
            if is_demo:
                self.data_exchange.enable_demo_trading(True)

            # 2. Authenticated Trading Client (Proxied for order routing)
            order_cfg = {
                'apiKey': api_key,
                'secret': api_secret,
                'enableRateLimit': True,
                'options': {'defaultType': 'future', 'adjustForTimeDifference': True}
            }
            if proxy_dict:
                order_cfg['proxies'] = proxy_dict

            try:
                self.order_exchange = ccxt.bybit(order_cfg)
                if is_demo:
                    self.order_exchange.enable_demo_trading(True)
                print(f"🔒 Network Traffic routed via Proxy: {safe_proxy}")
                print(f"✅ Bybit API Initialized ({'DEMO MODE' if is_demo else 'LIVE MAINNET'})")
            except Exception as e:
                print(f"⚠️ Trading API initialization failed: {e}. Falling back to Paper Simulation.")
                self.paper_mode = True

    def fetch_ohlcv(self, symbol, timeframe='5m', limit=200):
        try:
            return self.data_exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        except Exception as e:
            print(f"⚠️ OHLCV fetch error ({symbol}): {e}")
            return None

    def fetch_balance(self):
        if self.paper_mode or not self.order_exchange:
            return None
        try:
            bal = self.order_exchange.fetch_balance()
            if 'USDT' in bal:
                return float(bal['USDT'].get('free') or bal['USDT'].get('total') or 0.0)
            return None
        except Exception:
            return None

    def fetch_open_positions(self):
        if self.paper_mode or not self.order_exchange:
            return []
        try:
            positions = self.order_exchange.fetch_positions(params={'category': 'linear'})
            return [p for p in positions if float(p.get('contracts', 0) or 0) > 0]
        except Exception:
            return []

    def set_leverage_and_margin(self, symbol, leverage=10):
        if self.paper_mode or not self.order_exchange:
            return True
        try:
            try:
                self.order_exchange.set_margin_mode('ISOLATED', symbol)
            except Exception:
                pass
            self.order_exchange.set_leverage(leverage, symbol)
            return True
        except Exception:
            return False

    def place_market_order(self, symbol, notional, sl_price):
        if self.paper_mode or not self.order_exchange:
            return {'id': f'paper_{int(time.time())}', 'status': 'open'}

        try:
            ticker = self.data_exchange.fetch_ticker(symbol)
            price = ticker['last']
            formatted_qty = float(self.order_exchange.amount_to_precision(symbol, notional / price))
            formatted_sl = float(self.order_exchange.price_to_precision(symbol, sl_price))

            params = {
                'stopLoss': formatted_sl,
                'category': 'linear'
            }

            order = self.order_exchange.create_order(
                symbol=symbol,
                type='market',
                side='buy',
                amount=formatted_qty,
                params=params
            )
            return order
        except Exception as e:
            print(f"❌ Order Execution Error ({symbol}): {e}")
            return None

    def close_position(self, symbol, qty):
        if self.paper_mode or not self.order_exchange:
            return True
        try:
            formatted_qty = float(self.order_exchange.amount_to_precision(symbol, qty))
            self.order_exchange.create_order(
                symbol=symbol,
                type='market',
                side='sell',
                amount=formatted_qty,
                params={'reduceOnly': True, 'category': 'linear'}
            )
            return True
        except Exception as e:
            print(f"❌ Position Close Error for {symbol}: {e}")
            return False


# ============================================================================
#  5. MULTI-TRADE EXECUTION CONTROLLER
# ============================================================================
class Strategy1MultiRunner:
    def __init__(self, timeframe='5m', paper_mode=True, is_demo=True,
                 api_key=None, api_secret=None, webhook_url=None,
                 initial_balance=10.0, circuit_breaker_floor=5.0, min_turnover=3_000_000,
                 max_notional=500.0, max_concurrent_trades=3, safety_sl=0.05,
                 proxy_url=None, atr_buffer=0.15, min_bar_atr=0.30):

        self.proxy_url = proxy_url
        self.client = ProxiedBybitClient(
            api_key=api_key,
            api_secret=api_secret,
            is_demo=is_demo,
            paper_mode=paper_mode,
            proxy_url=proxy_url
        )
        self.timeframe = timeframe
        self.webhook_url = webhook_url
        self.min_turnover = min_turnover
        self.circuit_breaker_floor = circuit_breaker_floor
        self.max_notional = max_notional
        self.max_concurrent_trades = max_concurrent_trades
        self.safety_sl_pct = safety_sl
        self.atr_buffer = atr_buffer
        self.min_bar_atr = min_bar_atr

        self.account_balance = initial_balance
        self.circuit_breaker_tripped = False
        self.active_positions = {}  # symbol -> position dict
        self.watch_symbols = []      # Top N gainers list
        self.last_scan_time = 0
        self.scan_interval_sec = 900
        self.trade_history = []

        # Auto-recover orphaned active positions across container restarts
        existing = self.client.fetch_open_positions()
        for pos in existing:
            sym = pos['symbol']
            side = 'LONG' if pos.get('side', '').lower() == 'buy' else 'SHORT'
            entry_p = float(pos.get('entryPrice') or 0.0)
            qty = float(pos.get('contracts') or 0.0)
            sl_p = float(pos.get('stopLoss') or (entry_p * (1.0 - self.safety_sl_pct)))

            self.active_positions[sym] = {
                'symbol': sym,
                'direction': side,
                'entry_price': entry_p,
                'sl_price': sl_p,
                'qty': qty,
                'order_notional': qty * entry_p,
                'margin_locked': (qty * entry_p) / 10.0,
                'bars_held': 0,
                'entry_time': time.time()
            }
            print(f"🔄 Recovered Active Exchange Position: {side} {sym} @ ${entry_p:.4f} (SL: ${sl_p:.4f})")

    def send_start_notification(self):
        mode_str = "PAPER TRADING" if self.client.paper_mode else "BYBIT DEMO API" if self.client.order_exchange else "LIVE MAINNET"
        send_discord_alert(
            webhook_url=self.webhook_url,
            title="🚀 AlgoForex PULSE — 5m Multi-Trade Engine Online",
            description=f"Strategy 1 (Top-3 Multi-Trade) active in **{mode_str}** mode.",
            color=0x0099FF,
            fields=[
                {"name": "Max Concurrent Slots", "value": f"{self.max_concurrent_trades} Positions", "inline": True},
                {"name": "Timeframe", "value": self.timeframe, "inline": True},
                {"name": "Account Balance", "value": f"${self.account_balance:.4f} USDT", "inline": True},
                {"name": "Safety Stop Loss", "value": f"-{self.safety_sl_pct * 100:.1f}% (Widened)", "inline": True},
                {"name": "Max Notional Cap", "value": f"${self.max_notional:.2f} USDT", "inline": True},
                {"name": "Circuit Breaker", "value": f"${self.circuit_breaker_floor:.2f} Floor", "inline": True},
                {"name": "ATR Buffer Gate", "value": f"{self.atr_buffer:.2f}x ATR", "inline": True},
                {"name": "Anti-Doji Min Bar", "value": f"{self.min_bar_atr:.2f}x ATR", "inline": True}
            ]
        )

    def check_circuit_breaker(self):
        if self.account_balance < self.circuit_breaker_floor:
            if not self.circuit_breaker_tripped:
                self.circuit_breaker_tripped = True
                msg = f"⚠️ **CRITICAL CIRCUIT BREAKER TRIPPED!** Balance dropped to **${self.account_balance:.4f} USDT** (Floor: ${self.circuit_breaker_floor:.2f}). Trading HALTED."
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
        if self.circuit_breaker_tripped:
            return

        if now - self.last_scan_time >= self.scan_interval_sec:
            gainers = scan_top_gainers(min_turnover=self.min_turnover, top_n=self.max_concurrent_trades, proxy_url=self.proxy_url)
            self.last_scan_time = now

            now_utc = datetime.now(timezone.utc)
            now_ist = now_utc + timedelta(hours=5, minutes=30)
            t_str = f"{now_utc.strftime('%H:%M:%S')} UTC / {now_ist.strftime('%H:%M:%S')} IST"

            if gainers:
                self.watch_symbols = [g['symbol'] for g in gainers]
                g_display = [f"{g['symbol']} ({g['change_pct']:+.2f}%)" for g in gainers]
                print(f"[{t_str}] 🏆 Verified Top {len(gainers)} Gainers: {g_display}")
            else:
                print(f"[{t_str}] ℹ️ No unflagged pairs >${self.min_turnover:,.0f} found. Retaining active list.")

    def check_position_monitoring_symbol(self, sym, df):
        if sym not in self.active_positions:
            return

        last_closed = df.iloc[-2]
        c_price = last_closed['close']
        l_price = last_closed['low']
        ema_50 = last_closed['ema_slow']

        pos = self.active_positions[sym]
        pos['bars_held'] += 1

        entry_price = pos['entry_price']
        curr_sl = pos['sl_price']
        qty = pos['qty']
        order_notional = pos['order_notional']
        bars_held = pos['bars_held']

        exit_price = None
        exit_reason = None

        # 1. Hard 5.0% Safety Stop Loss
        if l_price <= curr_sl:
            exit_price = curr_sl
            exit_reason = f'Safety Stop Loss (-{self.safety_sl_pct * 100:.1f}%)'
        # 2. EMA 50 Trend Invalidation Close
        elif c_price < ema_50:
            exit_price = c_price
            exit_reason = 'EMA 50 Trend Invalidation'

        if exit_price is not None:
            friction = order_notional * 0.0013
            gross_pnl = (exit_price - entry_price) * qty
            net_pnl = gross_pnl - friction
            return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

            self.account_balance += net_pnl

            print(f"\n🚨 POSITION EXITED [{sym}] | Reason: {exit_reason}")
            print(f"   Entry: ${entry_price:.4f} | Exit: ${exit_price:.4f} | Held: {bars_held} bars")
            print(f"   Net PnL: ${net_pnl:+.4f} ({return_pct:+.2f}%) | Account Balance: ${self.account_balance:.4f}\n")

            self.client.close_position(sym, qty)

            color = 0x00FF00 if net_pnl > 0 else 0xFF0000
            send_discord_alert(
                webhook_url=self.webhook_url,
                title=f"🛑 POSITION EXITED — {sym}",
                description=f"Position closed via **{exit_reason}**.",
                color=color,
                fields=[
                    {"name": "Symbol", "value": sym, "inline": True},
                    {"name": "Entry Price", "value": f"${entry_price:.4f}", "inline": True},
                    {"name": "Exit Price", "value": f"${exit_price:.4f}", "inline": True},
                    {"name": "Net PnL ($)", "value": f"${net_pnl:+.4f}", "inline": True},
                    {"name": "Return (%)", "value": f"{return_pct:+.2f}%", "inline": True},
                    {"name": "Bars Held", "value": f"{bars_held} bars", "inline": True},
                    {"name": "Updated Balance", "value": f"${self.account_balance:.4f} USDT", "inline": False}
                ]
            )

            self.trade_history.append({
                'symbol': sym,
                'direction': 'LONG',
                'entry_price': entry_price,
                'exit_price': exit_price,
                'net_pnl': net_pnl,
                'exit_reason': exit_reason,
                'bars_held': bars_held
            })
            del self.active_positions[sym]
            self.check_circuit_breaker()

    def evaluate_signals_and_execute_symbol(self, sym, df):
        if self.circuit_breaker_tripped or self.check_circuit_breaker():
            return
        if len(df) < 55 or sym in self.active_positions:
            return
        if len(self.active_positions) >= self.max_concurrent_trades:
            return

        last = df.iloc[-2]
        if last['long_signal']:
            entry_price = last['close']

            min_margin = 0.50
            max_margin = self.max_notional / 10.0 if self.max_notional else 50.0

            ideal_margin = self.account_balance * 0.10
            margin_locked = max(min_margin, ideal_margin)
            margin_locked = min(margin_locked, max_margin)
            margin_locked = min(margin_locked, self.account_balance * 0.90)

            order_notional = min(margin_locked * 10.0, self.max_notional)
            qty = order_notional / entry_price if entry_price > 0 else 0.0

            # 5.0% Widened Safety Stop Loss
            sl_price = entry_price * (1.0 - self.safety_sl_pct)

            print(f"\n⚡ NEW SIGNAL DETECTED [{sym}] | Side: LONG")
            print(f"   Entry: ${entry_price:.4f} | Safety SL (-{self.safety_sl_pct * 100:.1f}%): ${sl_price:.4f}")
            print(f"   Notional: ${order_notional:.2f} (${margin_locked:.2f} Margin @ 10x | Cap: ${self.max_notional:.2f})")
            print(f"   Slots Active: {len(self.active_positions) + 1}/{self.max_concurrent_trades}")

            self.client.set_leverage_and_margin(sym, leverage=10)
            order = self.client.place_market_order(sym, order_notional, sl_price)

            if order:
                self.active_positions[sym] = {
                    'symbol': sym,
                    'direction': 'LONG',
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
                    title=f"⚡ TRADE ENTERED — {sym}",
                    description=f"Entered **LONG** ({len(self.active_positions)}/{self.max_concurrent_trades} Slots Active).",
                    color=0x00FF00,
                    fields=[
                        {"name": "Symbol", "value": sym, "inline": True},
                        {"name": "Entry Price", "value": f"${entry_price:.4f}", "inline": True},
                        {"name": f"Safety SL (-{self.safety_sl_pct * 100:.1f}%)", "value": f"${sl_price:.4f}", "inline": True},
                        {"name": "Notional Size", "value": f"${order_notional:.2f}", "inline": True},
                        {"name": "Locked Margin", "value": f"${margin_locked:.2f}", "inline": True},
                        {"name": "Current Equity", "value": f"${self.account_balance:.4f} USDT", "inline": True}
                    ]
                )

    def print_status_bar(self):
        now_utc = datetime.now(timezone.utc)
        now_ist = now_utc + timedelta(hours=5, minutes=30)
        time_str = f"{now_utc.strftime('%H:%M:%S')} UTC / {now_ist.strftime('%H:%M:%S')} IST"

        cb_str = "TRIPPED ⚠️" if self.circuit_breaker_tripped else "SAFE ✅"
        pos_count = len(self.active_positions)
        pos_desc = ", ".join([f"{s} (${p['entry_price']:.4f})" for s, p in self.active_positions.items()]) if pos_count > 0 else "FLAT"

        sys.stdout.write(
            f"\r[{time_str}] Slots: {pos_count}/{self.max_concurrent_trades} | "
            f"Equity: ${self.account_balance:<7.2f} | CB: {cb_str:<6} | Active: [{pos_desc}]"
        )
        sys.stdout.flush()

    def run_loop(self):
        tf_secs = 300  # 5-minute candle
        print("=" * 85)
        print(" ⚡ ALGOFOREX PULSE — 5m STRATEGY 1 MULTI-TRADE PRODUCTION RUNNER ⚡ ".center(85))
        print("=" * 85)
        print(f" Concurrency Slots    : Up to {self.max_concurrent_trades} Simultaneous Positions")
        print(f" Timeframe Interval   : {self.timeframe}")
        print(f" Network Routing      : Fully Proxied (Scanner, Public Market Data, Private Orders)")
        print(f" Account Risk Model   : ${self.account_balance:.2f} USDT Equity | 10% Margin Compounding @ 10x Isolated")
        print(f" Order Guardrails     : Min ${5.00:.2f} | Max Notional Cap: ${self.max_notional:.2f}")
        print(f" Safety Stop Loss     : -{self.safety_sl_pct * 100:.1f}% (Widened to Prevent Wick-Outs)")
        print(f" ATR Chop Filters     : Buffer {self.atr_buffer:.2f}x ATR | Anti-Doji Range >= {self.min_bar_atr:.2f}x ATR")
        print(f" Circuit Breaker Floor: ${self.circuit_breaker_floor:.2f} Hard Kill-Switch")
        print(f" Mode                 : {'PAPER TRADING (Simulation)' if self.client.paper_mode else 'BYBIT DEMO / LIVE'}")
        print("=" * 85 + "\n")

        self.send_start_notification()
        self.update_scanner()

        while True:
            try:
                if not self.circuit_breaker_tripped:
                    self.update_scanner()

                    live_bal = self.client.fetch_balance()
                    if live_bal is not None and live_bal > 0:
                        self.account_balance = live_bal

                    # Monitored set: Current top gainers + any actively open position
                    symbols_to_process = list(dict.fromkeys(self.watch_symbols + list(self.active_positions.keys())))

                    for sym in symbols_to_process:
                        ohlcv = self.client.fetch_ohlcv(sym, timeframe=self.timeframe, limit=200)
                        if ohlcv and len(ohlcv) >= 55:
                            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                            df = compute_strategy_1_indicators(df, atr_buffer=self.atr_buffer, min_bar_atr=self.min_bar_atr)

                            # 1. Manage exits if we hold this symbol
                            if sym in self.active_positions:
                                self.check_position_monitoring_symbol(sym, df)

                            # 2. Check entries if slot is open and we don't already hold it
                            if sym not in self.active_positions and len(self.active_positions) < self.max_concurrent_trades:
                                self.evaluate_signals_and_execute_symbol(sym, df)

                    self.print_status_bar()

                now_sec = time.time()
                sleep_time = tf_secs - (now_sec % tf_secs) + 2.0
                time.sleep(max(3.0, sleep_time))

            except KeyboardInterrupt:
                print("\n\n🛑 Multi-trade runner stopped gracefully by user.")
                break
            except Exception as e:
                print(f"\n⚠️ Error in polling loop: {e}. Retrying in 10 seconds...")
                time.sleep(10.0)


# ============================================================================
#  6. MAIN CLI ENTRY POINT
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="AlgoForex PULSE — 5m Strategy 1 Multi-Trade Production Cloud Runner",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('--timeframe', type=str, default='5m', choices=['1m', '5m', '15m'],
                        help='Strategy timeframe interval (default: 5m)')
    parser.add_argument('--max_trades', type=int, default=3,
                        help='Maximum concurrent active positions allowed (default: 3)')
    parser.add_argument('--safety_sl', type=float, default=0.05,
                        help='Disaster Stop Loss percentage (default: 0.05 = 5.0%%)')
    parser.add_argument('--paper', action='store_true', default=False,
                        help='Force paper trading mode')
    parser.add_argument('--min_turnover', type=float, default=3_000_000,
                        help='Minimum 24h turnover filter for top gainers scanner (default: $3,000,000 USDT)')
    parser.add_argument('--max_notional', type=float, default=500.0,
                        help='Maximum order notional cap in USD (default: $500.00)')
    parser.add_argument('--atr_buffer', type=float, default=0.15,
                        help='ATR clearance buffer above EMA 50 to eliminate fakeouts (default: 0.15 = 15%% ATR)')
    parser.add_argument('--min_bar_atr', type=float, default=0.30,
                        help='Minimum candle range as fraction of ATR to avoid dead dojis (default: 0.30 = 30%% ATR)')

    args = parser.parse_args()

    api_key = os.getenv('BYBIT_API_KEY')
    api_secret = os.getenv('BYBIT_API_SECRET')
    is_demo = os.getenv('BYBIT_DEMO', 'true').lower() in ('true', '1', 'yes')
    webhook_url = os.getenv('DISCORD_WEBHOOK_URL')
    proxy_url = os.getenv('BYBIT_PROXY') or os.getenv('HTTPS_PROXY') or os.getenv('HTTP_PROXY')

    paper_mode = args.paper or not (api_key and api_secret)

    try:
        init_bal = float(os.getenv('INITIAL_BALANCE', '10.0'))
    except ValueError:
        init_bal = 10.0

    try:
        cb_floor = float(os.getenv('CIRCUIT_BREAKER_FLOOR', '5.0'))
    except ValueError:
        cb_floor = 5.0

    try:
        atr_buf = float(os.getenv('ATR_BUFFER', str(args.atr_buffer)))
    except ValueError:
        atr_buf = args.atr_buffer

    try:
        min_bar = float(os.getenv('MIN_BAR_ATR', str(args.min_bar_atr)))
    except ValueError:
        min_bar = args.min_bar_atr

    runner = Strategy1MultiRunner(
        timeframe=args.timeframe,
        paper_mode=paper_mode,
        is_demo=is_demo,
        api_key=api_key,
        api_secret=api_secret,
        webhook_url=webhook_url,
        initial_balance=init_bal,
        circuit_breaker_floor=cb_floor,
        min_turnover=args.min_turnover,
        max_notional=args.max_notional,
        max_concurrent_trades=args.max_trades,
        safety_sl=args.safety_sl,
        proxy_url=proxy_url,
        atr_buffer=atr_buf,
        min_bar_atr=min_bar
    )

    runner.run_loop()


if __name__ == '__main__':
    main()