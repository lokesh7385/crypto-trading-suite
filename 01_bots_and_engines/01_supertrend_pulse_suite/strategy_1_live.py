#!/usr/bin/env python3
"""
AlgoForex PULSE — Strategy 1 Local PC Live Trading Engine
==========================================================
Rank: #1 OVERALL CHAMPION (EMA 50 Trend Invalidation + ATR Chop Filter)

Key Capabilities:
- Local PC Native: Runs directly on local PC with direct Bybit API connectivity (no proxy required).
- Top-10 Gainer Scanner: Dynamically scans Bybit 24h tickers for linear USDT perpetuals with
  turnover >= $3,000,000 USDT and selects the Top 10 Gainers.
- 3-Slot Concurrency Guard: Strict limit of 3 simultaneous active positions.
- 5-Minute Slot Evaluation Cycle:
  * Every 5 minutes (aligned with the 5m candle close), checks if any slot is open (< 3 positions).
  * If slots are available (e.g. 1/3 or 2/3), scans the Top 10 Gainers, evaluates Strategy 1 entry
    conditions, and takes trades to fill the available slots.
  * Active positions are persistently monitored for exits (EMA 50 trend invalidation or Safety SL),
    even if a held coin temporarily drops out of the top 10 gainers.
- Auto-Recovery: Adopts existing open Bybit positions upon startup so active positions are never orphaned.
- Risk & Compounding: 10% dynamic margin per trade @ 10x leverage, $5.00 min / $500.00 max notional cap,
  -5.0% disaster Stop Loss registered directly on exchange, and $5.00 circuit breaker kill-switch.
- Discord Alerts & Local CSV Trade Logging: Detailed notifications and persistent trade history.
"""

import argparse
import math
import os
import signal
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Environment Loading
# ----------------------------------------------------------------------------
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
#  1. DISCORD NOTIFICATION ENGINE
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
            "footer": {"text": "Strategy 1 Local PC Live Engine | AlgoForex PULSE"},
            "fields": fields or []
        }]
    }
    try:
        requests.post(webhook_url, json=payload, timeout=5)
    except Exception as e:
        print(f"⚠️ Discord alert error: {e}")


# ============================================================================
#  2. STRATEGY 1 INDICATOR & SIGNAL ENGINE
# ============================================================================
def compute_strategy_1_indicators(df, ema_fast=4, ema_mid=13, ema_slow=50, atr_period=14,
                                  atr_buffer=0.15, min_bar_atr=0.30):
    """
    Computes Strategy 1 indicators:
    - EMA 4, EMA 13, EMA 50
    - ATR 14
    - RSI 14
    - Volume 20 SMA
    - Applies Entry Filters:
      1. Bullish cross: EMA 4 crosses above EMA 13
      2. Bullish trend: close > EMA 50
      3. ATR clearance buffer: close >= EMA 50 + (atr_buffer * ATR)
      4. Anti-Doji candle range: (high - low) >= min_bar_atr * ATR
      5. Upper 40% close: (close - low) >= 0.40 * (high - low)
      6. Macro slope gate: EMA 50 >= EMA 50[3] * 0.9995
      7. Smart climax filter: RSI <= 75.0 or Volume > 2.0 * Volume_SMA20
    """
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

        # ATR Clearance Gate (Prevents entering right on the EMA 50 line)
        atr_clearance = (close[i] >= ema50[i] + (atr_buffer * atr[i])) if atr_buffer > 0 else True

        # Anti-Doji Volatility Energy (Prevents low-volume noise crosses)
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
#  3. TOP-10 GAINER SCANNER ENGINE (With Strict 5-Stage Bybit Filters)
# ============================================================================
_VERIFIED_INSTRUMENTS_CACHE = {'timestamp': 0, 'symbols': set()}


def get_verified_linear_symbols(proxy_url=None, cache_ttl_sec=1800):
    """
    Fetches and caches active Bybit USDT linear perpetual instruments matching 5 strict criteria:
    1. stTag != '1': Excludes Special Treatment (ST) coins under regulatory probation or review.
    2. isPreListing is False: Excludes Pre-Market / experimental unlisted perpetuals.
    3. status == 'Trading': Excludes PreLaunch, Delivering, Settling, and Closed tokens.
    4. deliveryTime == '0': Excludes delisting perpetuals with nonzero delivery timestamps.
    5. contractType == 'LinearPerpetual': Excludes dated delivery futures.
    """
    global _VERIFIED_INSTRUMENTS_CACHE
    now = time.time()
    if _VERIFIED_INSTRUMENTS_CACHE['symbols'] and (now - _VERIFIED_INSTRUMENTS_CACHE['timestamp'] < cache_ttl_sec):
        return _VERIFIED_INSTRUMENTS_CACHE['symbols']

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json"
    }
    proxies = {'http': proxy_url, 'https': proxy_url} if proxy_url else None
    verified = set()

    # 1. Fetch spot ST tags to catch any underlying ST tags
    st_symbols = set()
    st_base_coins = set()
    try:
        url_spot = "https://api.bybit.com/v5/market/instruments-info?category=spot"
        r_spot = requests.get(url_spot, headers=headers, proxies=proxies, timeout=8).json()
        for it in r_spot.get('result', {}).get('list', []):
            if str(it.get('stTag', '0')) == '1':
                st_symbols.add(it.get('symbol', ''))
                st_base_coins.add(it.get('baseCoin', ''))
    except Exception:
        pass

    # 2. Fetch linear instruments metadata and apply all 5 filter conditions
    try:
        url_linear = "https://api.bybit.com/v5/market/instruments-info?category=linear"
        r_linear = requests.get(url_linear, headers=headers, proxies=proxies, timeout=10).json()
        for it in r_linear.get('result', {}).get('list', []):
            sym = it.get('symbol', '')
            if not sym.endswith('USDT'):
                continue

            base_coin = it.get('baseCoin', sym[:-4]).upper()

            # Filter 1: stTag != '1' (and not in spot ST list)
            if str(it.get('stTag', '0')) == '1' or sym in st_symbols or base_coin in st_base_coins:
                continue
            if any(x in base_coin for x in ['ST_', '_ST', 'DELIST']):
                continue

            # Filter 2: isPreListing must be False
            if it.get('isPreListing') is not False:
                continue

            # Filter 3: status must equal 'Trading'
            if it.get('status') != 'Trading':
                continue

            # Filter 4: deliveryTime must equal '0'
            if str(it.get('deliveryTime', '0')) != '0':
                continue

            # Filter 5: contractType must equal 'LinearPerpetual'
            if it.get('contractType') != 'LinearPerpetual':
                continue

            verified.add(sym)

        if verified:
            _VERIFIED_INSTRUMENTS_CACHE['symbols'] = verified
            _VERIFIED_INSTRUMENTS_CACHE['timestamp'] = now
            return verified
    except Exception as e:
        print(f"⚠️ Failed to fetch instruments-info: {e}")

    return _VERIFIED_INSTRUMENTS_CACHE['symbols'] if _VERIFIED_INSTRUMENTS_CACHE['symbols'] else None


def scan_top_gainers(min_turnover=3_000_000, top_n=10, proxy_url=None):
    """
    Scans Bybit linear USDT perpetuals for pairs with 24h turnover >= min_turnover,
    validated against the 5 strict instrument criteria:
    - stTag != '1'
    - isPreListing is False
    - status == 'Trading'
    - deliveryTime == '0'
    - contractType == 'LinearPerpetual'
    Sorts by 24h percentage change descending and returns the top N gainers.
    """
    verified_symbols = get_verified_linear_symbols(proxy_url=proxy_url)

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
            if verified_symbols is not None and symbol not in verified_symbols:
                continue

            if not symbol.endswith('USDT'):
                continue

            base_coin = symbol[:-4].upper()
            if any(tag in base_coin for tag in ['ST_', '_ST', 'DELIST']):
                continue

            # Additional double-check on ticker deliveryTime
            if str(t.get('deliveryTime', '0')) != '0':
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


# ============================================================================
#  4. BYBIT CCXT CLIENT ENGINE
# ============================================================================
class LocalBybitClient:
    def __init__(self, api_key=None, api_secret=None, is_demo=True, paper_mode=False, proxy_url=None):
        self.paper_mode = paper_mode or not (api_key and api_secret)
        self.is_demo = is_demo
        self.exchange = None

        if HAS_CCXT:
            cfg = {
                'apiKey': api_key,
                'secret': api_secret,
                'enableRateLimit': True,
                'timeout': 15000,
                'options': {
                    'defaultType': 'future',
                    'adjustForTimeDifference': True
                }
            }
            if proxy_url:
                cfg['proxies'] = {'http': proxy_url, 'https': proxy_url}

            try:
                self.exchange = ccxt.bybit(cfg)
                if is_demo:
                    self.exchange.enable_demo_trading(True)

                mode_name = "PAPER TRADING (Simulation)" if self.paper_mode else ("BYBIT DEMO API" if is_demo else "BYBIT LIVE MAINNET")
                print(f"✅ Exchange Client Initialized: {mode_name}")
            except Exception as e:
                print(f"⚠️ Exchange initialization failed: {e}. Falling back to Paper Simulation.")
                self.paper_mode = True

    def fetch_ohlcv(self, symbol, timeframe='5m', limit=200):
        try:
            ex = self.exchange if self.exchange else ccxt.bybit({'options': {'defaultType': 'future'}})
            return ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        except Exception as e:
            print(f"⚠️ OHLCV fetch error ({symbol}): {e}")
            return None

    def fetch_balance(self):
        if self.paper_mode or not self.exchange:
            return None
        try:
            bal = self.exchange.fetch_balance()
            if 'USDT' in bal:
                return float(bal['USDT'].get('free') or bal['USDT'].get('total') or 0.0)
            return None
        except Exception as e:
            print(f"⚠️ Balance fetch error: {e}")
            return None

    def fetch_open_positions(self):
        if self.paper_mode or not self.exchange:
            return []
        try:
            positions = self.exchange.fetch_positions(params={'category': 'linear'})
            return [p for p in positions if float(p.get('contracts', 0) or 0) > 0]
        except Exception as e:
            print(f"⚠️ Positions fetch error: {e}")
            return []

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

    def place_market_order(self, symbol, notional, sl_price):
        if self.paper_mode or not self.exchange:
            return {'id': f'paper_{int(time.time())}', 'status': 'open'}

        try:
            ticker = self.exchange.fetch_ticker(symbol)
            price = float(ticker['last'])
            formatted_qty = float(self.exchange.amount_to_precision(symbol, notional / price))
            formatted_sl = float(self.exchange.price_to_precision(symbol, sl_price))

            params = {
                'stopLoss': formatted_sl,
                'category': 'linear'
            }

            order = self.exchange.create_order(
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
        if self.paper_mode or not self.exchange:
            return True
        try:
            formatted_qty = float(self.exchange.amount_to_precision(symbol, qty))
            self.exchange.create_order(
                symbol=symbol,
                type='market',
                side='sell',
                amount=formatted_qty,
                params={'reduceOnly': True, 'category': 'linear'}
            )
            return True
        except Exception as e:
            print(f"❌ Position Close Error ({symbol}): {e}")
            return False


# ============================================================================
#  5. LOCAL PC LIVE RUNNER CONTROLLER
# ============================================================================
class Strategy1LiveRunner:
    def __init__(self, timeframe='5m', paper_mode=False, is_demo=True,
                 api_key=None, api_secret=None, webhook_url=None,
                 initial_balance=10.0, circuit_breaker_floor=5.0, min_turnover=3_000_000,
                 max_notional=500.0, min_notional=5.0, max_concurrent_trades=3,
                 top_n_gainers=10, safety_sl=0.05, proxy_url=None,
                 atr_buffer=0.15, min_bar_atr=0.30, leverage=10.0, margin_pct=0.10):

        self.timeframe = timeframe
        self.max_concurrent_trades = max_concurrent_trades
        self.top_n_gainers = top_n_gainers
        self.webhook_url = webhook_url
        self.min_turnover = min_turnover
        self.circuit_breaker_floor = circuit_breaker_floor
        self.min_notional = min_notional
        self.max_notional = max_notional
        self.safety_sl_pct = safety_sl
        self.atr_buffer = atr_buffer
        self.min_bar_atr = min_bar_atr
        self.leverage = leverage
        self.margin_pct = margin_pct
        self.proxy_url = proxy_url

        self.client = LocalBybitClient(
            api_key=api_key,
            api_secret=api_secret,
            is_demo=is_demo,
            paper_mode=paper_mode,
            proxy_url=proxy_url
        )

        self.account_balance = initial_balance
        self.circuit_breaker_tripped = False
        self.active_positions = {}  # symbol -> position dict
        self.watch_symbols = []      # Current top 10 gainers
        self.trade_history = []
        self.log_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trade_logs', 'strategy_1_live_trades.csv')
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)

        # Synchronize balance from Bybit if live/demo
        live_bal = self.client.fetch_balance()
        if live_bal is not None and live_bal > 0:
            self.account_balance = live_bal
            print(f"💰 Synchronized Live Bybit Balance: ${self.account_balance:.4f} USDT")

        # Auto-recover orphaned active positions across restarts
        existing = self.client.fetch_open_positions()
        for pos in existing:
            sym = pos['symbol']
            raw_side = (pos.get('side') or pos.get('info', {}).get('side', '')).lower()
            side = 'LONG' if raw_side in ('buy', 'long') else 'SHORT'
            entry_p = float(pos.get('entryPrice') or 0.0)
            qty = float(pos.get('contracts') or 0.0)
            sl_default = entry_p * (1.0 - self.safety_sl_pct) if side == 'LONG' else entry_p * (1.0 + self.safety_sl_pct)
            sl_p = float(pos.get('stopLoss') or sl_default)

            self.active_positions[sym] = {
                'symbol': sym,
                'direction': side,
                'entry_price': entry_p,
                'sl_price': sl_p,
                'qty': qty,
                'order_notional': qty * entry_p,
                'margin_locked': (qty * entry_p) / self.leverage if self.leverage > 0 else (qty * entry_p),
                'bars_held': 0,
                'entry_time': time.time()
            }
            print(f"🔄 Recovered Active Exchange Position: {side} {sym} @ ${entry_p:.4f} (SL: ${sl_p:.4f})")

    def send_start_notification(self):
        mode_str = "PAPER TRADING" if self.client.paper_mode else ("BYBIT DEMO API" if self.client.is_demo else "LIVE MAINNET")
        send_discord_alert(
            webhook_url=self.webhook_url,
            title="🚀 Strategy 1 Local PC Live Engine Online",
            description=f"Strategy 1 (Top-10 Gainers / 3-Trade Concurrency) active on local PC in **{mode_str}** mode.",
            color=0x0099FF,
            fields=[
                {"name": "Max Concurrent Slots", "value": f"{self.max_concurrent_trades} Positions", "inline": True},
                {"name": "Scanner Pool", "value": f"Top {self.top_n_gainers} Daily Gainers", "inline": True},
                {"name": "Scan Frequency", "value": f"Every {self.timeframe} (on candle close)", "inline": True},
                {"name": "Account Balance", "value": f"${self.account_balance:.4f} USDT", "inline": True},
                {"name": "Safety Stop Loss", "value": f"-{self.safety_sl_pct * 100:.1f}%", "inline": True},
                {"name": "Leverage / Sizing", "value": f"{self.leverage:.0f}x Isolated | {self.margin_pct * 100:.0f}% Margin", "inline": True},
                {"name": "Circuit Breaker", "value": f"${self.circuit_breaker_floor:.2f} Hard Floor", "inline": True}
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

    def check_position_monitoring_symbol(self, sym, df):
        if sym not in self.active_positions:
            return

        last_closed = df.iloc[-2]
        c_price = float(last_closed['close'])
        l_price = float(last_closed['low'])
        ema_50 = float(last_closed['ema_slow'])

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
            friction = order_notional * 0.0013  # Taker fees + slippage model
            gross_pnl = (exit_price - entry_price) * qty
            net_pnl = gross_pnl - friction
            return_pct = (net_pnl / order_notional) * 100.0 if order_notional > 0 else 0.0

            self.account_balance += net_pnl

            now_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            print(f"\n🚨 [{now_str} UTC] POSITION EXITED [{sym}] | Reason: {exit_reason}")
            print(f"   Entry: ${entry_price:.4f} | Exit: ${exit_price:.4f} | Held: {bars_held} bars (5m)")
            print(f"   Net PnL: ${net_pnl:+.4f} ({return_pct:+.2f}%) | Updated Balance: ${self.account_balance:.4f}\n")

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
                    {"name": "Bars Held", "value": f"{bars_held} bars (5m)", "inline": True},
                    {"name": "Updated Balance", "value": f"${self.account_balance:.4f} USDT", "inline": False}
                ]
            )

            trade_record = {
                'timestamp': now_str,
                'symbol': sym,
                'direction': 'LONG',
                'entry_price': entry_price,
                'exit_price': exit_price,
                'sl_price': curr_sl,
                'qty': qty,
                'order_notional': order_notional,
                'net_pnl': net_pnl,
                'return_pct': return_pct,
                'ending_balance': self.account_balance,
                'exit_reason': exit_reason,
                'bars_held': bars_held
            }
            self.trade_history.append(trade_record)
            self.log_trade_to_csv(trade_record)

            del self.active_positions[sym]
            self.check_circuit_breaker()

    def evaluate_signals_and_execute_symbol(self, sym, df):
        if self.circuit_breaker_tripped or self.check_circuit_breaker():
            return False
        if len(df) < 55 or sym in self.active_positions:
            return False
        if len(self.active_positions) >= self.max_concurrent_trades:
            return False

        last = df.iloc[-2]
        if last['long_signal']:
            entry_price = float(last['close'])

            min_margin = self.min_notional / self.leverage if self.leverage > 0 else self.min_notional
            max_margin = self.max_notional / self.leverage if self.leverage > 0 else self.max_notional

            ideal_margin = self.account_balance * self.margin_pct
            margin_locked = max(min_margin, ideal_margin)
            margin_locked = min(margin_locked, max_margin)
            margin_locked = min(margin_locked, self.account_balance * 0.90)

            order_notional = min(margin_locked * self.leverage, self.max_notional)
            if order_notional < self.min_notional:
                return False

            qty = order_notional / entry_price if entry_price > 0 else 0.0
            sl_price = entry_price * (1.0 - self.safety_sl_pct)

            now_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            print(f"\n⚡ [{now_str} UTC] NEW SIGNAL DETECTED [{sym}] | Side: LONG")
            print(f"   Entry: ${entry_price:.4f} | Safety SL (-{self.safety_sl_pct * 100:.1f}%): ${sl_price:.4f}")
            print(f"   Notional: ${order_notional:.2f} (${margin_locked:.2f} Margin @ {self.leverage:.0f}x Leverage)")
            print(f"   Active Slots: {len(self.active_positions) + 1}/{self.max_concurrent_trades}")

            self.client.set_leverage_and_margin(sym, leverage=int(self.leverage))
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
                return True
        return False

    def log_trade_to_csv(self, record):
        try:
            df_rec = pd.DataFrame([record])
            write_header = not os.path.exists(self.log_file) or os.path.getsize(self.log_file) == 0
            df_rec.to_csv(self.log_file, mode='a', header=write_header, index=False)
        except Exception as e:
            print(f"⚠️ Failed to write trade log: {e}")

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

    def run_cycle(self):
        """
        Single 5-minute execution cycle:
        1. Manage active positions (exit checks on EMA 50 invalidation / SL).
        2. If slots are open (< max_concurrent_trades), scan Top 10 Gainers and evaluate entries.
        3. Keep monitoring active positions.
        """
        now_utc = datetime.now(timezone.utc)
        now_ist = now_utc + timedelta(hours=5, minutes=30)
        t_str = f"{now_utc.strftime('%H:%M:%S')} UTC / {now_ist.strftime('%H:%M:%S')} IST"

        # Update live balance
        live_bal = self.client.fetch_balance()
        if live_bal is not None and live_bal > 0:
            self.account_balance = live_bal

        if self.check_circuit_breaker():
            return

        # --------------------------------------------------------------------
        # Step 1: Manage Exits for all Currently Active Positions
        # --------------------------------------------------------------------
        active_syms = list(self.active_positions.keys())
        for sym in active_syms:
            ohlcv = self.client.fetch_ohlcv(sym, timeframe=self.timeframe, limit=100)
            if ohlcv and len(ohlcv) >= 55:
                df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df = compute_strategy_1_indicators(df, atr_buffer=self.atr_buffer, min_bar_atr=self.min_bar_atr)
                self.check_position_monitoring_symbol(sym, df)

        # --------------------------------------------------------------------
        # Step 2: Check Available Slots & Scan Top 10 Gainers for Entries
        # --------------------------------------------------------------------
        slots_left = self.max_concurrent_trades - len(self.active_positions)

        if slots_left > 0:
            print(f"\n[{t_str}] 🔍 {slots_left}/{self.max_concurrent_trades} Trade Slot(s) Available. Scanning Top {self.top_n_gainers} Gainers...")
            gainers = scan_top_gainers(
                min_turnover=self.min_turnover,
                top_n=self.top_n_gainers,
                proxy_url=self.proxy_url
            )

            if gainers:
                self.watch_symbols = [g['symbol'] for g in gainers]
                g_display = [f"{g['symbol']} ({g['change_pct']:+.2f}%)" for g in gainers]
                print(f"[{t_str}] 🏆 Top {len(gainers)} Gainers: {g_display}")

                for g in gainers:
                    if len(self.active_positions) >= self.max_concurrent_trades:
                        print(f"[{t_str}] 🎯 All {self.max_concurrent_trades} slots filled. Halting entry scan.")
                        break

                    sym = g['symbol']
                    if sym in self.active_positions:
                        continue

                    ohlcv = self.client.fetch_ohlcv(sym, timeframe=self.timeframe, limit=100)
                    if ohlcv and len(ohlcv) >= 55:
                        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                        df = compute_strategy_1_indicators(df, atr_buffer=self.atr_buffer, min_bar_atr=self.min_bar_atr)
                        self.evaluate_signals_and_execute_symbol(sym, df)
            else:
                print(f"[{t_str}] ℹ️ No candidate pairs found above ${self.min_turnover:,.0f} turnover.")
        else:
            print(f"\n[{t_str}] 🔒 All {self.max_concurrent_trades} Slots Active: {list(self.active_positions.keys())}. Skipping candidate scan.")

        self.print_status_bar()

    def run_loop(self):
        tf_secs = 300  # 5 minutes
        print("=" * 85)
        print(" ⚡ STRATEGY 1 (EMA 50 + ATR CHOP) LOCAL PC LIVE TRADING ENGINE ⚡ ".center(85))
        print("=" * 85)
        print(f" Concurrency Limit    : {self.max_concurrent_trades} Simultaneous Active Positions")
        print(f" Top-Gainer Scanner   : Top {self.top_n_gainers} Gainers (Scanned every 5m when slot is available)")
        print(f" Timeframe Interval   : {self.timeframe} Candles")
        print(f" Account Risk Model   : ${self.account_balance:.2f} USDT Equity | {self.margin_pct * 100:.0f}% Margin @ {self.leverage:.0f}x Leverage")
        print(f" Order Guardrails     : Min ${self.min_notional:.2f} | Max Notional Cap: ${self.max_notional:.2f}")
        print(f" Safety Stop Loss     : -{self.safety_sl_pct * 100:.1f}% Safety Stop Registered on Exchange")
        print(f" ATR Chop Filters     : Buffer {self.atr_buffer:.2f}x ATR | Anti-Doji Range >= {self.min_bar_atr:.2f}x ATR")
        print(f" Instrument Filters   : stTag!=1 | isPreListing=False | status=Trading | deliveryTime=0 | LinearPerpetual")
        print(f" Circuit Breaker Floor: ${self.circuit_breaker_floor:.2f} Hard Kill-Switch")
        print(f" Mode                 : {'PAPER TRADING (Simulation)' if self.client.paper_mode else ('BYBIT DEMO API' if self.client.is_demo else 'LIVE MAINNET')}")
        print(f" Trade Logs Location  : {self.log_file}")
        print("=" * 85 + "\n")

        self.send_start_notification()

        # Run initial cycle immediately upon launch
        self.run_cycle()

        while True:
            try:
                now_sec = time.time()
                # Align to 5-minute boundary with 2-second offset to ensure candle close
                sleep_time = tf_secs - (now_sec % tf_secs) + 2.0
                time.sleep(max(3.0, sleep_time))

                self.run_cycle()

            except KeyboardInterrupt:
                print("\n\n🛑 Local PC Live Runner stopped gracefully by user.")
                break
            except Exception as e:
                print(f"\n⚠️ Unexpected error in polling loop: {e}. Retrying in 10 seconds...")
                time.sleep(10.0)


# ============================================================================
#  6. MAIN ENTRY POINT
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="AlgoForex PULSE — Strategy 1 Local PC Live Trading Engine",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('--timeframe', type=str, default='5m', choices=['1m', '5m', '15m'],
                        help='Strategy timeframe interval (default: 5m)')
    parser.add_argument('--top_n', type=int, default=10,
                        help='Number of top gainers to scan each 5m (default: 10)')
    parser.add_argument('--max_trades', type=int, default=3,
                        help='Maximum concurrent active positions allowed (default: 3)')
    parser.add_argument('--paper', action='store_true', default=False,
                        help='Force paper trading mode (dry run simulation with live data)')
    parser.add_argument('--live', action='store_true', default=False,
                        help='Enable live mainnet trading (Default uses Bybit Demo if BYBIT_DEMO=true)')
    parser.add_argument('--min_turnover', type=float, default=3_000_000,
                        help='Minimum 24h turnover filter for top gainers scanner (default: $3,000,000 USDT)')
    parser.add_argument('--safety_sl', type=float, default=0.05,
                        help='Safety Stop Loss percentage (default: 0.05 = 5.0%%)')
    parser.add_argument('--min_notional', type=float, default=5.0,
                        help='Minimum order notional in USD (default: $5.00)')
    parser.add_argument('--max_notional', type=float, default=500.0,
                        help='Maximum order notional cap in USD (default: $500.00)')
    parser.add_argument('--margin_pct', type=float, default=0.10,
                        help='Margin fraction per trade (default: 0.10 = 10%%)')
    parser.add_argument('--leverage', type=float, default=10.0,
                        help='Leverage multiplier (default: 10x)')
    parser.add_argument('--atr_buffer', type=float, default=0.15,
                        help='ATR clearance buffer above EMA 50 (default: 0.15 = 15%% ATR)')
    parser.add_argument('--min_bar_atr', type=float, default=0.30,
                        help='Minimum candle range as fraction of ATR (default: 0.30 = 30%% ATR)')
    parser.add_argument('--proxy', type=str, default=None,
                        help='Optional HTTP/HTTPS proxy URL')

    args = parser.parse_args()

    api_key = os.getenv('BYBIT_API_KEY', '').strip()
    api_secret = os.getenv('BYBIT_API_SECRET', '').strip()
    webhook_url = os.getenv('DISCORD_WEBHOOK_URL', '').strip()
    proxy_url = args.proxy or os.getenv('BYBIT_PROXY') or os.getenv('HTTPS_PROXY') or os.getenv('HTTP_PROXY')

    # Determine execution mode:
    # If --live is explicitly passed, run mainnet (is_demo=False).
    # Otherwise check BYBIT_DEMO in .env (default: True).
    if args.live:
        is_demo = False
    else:
        is_demo = os.getenv('BYBIT_DEMO', 'true').lower() in ('true', '1', 'yes')

    paper_mode = args.paper or not (api_key and api_secret)

    try:
        init_bal = float(os.getenv('INITIAL_BALANCE', '10.0'))
    except ValueError:
        init_bal = 10.0

    try:
        cb_floor = float(os.getenv('CIRCUIT_BREAKER_FLOOR', '5.0'))
    except ValueError:
        cb_floor = 5.0

    runner = Strategy1LiveRunner(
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
        min_notional=args.min_notional,
        max_concurrent_trades=args.max_trades,
        top_n_gainers=args.top_n,
        safety_sl=args.safety_sl,
        proxy_url=proxy_url,
        atr_buffer=args.atr_buffer,
        min_bar_atr=args.min_bar_atr,
        leverage=args.leverage,
        margin_pct=args.margin_pct
    )

    runner.run_loop()


if __name__ == '__main__':
    main()
