"""Real-Time Live Execution Engine for Bybit Lean Regime.

Connects to Bybit V5 Public Linear WebSocket (wss://stream.bybit.com/v5/public/linear)
and REST endpoints (https://api.bybit.com) for real-time 15m market data.
Supports dual execution modes:
- '--mode paper': Local simulated fills against live market prices (zero API keys required).
- '--mode bybit-demo': Real-time authenticated trading on Bybit Demo (https://api-demo.bybit.com).

Hardened against live production failure modes (Step 8):
1. Live Open Interest & Funding sync on candle close.
2. Crash-proof state persistence backed by DuckDB (data/live_journal.duckdb).
3. Zombie WebSocket watchdog with automatic REST catch-up.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import os
import signal
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import aiohttp
import duckdb
import numpy as np
import pandas as pd
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# Ensure repo root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data_loader import calculate_clv_and_delta
from src.regime_core import calculate_regime_signals, compute_cross_sectional_breadth
from src.universe import UniverseSelector

# Setup basic logging to file to keep console clean for Rich dashboard
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/live_executor.log",
    filemode="a",
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("live_executor")

console = Console()

# Bybit Endpoints
PUBLIC_REST_URL = "https://api.bybit.com"
PUBLIC_WS_URL = "wss://stream.bybit.com/v5/public/linear"
DEMO_REST_URL = "https://api-demo.bybit.com"
JOURNAL_DB_PATH = "data/live_journal.duckdb"

# Strategy Invariants (Step 5 Locked)
MAX_CONCURRENT_POSITIONS = 4
RISK_PER_TRADE_PCT = 0.01          # 1.0% equity risk per trade (1R)
MAX_NOTIONAL_CAP_PCT = 2.50        # Volatility-adjusted leverage cap: 2.5x equity notional
COOLDOWN_BARS = 16                 # 16 bars (4 hours) per symbol cooldown
FEE_COVERED_BE_PCT = 0.0020        # +0.20% fee-covered breakeven buffer

# 2x Doubled Stress-Test Friction Model
TAKER_FEE_PCT = 0.00110            # 0.110%
TAKER_SLIPPAGE_PCT = 0.00060       # 0.060% (Total taker friction = 0.170%)
MAKER_FEE_PCT = 0.00040            # 0.040%
MAKER_SLIPPAGE_PCT = 0.00000       # 0.000%


def get_capital_tier_params(equity: float) -> Tuple[str, int, float, float]:
    """Return (tier_name, max_positions, risk_pct, max_leverage) based on mark-to-market equity.
    
    Tiers (Step 9 Production Invariants):
    - equity < 50.0: ("MICRO_10", 1 slot, 2.0% risk, max 5.0x notional)
    - 50.0 <= equity < 250.0: ("STARTER_100", 2 slots, 1.5% risk, max 3.5x notional)
    - equity >= 250.0: ("FULL_250+", 4 slots, 1.0% risk, max 2.5x notional)
    """
    if equity < 50.0:
        return "MICRO_10", 1, 0.020, 5.0
    elif equity < 250.0:
        return "STARTER_100", 2, 0.015, 3.5
    else:
        return "FULL_250+", 4, 0.010, 2.5


def round_step(val: float, step: float) -> float:
    """Quantize quantity down to the nearest allowed qtyStep."""
    if step <= 0:
        return val
    step_str = f"{step:.8f}".rstrip("0")
    decimals = len(step_str.split(".")[1]) if "." in step_str else 0
    rounded = math.floor(val / step) * step
    return round(rounded, decimals)


def round_tick(price: float, tick: float) -> float:
    """Quantize price to the nearest allowed tickSize."""
    if tick <= 0:
        return price
    tick_str = f"{tick:.8f}".rstrip("0")
    decimals = len(tick_str.split(".")[1]) if "." in tick_str else 0
    rounded = round(price / tick) * tick
    return round(rounded, decimals)


@dataclass
class InstrumentFilter:
    """Bybit V5 symbol trading rules."""
    symbol: str
    qty_step: float = 1.0
    min_qty: float = 1.0
    max_qty: float = 1_000_000.0
    tick_size: float = 0.0001
    min_notional: float = 5.0


@dataclass
class SymbolBuffer:
    """In-memory rolling buffer for a single symbol."""
    symbol: str
    klines_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    last_price: float = 0.0
    bid1_price: float = 0.0
    ask1_price: float = 0.0
    open_interest: float = 0.0
    funding_rate: float = 0.0
    price_24h_pcnt: float = 0.0
    poc: float = 0.0
    vah: float = 0.0
    val: float = 0.0
    delta_z: float = 0.0
    last_signal_name: Optional[str] = None
    last_signal_time: Optional[int] = None
    cooldown_until_ts: int = 0
    forming_bar: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Position:
    """Live or paper active position record."""
    symbol: str
    regime_mode: str
    side: str                          # "Buy" or "Sell"
    direction: int                     # 1 for Buy, -1 for Sell
    entry_price: float
    current_price: float
    qty: float                         # Initial total units
    remaining_qty: float               # Remaining open units
    sl_price: float                    # Active stop-loss price
    original_sl_price: float
    tp1_price: float
    tp2_price: float
    tp1_qty: float
    tp2_qty: float
    tp1_hit: bool = False
    be_activated: bool = False
    entry_time: float = field(default_factory=time.time)
    unrealized_pnl: float = 0.0
    unrealized_pnl_pct: float = 0.0
    entry_order_id: str = ""
    tp1_order_id: str = ""
    tp2_order_id: str = ""
    breadth_at_entry: float = 0.50
    trade_id: str = field(default_factory=lambda: f"tr_{uuid.uuid4().hex[:8]}")
    tp1_pnl: float = 0.0
    total_fees_paid: float = 0.0


class LiveJournalManager:
    """Crash-proof persistence manager backed by DuckDB using short-lived connections."""

    def __init__(self, db_path: str = JOURNAL_DB_PATH) -> None:
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Create journal tables if they do not exist."""
        with duckdb.connect(self.db_path) as con:
            con.execute("""
            CREATE TABLE IF NOT EXISTS account_state (
                mode VARCHAR PRIMARY KEY,
                equity DOUBLE,
                realized_pnl DOUBLE,
                deposited_capital DOUBLE DEFAULT 0.0,
                updated_at TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS capital_deposits (
                deposit_id VARCHAR PRIMARY KEY,
                mode VARCHAR,
                amount_usd DOUBLE,
                equity_after DOUBLE,
                timestamp TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS active_positions (
                symbol VARCHAR PRIMARY KEY,
                mode VARCHAR,
                side VARCHAR,
                entry_price DOUBLE,
                sl_price DOUBLE,
                tp1_price DOUBLE,
                tp2_price DOUBLE,
                initial_qty DOUBLE,
                remaining_qty DOUBLE,
                tp1_hit BOOLEAN,
                entry_time DOUBLE,
                breadth_at_entry DOUBLE
            );
            CREATE TABLE IF NOT EXISTS closed_trades (
                trade_id VARCHAR PRIMARY KEY,
                symbol VARCHAR,
                regime_mode VARCHAR,
                side VARCHAR,
                entry_price DOUBLE,
                exit_price DOUBLE,
                tp1_hit BOOLEAN,
                tp2_hit BOOLEAN,
                pnl_usd DOUBLE,
                pnl_r DOUBLE,
                fees_paid DOUBLE,
                entry_time TIMESTAMP,
                exit_time TIMESTAMP,
                breadth_at_entry DOUBLE
            );
            CREATE TABLE IF NOT EXISTS symbol_cooldowns (
                symbol VARCHAR PRIMARY KEY,
                cooldown_until_ms BIGINT
            );
            """)
            try:
                con.execute("ALTER TABLE account_state ADD COLUMN deposited_capital DOUBLE DEFAULT 0.0;")
            except Exception:
                pass

    def save_account_state(self, mode: str, equity: float, realized_pnl: float, deposited_capital: Optional[float] = None) -> None:
        """Persist latest account equity, realized PnL, and deposited capital."""
        try:
            with duckdb.connect(self.db_path) as con:
                if deposited_capital is None:
                    res = con.execute("SELECT deposited_capital FROM account_state WHERE mode = ?", (mode,)).fetchone()
                    deposited_capital = float(res[0]) if (res and res[0] is not None and float(res[0]) > 0) else float(equity)
                con.execute("""
                    INSERT INTO account_state (mode, equity, realized_pnl, deposited_capital, updated_at)
                    VALUES (?, ?, ?, ?, now())
                    ON CONFLICT (mode) DO UPDATE SET
                        equity = EXCLUDED.equity,
                        realized_pnl = EXCLUDED.realized_pnl,
                        deposited_capital = EXCLUDED.deposited_capital,
                        updated_at = EXCLUDED.updated_at
                """, (mode, float(equity), float(realized_pnl), float(deposited_capital)))
        except Exception as e:
            logger.error("Failed to save account state to journal: %s", e)

    def load_account_state(self, mode: str) -> Optional[Dict[str, Any]]:
        """Load persisted account equity, realized PnL, and deposited capital."""
        try:
            with duckdb.connect(self.db_path) as con:
                res = con.execute(
                    "SELECT mode, equity, realized_pnl, deposited_capital, updated_at FROM account_state WHERE mode = ?",
                    (mode,),
                ).fetchone()
                if res:
                    dep = float(res[3]) if res[3] is not None and float(res[3]) > 0 else float(res[1])
                    return {
                        "mode": res[0],
                        "equity": float(res[1]),
                        "realized_pnl": float(res[2]),
                        "deposited_capital": dep,
                        "updated_at": res[4],
                    }
        except Exception as e:
            logger.error("Failed to load account state from journal: %s", e)
        return None

    def record_deposit(self, mode: str, amount_usd: float) -> Tuple[float, float]:
        """Record weekly capital deposit in DuckDB journal, updating equity and deposited_capital."""
        with duckdb.connect(self.db_path) as con:
            res = con.execute("SELECT equity, deposited_capital FROM account_state WHERE mode = ?", (mode,)).fetchone()
            cur_eq = float(res[0]) if res else 10.0
            cur_dep = float(res[1]) if res and res[1] is not None else cur_eq
            new_eq = cur_eq + float(amount_usd)
            new_dep = cur_dep + float(amount_usd)
            dep_id = str(uuid.uuid4())[:8]

            con.execute(
                "INSERT INTO capital_deposits VALUES (?, ?, ?, ?, now())",
                (dep_id, mode, float(amount_usd), new_eq),
            )
            con.execute("""
                INSERT INTO account_state (mode, equity, realized_pnl, deposited_capital, updated_at)
                VALUES (?, ?, 0.0, ?, now())
                ON CONFLICT (mode) DO UPDATE SET
                    equity = EXCLUDED.equity,
                    deposited_capital = EXCLUDED.deposited_capital,
                    updated_at = EXCLUDED.updated_at
            """, (mode, new_eq, new_dep))
            return new_dep, new_eq

    def reset_journal(self, mode: Optional[str] = None, initial_equity: float = 10.0) -> None:
        """Wipe old journal state and initialize clean starting balance for all modes."""
        if isinstance(mode, (int, float)):
            initial_equity = float(mode)
            mode = None
        with duckdb.connect(self.db_path) as con:
            con.execute("DELETE FROM active_positions;")
            con.execute("DELETE FROM closed_trades;")
            con.execute("DELETE FROM symbol_cooldowns;")
            con.execute("DELETE FROM capital_deposits;")
            con.execute("DELETE FROM account_state;")
            for m in ["paper", "bybit-demo", "bybit-live"]:
                eq = float(initial_equity) if (m == mode or mode is None) else 10.0
                con.execute(
                    "INSERT INTO account_state (mode, equity, realized_pnl, deposited_capital, updated_at) VALUES (?, ?, 0.0, ?, now())",
                    (m, eq, eq),
                )

    def save_active_position(self, pos: Position, mode: str) -> None:
        """Persist or update an active position."""
        try:
            with duckdb.connect(self.db_path) as con:
                con.execute("""
                    INSERT INTO active_positions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (symbol) DO UPDATE SET
                        mode = EXCLUDED.mode,
                        side = EXCLUDED.side,
                        entry_price = EXCLUDED.entry_price,
                        sl_price = EXCLUDED.sl_price,
                        tp1_price = EXCLUDED.tp1_price,
                        tp2_price = EXCLUDED.tp2_price,
                        initial_qty = EXCLUDED.initial_qty,
                        remaining_qty = EXCLUDED.remaining_qty,
                        tp1_hit = EXCLUDED.tp1_hit,
                        entry_time = EXCLUDED.entry_time,
                        breadth_at_entry = EXCLUDED.breadth_at_entry
                """, (
                    pos.symbol,
                    mode,
                    pos.side,
                    float(pos.entry_price),
                    float(pos.sl_price),
                    float(pos.tp1_price),
                    float(pos.tp2_price),
                    float(pos.qty),
                    float(pos.remaining_qty),
                    bool(pos.tp1_hit),
                    float(pos.entry_time),
                    float(pos.breadth_at_entry),
                ))
        except Exception as e:
            logger.error("Failed to save active position %s: %s", pos.symbol, e)

    def delete_active_position(self, symbol: str) -> None:
        """Remove a closed position from active positions."""
        try:
            with duckdb.connect(self.db_path) as con:
                con.execute("DELETE FROM active_positions WHERE symbol = ?", (symbol,))
        except Exception as e:
            logger.error("Failed to delete active position %s: %s", symbol, e)

    def load_active_positions(self, mode: str) -> List[Dict[str, Any]]:
        """Load all active positions for the current mode."""
        try:
            with duckdb.connect(self.db_path) as con:
                rows = con.execute("""
                    SELECT symbol, mode, side, entry_price, sl_price, tp1_price, tp2_price,
                           initial_qty, remaining_qty, tp1_hit, entry_time, breadth_at_entry
                    FROM active_positions WHERE mode = ?
                """, (mode,)).fetchall()
                cols = [
                    "symbol", "mode", "side", "entry_price", "sl_price", "tp1_price", "tp2_price",
                    "initial_qty", "remaining_qty", "tp1_hit", "entry_time", "breadth_at_entry",
                ]
                return [dict(zip(cols, r)) for r in rows]
        except Exception as e:
            logger.error("Failed to load active positions from journal: %s", e)
            return []

    def record_closed_trade(
        self,
        trade_id: str,
        symbol: str,
        regime_mode: str,
        side: str,
        entry_price: float,
        exit_price: float,
        tp1_hit: bool,
        tp2_hit: bool,
        pnl_usd: float,
        pnl_r: float,
        fees_paid: float,
        entry_time: float,
        exit_time: float,
        breadth_at_entry: float,
    ) -> None:
        """Record completed trade details for journal reporting."""
        try:
            t_entry = datetime.fromtimestamp(entry_time, tz=timezone.utc)
            t_exit = datetime.fromtimestamp(exit_time, tz=timezone.utc)
            with duckdb.connect(self.db_path) as con:
                con.execute("""
                    INSERT INTO closed_trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (trade_id) DO UPDATE SET
                        symbol = EXCLUDED.symbol,
                        regime_mode = EXCLUDED.regime_mode,
                        side = EXCLUDED.side,
                        entry_price = EXCLUDED.entry_price,
                        exit_price = EXCLUDED.exit_price,
                        tp1_hit = EXCLUDED.tp1_hit,
                        tp2_hit = EXCLUDED.tp2_hit,
                        pnl_usd = EXCLUDED.pnl_usd,
                        pnl_r = EXCLUDED.pnl_r,
                        fees_paid = EXCLUDED.fees_paid,
                        entry_time = EXCLUDED.entry_time,
                        exit_time = EXCLUDED.exit_time,
                        breadth_at_entry = EXCLUDED.breadth_at_entry
                """, (
                    trade_id,
                    symbol,
                    regime_mode,
                    side,
                    float(entry_price),
                    float(exit_price),
                    bool(tp1_hit),
                    bool(tp2_hit),
                    float(pnl_usd),
                    float(pnl_r),
                    float(fees_paid),
                    t_entry,
                    t_exit,
                    float(breadth_at_entry),
                ))
        except Exception as e:
            logger.error("Failed to record closed trade %s: %s", trade_id, e)

    def save_symbol_cooldown(self, symbol: str, cooldown_until_ms: int) -> None:
        """Save symbol cooldown expiry timestamp in milliseconds."""
        try:
            with duckdb.connect(self.db_path) as con:
                con.execute("""
                    INSERT INTO symbol_cooldowns VALUES (?, ?)
                    ON CONFLICT (symbol) DO UPDATE SET cooldown_until_ms = EXCLUDED.cooldown_until_ms
                """, (symbol, int(cooldown_until_ms)))
        except Exception as e:
            logger.error("Failed to save symbol cooldown for %s: %s", symbol, e)

    def load_symbol_cooldowns(self) -> Dict[str, int]:
        """Load all active (unexpired) symbol cooldowns."""
        try:
            with duckdb.connect(self.db_path) as con:
                now_ms = int(time.time() * 1000)
                rows = con.execute(
                    "SELECT symbol, cooldown_until_ms FROM symbol_cooldowns WHERE cooldown_until_ms > ?",
                    (now_ms,),
                ).fetchall()
                return {r[0]: int(r[1]) for r in rows}
        except Exception as e:
            logger.error("Failed to load symbol cooldowns from journal: %s", e)
            return {}


class PaperExecutionEngine:
    """Local high-fidelity execution simulation with locked 2x stress friction."""

    def __init__(self, initial_equity: float = 10.0, journal: Optional[LiveJournalManager] = None) -> None:
        self.initial_equity = initial_equity
        self.cash = initial_equity
        self.realized_pnl = 0.0
        self.positions: Dict[str, Position] = {}
        self.closed_trades: List[Dict[str, Any]] = []
        self.journal = journal

    def get_equity(self, current_prices: Optional[Dict[str, float]] = None) -> float:
        """Calculate total mark-to-market portfolio equity."""
        u_pnl = 0.0
        if current_prices:
            for sym, pos in self.positions.items():
                price = current_prices.get(sym, pos.current_price)
                if pos.direction == 1:
                    u_pnl += (price - pos.entry_price) * pos.remaining_qty
                else:
                    u_pnl += (pos.entry_price - price) * pos.remaining_qty
        return self.cash + u_pnl

    def can_open_position(self, symbol: str, cooldown_until_ts: int, now_ms: int, current_equity: Optional[float] = None) -> Tuple[bool, str]:
        """Verify portfolio constraints against active capital tier."""
        eq = current_equity if current_equity is not None else self.get_equity()
        tier_name, max_pos, _, _ = get_capital_tier_params(eq)
        if len(self.positions) >= max_pos:
            return False, f"Max {max_pos} concurrent positions reached for tier {tier_name}"
        if symbol in self.positions:
            return False, f"Position already open for {symbol}"
        if now_ms < cooldown_until_ts:
            remaining_min = (cooldown_until_ts - now_ms) / 60000.0
            return False, f"Symbol cooldown active ({remaining_min:.1f}m remaining)"
        return True, "OK"

    def execute_signal(
        self,
        symbol: str,
        signal_name: str,
        direction: int,
        entry_price: float,
        sl_price: float,
        tp1_price: float,
        tp2_price: float,
        tp1_ratio: float,
        tp2_ratio: float,
        filt: InstrumentFilter,
        event_log_callback,
        breadth_at_entry: float = 0.50,
    ) -> Optional[Position]:
        """Execute paper market entry with micro-capital tiering, Bybit $5.50 min-notional guard, and TP2 auto-merge."""
        equity = self.get_equity()
        tier_name, max_pos, risk_pct, max_lev = get_capital_tier_params(equity)
        risk_dollars = equity * risk_pct
        stop_pct = abs(entry_price - sl_price) / entry_price
        notional = min(risk_dollars / max(stop_pct, 0.006), equity * max_lev)

        raw_qty = notional / entry_price
        qty = round_step(raw_qty, filt.qty_step)

        # Bybit $5.50 Min-Notional Guard
        entry_notional = qty * entry_price
        if entry_notional < 5.50 or qty < filt.min_qty:
            event_log_callback(f"[PAPER] Entry notional ${entry_notional:.2f} or qty {qty} < $5.50/min_qty for {symbol} - skipped.")
            return None

        # Apply 2x taker friction on market entry: 0.110% fee + 0.060% slippage = 0.170%
        entry_friction = qty * entry_price * (TAKER_FEE_PCT + TAKER_SLIPPAGE_PCT)
        self.cash -= entry_friction

        # Smart TP2 Auto-Merge: if runner notional < $5.50 or runner qty < min_qty, merge 100% into TP1
        raw_tp1_qty = round_step(qty * tp1_ratio, filt.qty_step)
        raw_tp2_qty = qty - raw_tp1_qty
        tp2_notional = raw_tp2_qty * tp2_price

        if tp2_notional < 5.50 or raw_tp2_qty < filt.min_qty:
            tp1_qty = qty
            tp2_qty = 0.0
            event_log_callback(f" [yellow]• TP2 notional (${tp2_notional:.2f}) < $5.50 - auto-merged 100% ({qty}) into TP1[/yellow]")
        else:
            tp1_qty = raw_tp1_qty
            tp2_qty = raw_tp2_qty

        pos = Position(
            symbol=symbol,
            regime_mode=signal_name,
            side="Buy" if direction == 1 else "Sell",
            direction=direction,
            entry_price=entry_price,
            current_price=entry_price,
            qty=qty,
            remaining_qty=qty,
            sl_price=sl_price,
            original_sl_price=sl_price,
            tp1_price=tp1_price,
            tp2_price=tp2_price,
            tp1_qty=tp1_qty,
            tp2_qty=tp2_qty,
            entry_time=time.time(),
            breadth_at_entry=breadth_at_entry,
            total_fees_paid=entry_friction,
        )
        self.positions[symbol] = pos

        if self.journal:
            self.journal.save_active_position(pos, "paper")
            self.journal.save_account_state("paper", self.get_equity(), self.realized_pnl)

        event_log_callback(
            f"[bold green]▶ [ENTRY] {pos.side} {qty:,.2f} {symbol} @ ${entry_price:.4f} "
            f"({signal_name}) SL=${sl_price:.4f} TP1=${tp1_price:.4f}[/bold green]"
        )
        return pos

    def update_positions(
        self,
        buffers: Dict[str, SymbolBuffer],
        now_ms: int,
        event_log_callback,
    ) -> None:
        """Evaluate open paper positions against tick prices (SL, TP1, TP2, BE)."""
        closed_symbols = []

        for sym, pos in list(self.positions.items()):
            buf = buffers.get(sym)
            if not buf or buf.last_price <= 0:
                continue

            price = buf.last_price
            pos.current_price = price

            # Mark to market
            if pos.direction == 1:
                u_pnl = (price - pos.entry_price) * pos.remaining_qty
            else:
                u_pnl = (pos.entry_price - price) * pos.remaining_qty
            pos.unrealized_pnl = u_pnl
            pos.unrealized_pnl_pct = (u_pnl / (pos.remaining_qty * pos.entry_price)) * 100.0 if pos.remaining_qty > 0 else 0.0

            # 1. Stop-Loss Trigger Check
            sl_triggered = (pos.direction == 1 and price <= pos.sl_price) or (pos.direction == -1 and price >= pos.sl_price)
            if sl_triggered:
                # Deduct 2x taker exit friction (0.170%)
                exit_val = pos.remaining_qty * pos.sl_price
                friction = exit_val * (TAKER_FEE_PCT + TAKER_SLIPPAGE_PCT)
                trade_pnl = (pos.sl_price - pos.entry_price) * pos.remaining_qty if pos.direction == 1 else (pos.entry_price - pos.sl_price) * pos.remaining_qty
                net_pnl = trade_pnl - friction

                self.cash += net_pnl
                self.realized_pnl += net_pnl
                buf.cooldown_until_ts = now_ms + (COOLDOWN_BARS * 15 * 60 * 1000)

                pos.total_fees_paid += friction
                total_trade_pnl = pos.tp1_pnl + net_pnl
                initial_risk = pos.qty * abs(pos.entry_price - pos.original_sl_price)
                pnl_r = total_trade_pnl / max(initial_risk, 1e-4)

                if self.journal:
                    self.journal.record_closed_trade(
                        trade_id=pos.trade_id,
                        symbol=pos.symbol,
                        regime_mode=pos.regime_mode,
                        side=pos.side,
                        entry_price=pos.entry_price,
                        exit_price=pos.sl_price,
                        tp1_hit=pos.tp1_hit,
                        tp2_hit=False,
                        pnl_usd=total_trade_pnl,
                        pnl_r=pnl_r,
                        fees_paid=pos.total_fees_paid,
                        entry_time=pos.entry_time,
                        exit_time=time.time(),
                        breadth_at_entry=pos.breadth_at_entry,
                    )
                    self.journal.delete_active_position(sym)
                    self.journal.save_symbol_cooldown(sym, buf.cooldown_until_ts)
                    self.journal.save_account_state("paper", self.get_equity(), self.realized_pnl)

                be_text = " [FEES-COVERED BE]" if pos.be_activated else " [STOP-LOSS]"
                event_log_callback(
                    f"[bold red]✖ {be_text} {pos.symbol} closed @ ${pos.sl_price:.4f} | "
                    f"PnL: ${net_pnl:+.2f}[/bold red]"
                )
                closed_symbols.append(sym)
                continue

            # 2. TP1 Trigger Check
            if not pos.tp1_hit:
                tp1_triggered = (pos.direction == 1 and price >= pos.tp1_price) or (pos.direction == -1 and price <= pos.tp1_price)
                if tp1_triggered:
                    pos.tp1_hit = True
                    # Deduct maker fee on passive limit fill (0.040%)
                    fill_val = pos.tp1_qty * pos.tp1_price
                    friction = fill_val * (MAKER_FEE_PCT + MAKER_SLIPPAGE_PCT)
                    trade_pnl = (pos.tp1_price - pos.entry_price) * pos.tp1_qty if pos.direction == 1 else (pos.entry_price - pos.tp1_price) * pos.tp1_qty
                    net_pnl = trade_pnl - friction

                    self.cash += net_pnl
                    self.realized_pnl += net_pnl
                    pos.remaining_qty -= pos.tp1_qty
                    pos.tp1_pnl += net_pnl
                    pos.total_fees_paid += friction

                    # If 100% position was merged into TP1 (tp2_qty <= 0.0 or remaining_qty <= 0)
                    if pos.tp2_qty <= 0.0 or pos.remaining_qty <= 0.0:
                        buf.cooldown_until_ts = now_ms + (COOLDOWN_BARS * 15 * 60 * 1000)
                        total_trade_pnl = pos.tp1_pnl
                        initial_risk = pos.qty * abs(pos.entry_price - pos.original_sl_price)
                        pnl_r = total_trade_pnl / max(initial_risk, 1e-4)

                        if self.journal:
                            self.journal.record_closed_trade(
                                trade_id=pos.trade_id,
                                symbol=pos.symbol,
                                regime_mode=pos.regime_mode,
                                side=pos.side,
                                entry_price=pos.entry_price,
                                exit_price=pos.tp1_price,
                                tp1_hit=True,
                                tp2_hit=False,
                                pnl_usd=total_trade_pnl,
                                pnl_r=pnl_r,
                                fees_paid=pos.total_fees_paid,
                                entry_time=pos.entry_time,
                                exit_time=time.time(),
                                breadth_at_entry=pos.breadth_at_entry,
                            )
                            self.journal.delete_active_position(sym)
                            self.journal.save_symbol_cooldown(sym, buf.cooldown_until_ts)
                            self.journal.save_account_state("paper", self.get_equity(), self.realized_pnl)

                        event_log_callback(
                            f"[bold magenta]🏆 [FULL WIN TP1 ONLY] {pos.symbol} 100% position closed @ ${pos.tp1_price:.4f} | "
                            f"PnL: ${net_pnl:+.2f}[/bold magenta]"
                        )
                        closed_symbols.append(sym)
                        continue

                    # Otherwise, move SL to fee-covered breakeven for remaining runner
                    if pos.direction == 1:
                        pos.sl_price = pos.entry_price * (1.0 + FEE_COVERED_BE_PCT)
                    else:
                        pos.sl_price = pos.entry_price * (1.0 - FEE_COVERED_BE_PCT)
                    pos.be_activated = True

                    if self.journal:
                        self.journal.save_active_position(pos, "paper")
                        self.journal.save_account_state("paper", self.get_equity(), self.realized_pnl)

                    event_log_callback(
                        f"[bold cyan]🎯 [TP1 HIT] {pos.symbol} filled {pos.tp1_qty:,.2f} @ ${pos.tp1_price:.4f} | "
                        f"PnL: ${net_pnl:+.2f} | SL moved to +0.20% BE (${pos.sl_price:.4f})[/bold cyan]"
                    )

            # 3. TP2 Trigger Check (Runner)
            if pos.tp1_hit and pos.remaining_qty > 0.0:
                tp2_triggered = (pos.direction == 1 and price >= pos.tp2_price) or (pos.direction == -1 and price <= pos.tp2_price)
                if tp2_triggered:
                    fill_val = pos.remaining_qty * pos.tp2_price
                    friction = fill_val * (MAKER_FEE_PCT + MAKER_SLIPPAGE_PCT)
                    trade_pnl = (pos.tp2_price - pos.entry_price) * pos.remaining_qty if pos.direction == 1 else (pos.entry_price - pos.tp2_price) * pos.remaining_qty
                    net_pnl = trade_pnl - friction

                    self.cash += net_pnl
                    self.realized_pnl += net_pnl
                    buf.cooldown_until_ts = now_ms + (COOLDOWN_BARS * 15 * 60 * 1000)

                    pos.total_fees_paid += friction
                    total_trade_pnl = pos.tp1_pnl + net_pnl
                    initial_risk = pos.qty * abs(pos.entry_price - pos.original_sl_price)
                    pnl_r = total_trade_pnl / max(initial_risk, 1e-4)

                    if self.journal:
                        self.journal.record_closed_trade(
                            trade_id=pos.trade_id,
                            symbol=pos.symbol,
                            regime_mode=pos.regime_mode,
                            side=pos.side,
                            entry_price=pos.entry_price,
                            exit_price=pos.tp2_price,
                            tp1_hit=pos.tp1_hit,
                            tp2_hit=True,
                            pnl_usd=total_trade_pnl,
                            pnl_r=pnl_r,
                            fees_paid=pos.total_fees_paid,
                            entry_time=pos.entry_time,
                            exit_time=time.time(),
                            breadth_at_entry=pos.breadth_at_entry,
                        )
                        self.journal.delete_active_position(sym)
                        self.journal.save_symbol_cooldown(sym, buf.cooldown_until_ts)
                        self.journal.save_account_state("paper", self.get_equity(), self.realized_pnl)

                    event_log_callback(
                        f"[bold magenta]🏆 [TP2 RUNNER HIT] {pos.symbol} filled remaining @ ${pos.tp2_price:.4f} | "
                        f"PnL: ${net_pnl:+.2f}[/bold magenta]"
                    )
                    closed_symbols.append(sym)

        for sym in closed_symbols:
            if sym in self.positions:
                del self.positions[sym]


class BybitExchangeExecutionEngine:
    """Authenticated execution engine routing orders to Bybit V5 Demo or Live Trading."""

    def __init__(self, api_key: str, api_secret: str, demo: bool = True, journal: Optional[LiveJournalManager] = None) -> None:
        from pybit.unified_trading import HTTP
        self.api_key = api_key
        self.api_secret = api_secret
        self.demo = demo
        self.mode_name = "bybit-demo" if demo else "bybit-live"
        self.session = HTTP(demo=demo, testnet=False, api_key=api_key, api_secret=api_secret)
        self.positions: Dict[str, Position] = {}
        self.realized_pnl = 0.0
        self.journal = journal

    def get_equity(self) -> float:
        """Fetch real-time Unified Trading account equity from Bybit."""
        try:
            resp = self.session.get_wallet_balance(accountType="UNIFIED")
            coins = resp.get("result", {}).get("list", [{}])[0].get("totalEquity", "10.0")
            return float(coins)
        except Exception as e:
            logger.error("Failed to fetch %s wallet equity: %s", self.mode_name, e)
            return 10.0

    def can_open_position(self, symbol: str, cooldown_until_ts: int, now_ms: int, current_equity: Optional[float] = None) -> Tuple[bool, str]:
        """Verify portfolio constraints against active capital tier."""
        eq = current_equity if current_equity is not None else self.get_equity()
        tier_name, max_pos, _, _ = get_capital_tier_params(eq)
        if len(self.positions) >= max_pos:
            return False, f"Max {max_pos} concurrent positions reached for tier {tier_name}"
        if symbol in self.positions:
            return False, f"Position already open for {symbol}"
        if now_ms < cooldown_until_ts:
            remaining_min = (cooldown_until_ts - now_ms) / 60000.0
            return False, f"Symbol cooldown active ({remaining_min:.1f}m remaining)"
        return True, "OK"

    def execute_signal(
        self,
        symbol: str,
        signal_name: str,
        direction: int,
        entry_price: float,
        sl_price: float,
        tp1_price: float,
        tp2_price: float,
        tp1_ratio: float,
        tp2_ratio: float,
        filt: InstrumentFilter,
        event_log_callback,
        breadth_at_entry: float = 0.50,
    ) -> Optional[Position]:
        """Execute Bybit V5 orders (Set Leverage, Market Entry + SL, PostOnly TPs)."""
        equity = self.get_equity()
        tier_name, max_pos, risk_pct, max_lev = get_capital_tier_params(equity)
        risk_dollars = equity * risk_pct
        stop_pct = abs(entry_price - sl_price) / entry_price
        notional = min(risk_dollars / max(stop_pct, 0.006), equity * max_lev)

        raw_qty = notional / entry_price
        qty = round_step(raw_qty, filt.qty_step)

        # Bybit $5.50 Min-Notional Guard
        entry_notional = qty * entry_price
        if entry_notional < 5.50 or qty < filt.min_qty:
            event_log_callback(f"[{self.mode_name.upper()}] Size {qty} (${entry_notional:.2f}) below $5.50 minNotional for {symbol} - skipped.")
            return None

        side = "Buy" if direction == 1 else "Sell"
        exit_side = "Sell" if direction == 1 else "Buy"

        # 1. Set Leverage
        try:
            lev_str = str(int(math.ceil(max_lev)))
            self.session.set_leverage(
                category="linear",
                symbol=symbol,
                buyLeverage=lev_str,
                sellLeverage=lev_str,
            )
        except Exception as e:
            if "110043" not in str(e):
                logger.warning("Set leverage warning for %s: %s", symbol, e)

        # 2. Place Market Entry with server-side SL
        order_link_entry = f"entry_{symbol}_{int(time.time()*1000)}"
        q_sl_price = round_tick(sl_price, filt.tick_size)

        try:
            order_res = self.session.place_order(
                category="linear",
                symbol=symbol,
                side=side,
                orderType="Market",
                qty=str(qty),
                stopLoss=str(q_sl_price),
                slTriggerBy="MarkPrice",
                tpslMode="Full",
                orderLinkId=order_link_entry,
            )
            entry_order_id = order_res.get("result", {}).get("orderId", "")
            event_log_callback(f"[bold green]▶ [{self.mode_name.upper()} ENTRY] {side} {qty} {symbol} @ Market (SL={q_sl_price})[/bold green]")
        except Exception as e:
            event_log_callback(f"[bold red]✖ [{self.mode_name.upper()} ORDER ERROR] {symbol}: {e}[/bold red]")
            logger.error("Bybit order failure: %s", e)
            return None

        # 3. Smart TP2 Auto-Merge & Reduce-Only PostOnly Limit orders
        raw_tp1_qty = round_step(qty * tp1_ratio, filt.qty_step)
        raw_tp2_qty = qty - raw_tp1_qty
        q_tp1 = round_tick(tp1_price, filt.tick_size)
        q_tp2 = round_tick(tp2_price, filt.tick_size)

        tp2_notional = raw_tp2_qty * q_tp2
        if tp2_notional < 5.50 or raw_tp2_qty < filt.min_qty:
            tp1_qty = qty
            tp2_qty = 0.0
            event_log_callback(f" [yellow]• TP2 notional (${tp2_notional:.2f}) < $5.50 - auto-merged 100% ({qty}) into TP1[/yellow]")
        else:
            tp1_qty = raw_tp1_qty
            tp2_qty = raw_tp2_qty

        tp1_order_id = ""
        tp2_order_id = ""

        try:
            res_tp1 = self.session.place_order(
                category="linear",
                symbol=symbol,
                side=exit_side,
                orderType="Limit",
                price=str(q_tp1),
                qty=str(tp1_qty),
                timeInForce="PostOnly",
                reduceOnly=True,
                orderLinkId=f"tp1_{symbol}_{int(time.time()*1000)}",
            )
            tp1_order_id = res_tp1.get("result", {}).get("orderId", "")
            event_log_callback(f" [cyan]• Placed TP1 Limit {tp1_qty} @ {q_tp1}[/cyan]")
        except Exception as e:
            logger.warning("TP1 limit placement error: %s", e)

        if tp2_qty > 0.0:
            try:
                res_tp2 = self.session.place_order(
                    category="linear",
                    symbol=symbol,
                    side=exit_side,
                    orderType="Limit",
                    price=str(q_tp2),
                    qty=str(tp2_qty),
                    timeInForce="PostOnly",
                    reduceOnly=True,
                    orderLinkId=f"tp2_{symbol}_{int(time.time()*1000)}",
                )
                tp2_order_id = res_tp2.get("result", {}).get("orderId", "")
                event_log_callback(f" [cyan]• Placed TP2 Limit {tp2_qty} @ {q_tp2}[/cyan]")
            except Exception as e:
                logger.warning("TP2 limit placement error: %s", e)

        pos = Position(
            symbol=symbol,
            regime_mode=signal_name,
            side=side,
            direction=direction,
            entry_price=entry_price,
            current_price=entry_price,
            qty=qty,
            remaining_qty=qty,
            sl_price=q_sl_price,
            original_sl_price=q_sl_price,
            tp1_price=q_tp1,
            tp2_price=q_tp2,
            tp1_qty=tp1_qty,
            tp2_qty=tp2_qty,
            entry_order_id=entry_order_id,
            tp1_order_id=tp1_order_id,
            tp2_order_id=tp2_order_id,
            breadth_at_entry=breadth_at_entry,
            total_fees_paid=qty * entry_price * (TAKER_FEE_PCT + TAKER_SLIPPAGE_PCT),
        )
        self.positions[symbol] = pos

        if self.journal:
            self.journal.save_active_position(pos, self.mode_name)
            self.journal.save_account_state(self.mode_name, self.get_equity(), self.realized_pnl)

        return pos

    def monitor_positions_step(
        self,
        buffers: Dict[str, SymbolBuffer],
        filters: Dict[str, InstrumentFilter],
        now_ms: int,
        event_log_callback,
    ) -> None:
        """Query Bybit position and order status every 5 seconds; amend SL to BE on TP1 fill."""
        try:
            pos_resp = self.session.get_positions(category="linear", settleCoin="USDT")
            active_exchange_pos = {
                p["symbol"]: p for p in pos_resp.get("result", {}).get("list", []) if float(p.get("size", "0")) > 0
            }

            orders_resp = self.session.get_open_orders(category="linear")
            open_orders = {o["orderId"]: o for o in orders_resp.get("result", {}).get("list", [])}

            closed_symbols = []

            for sym, pos in list(self.positions.items()):
                filt = filters.get(sym, InstrumentFilter(symbol=sym))
                exch_pos = active_exchange_pos.get(sym)

                if not exch_pos:
                    # Position is fully closed on exchange (either SL or TP hit)
                    event_log_callback(f"[magenta]ℹ [{self.mode_name.upper()} EXIT] {sym} closed on exchange.[/magenta]")
                    closed_symbols.append(sym)
                    buf = buffers.get(sym)
                    cd_ts = now_ms + (COOLDOWN_BARS * 15 * 60 * 1000)
                    if buf:
                        buf.cooldown_until_ts = cd_ts

                    if self.journal:
                        exit_price = pos.current_price
                        exit_friction = pos.remaining_qty * exit_price * (TAKER_FEE_PCT + TAKER_SLIPPAGE_PCT)
                        pos.total_fees_paid += exit_friction
                        rem_pnl = ((exit_price - pos.entry_price) if pos.direction == 1 else (pos.entry_price - exit_price)) * pos.remaining_qty - exit_friction
                        total_pnl = pos.tp1_pnl + rem_pnl
                        initial_risk = pos.qty * abs(pos.entry_price - pos.original_sl_price)
                        pnl_r = total_pnl / max(initial_risk, 1e-4)
                        self.realized_pnl += total_pnl

                        self.journal.record_closed_trade(
                            trade_id=pos.trade_id,
                            symbol=pos.symbol,
                            regime_mode=pos.regime_mode,
                            side=pos.side,
                            entry_price=pos.entry_price,
                            exit_price=exit_price,
                            tp1_hit=pos.tp1_hit or (pos.tp2_qty <= 0),
                            tp2_hit=pos.tp1_hit and (pos.tp2_qty > 0),
                            pnl_usd=total_pnl,
                            pnl_r=pnl_r,
                            fees_paid=pos.total_fees_paid,
                            entry_time=pos.entry_time,
                            exit_time=time.time(),
                            breadth_at_entry=pos.breadth_at_entry,
                        )
                        self.journal.delete_active_position(sym)
                        self.journal.save_symbol_cooldown(sym, cd_ts)
                        self.journal.save_account_state(self.mode_name, self.get_equity(), self.realized_pnl)
                    continue

                pos.current_price = float(exch_pos.get("markPrice", pos.current_price))
                pos.unrealized_pnl = float(exch_pos.get("unrealisedPnl", "0.0"))
                pos.remaining_qty = float(exch_pos.get("size", pos.remaining_qty))

                # Check if TP1 filled: tp1_order_id no longer in open orders & not marked hit yet
                if pos.tp1_order_id and (pos.tp1_order_id not in open_orders) and (not pos.tp1_hit):
                    pos.tp1_hit = True
                    event_log_callback(f"[bold cyan]🎯 [{self.mode_name.upper()} TP1 FILLED] {sym} - Amending SL to +0.20% BE...[/bold cyan]")

                    tp1_friction = pos.tp1_qty * pos.tp1_price * (MAKER_FEE_PCT + MAKER_SLIPPAGE_PCT)
                    pos.total_fees_paid += tp1_friction
                    pos.tp1_pnl += ((pos.tp1_price - pos.entry_price) if pos.direction == 1 else (pos.entry_price - pos.tp1_price)) * pos.tp1_qty - tp1_friction

                    if pos.tp2_qty > 0.0:
                        # Amend Stop-Loss to +0.20% fee-covered BE via /v5/position/trading-stop
                        if pos.direction == 1:
                            new_sl = round_tick(pos.entry_price * (1.0 + FEE_COVERED_BE_PCT), filt.tick_size)
                        else:
                            new_sl = round_tick(pos.entry_price * (1.0 - FEE_COVERED_BE_PCT), filt.tick_size)

                        try:
                            self.session.set_trading_stop(
                                category="linear",
                                symbol=sym,
                                stopLoss=str(new_sl),
                                slTriggerBy="MarkPrice",
                                positionIdx=0,
                            )
                            pos.sl_price = new_sl
                            pos.be_activated = True
                            event_log_callback(f"[bold green]✓ [SL AMENDED] {sym} Stop-Loss successfully updated to ${new_sl:.4f}[/bold green]")
                        except Exception as e:
                            logger.error("Failed to amend trading stop on %s: %s", self.mode_name, e)

                    if self.journal:
                        self.journal.save_active_position(pos, self.mode_name)
                        self.journal.save_account_state(self.mode_name, self.get_equity(), self.realized_pnl)

            for sym in closed_symbols:
                if sym in self.positions:
                    del self.positions[sym]

        except Exception as e:
            logger.error("Error during %s position monitoring: %s", self.mode_name, e)


class BybitLiveExecutor:
    """Master Real-Time Orchestrator connecting Public WebSocket to Step 5 Strategy."""

    def __init__(
        self,
        mode: str = "paper",
        target_count: int = 30,
        initial_equity: float = 10.0,
        reset_journal: bool = False,
        smoke_test: bool = False,
        smoke_duration: int = 60,
    ) -> None:
        self.mode = mode
        self.target_count = target_count
        self.smoke_test = smoke_test
        self.smoke_duration = smoke_duration
        self.initial_equity = initial_equity
        self.reset_journal = reset_journal
        self.deposited_capital = initial_equity

        self.symbols: List[str] = []
        self.buffers: Dict[str, SymbolBuffer] = {}
        self.filters: Dict[str, InstrumentFilter] = {}

        self.market_breadth: float = 0.50
        self.market_median_ret24h: float = 0.0
        self.market_breadth_sma24h: float = 0.50
        self.latest_breadth_df: Optional[pd.DataFrame] = None

        # Hardening Attributes
        self.journal = LiveJournalManager()
        self.latest_oi: Dict[str, float] = {}
        self.latest_funding: Dict[str, float] = {}
        self.last_ws_message_ts: float = time.time()
        self.active_ws: Optional[aiohttp.ClientWebSocketResponse] = None

        # Daily Drawdown Circuit Breaker Tracking (-4.0% daily UTC loss limit)
        self.current_utc_day: str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self.start_of_day_equity: float = initial_equity
        self.daily_closed_pnl: float = 0.0
        self.circuit_breaker_active: bool = False

        self.start_time = time.time()
        self.is_running = True
        self.event_log: List[str] = []

        # Initialize Execution Engine across 3 Modes
        if mode == "bybit-demo":
            api_key = os.getenv("BYBIT_DEMO_API_KEY", "")
            api_secret = os.getenv("BYBIT_DEMO_API_SECRET", "")
            if not api_key or not api_secret:
                console.print("[bold red]Error: BYBIT_DEMO_API_KEY and BYBIT_DEMO_API_SECRET are required for --mode bybit-demo![/bold red]")
                console.print("Please set them in your environment or .env file.")
                sys.exit(1)
            self.engine = BybitExchangeExecutionEngine(api_key, api_secret, demo=True, journal=self.journal)
        elif mode == "bybit-live":
            api_key = os.getenv("BYBIT_LIVE_API_KEY", "")
            api_secret = os.getenv("BYBIT_LIVE_API_SECRET", "")
            if not api_key or not api_secret:
                console.print("[bold red]Error: BYBIT_LIVE_API_KEY and BYBIT_LIVE_API_SECRET are required for --mode bybit-live![/bold red]")
                console.print("Please set them in your environment or .env file.")
                sys.exit(1)
            self.engine = BybitExchangeExecutionEngine(api_key, api_secret, demo=False, journal=self.journal)
        else:
            self.engine = PaperExecutionEngine(initial_equity=initial_equity, journal=self.journal)

    def check_circuit_breaker(self) -> bool:
        """Check if daily UTC realized loss has reached -4.0% of start-of-day equity."""
        now_utc = datetime.now(timezone.utc)
        today_str = now_utc.strftime("%Y-%m-%d")

        current_prices = {sym: b.last_price for sym, b in self.buffers.items()}
        current_eq = self.engine.get_equity(current_prices) if self.mode == "paper" else self.engine.get_equity()

        # Midnight UTC rollover
        if today_str != self.current_utc_day:
            self.current_utc_day = today_str
            self.start_of_day_equity = max(current_eq, 1.0)
            self.circuit_breaker_active = False
            self.daily_closed_pnl = 0.0
            self.log_event(f"[bold cyan]UTC Midnight Rollover: Daily Circuit Breaker reset. SOD Equity: ${self.start_of_day_equity:.2f}[/bold cyan]")

        if self.start_of_day_equity <= 0:
            self.start_of_day_equity = max(current_eq, 1.0)

        # Sum closed trade PnL for today in UTC from journal
        try:
            with duckdb.connect(self.journal.db_path) as con:
                res = con.execute("""
                    SELECT COALESCE(SUM(pnl_usd), 0.0)
                    FROM closed_trades
                    WHERE exit_time >= ?::TIMESTAMP
                """, (f"{today_str} 00:00:00",)).fetchone()
                self.daily_closed_pnl = float(res[0]) if res else 0.0
        except Exception:
            pass

        # -4.0% drawdown limit
        max_allowed_loss = -0.040 * self.start_of_day_equity
        if self.daily_closed_pnl <= max_allowed_loss:
            if not self.circuit_breaker_active:
                self.log_event(f"[bold red]⛔ CIRCUIT BREAKER ACTIVE: Daily loss ${self.daily_closed_pnl:.2f} reached -4.0% limit (${max_allowed_loss:.2f})![/bold red]")
            self.circuit_breaker_active = True
        else:
            self.circuit_breaker_active = False

        return self.circuit_breaker_active

    def log_event(self, msg: str) -> None:
        """Record formatted timestamped event for live UI display."""
        ts_str = datetime.now(timezone.utc).strftime("%H:%M:%S")
        self.event_log.append(f"[dim]{ts_str}[/dim] {msg}")
        if len(self.event_log) > 8:
            self.event_log.pop(0)
        logger.info(msg)

    def update_cross_sectional_breadth(self) -> pd.DataFrame:
        """Compute cross-sectional market breadth across active symbol buffers."""
        universe_dfs = {sym: buf.klines_df for sym, buf in self.buffers.items() if not buf.klines_df.empty}
        if not universe_dfs:
            return pd.DataFrame()
        breadth_df = compute_cross_sectional_breadth(universe_dfs)
        if not breadth_df.empty:
            self.latest_breadth_df = breadth_df
            self.market_breadth = float(breadth_df["market_breadth"].iloc[-1])
            self.market_median_ret24h = float(breadth_df["market_median_ret24h"].iloc[-1])
            self.market_breadth_sma24h = float(breadth_df["market_breadth_sma24h"].iloc[-1])
        return breadth_df

    async def fetch_instrument_filters(self, session: aiohttp.ClientSession) -> None:
        """Load lot size and tick size filters from /v5/market/instruments-info."""
        url = f"{PUBLIC_REST_URL}/v5/market/instruments-info?category=linear"
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                data = await resp.json()
                for item in data.get("result", {}).get("list", []):
                    sym = item.get("symbol")
                    lot = item.get("lotSizeFilter", {})
                    price = item.get("priceFilter", {})
                    self.filters[sym] = InstrumentFilter(
                        symbol=sym,
                        qty_step=float(lot.get("qtyStep", "1")),
                        min_qty=float(lot.get("minOrderQty", "1")),
                        max_qty=float(lot.get("maxOrderQty", "1000000")),
                        tick_size=float(price.get("tickSize", "0.0001")),
                        min_notional=float(lot.get("minNotionalValue", "5")),
                    )
        except Exception as e:
            logger.error("Failed to fetch instrument filters: %s", e)

    async def warmup_symbol_data(self, session: aiohttp.ClientSession, symbol: str) -> bool:
        """Fetch 120 bars of 15m Klines + true historical 15m OI + Funding Rate and compute hot profiles."""
        kline_url = f"{PUBLIC_REST_URL}/v5/market/kline"
        params = {"category": "linear", "symbol": symbol, "interval": "15", "limit": 120}

        try:
            async with session.get(kline_url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                data = await resp.json()
                raw_list = data.get("result", {}).get("list", [])
                if not raw_list or len(raw_list) < 96:
                    return False

                # Bybit returns reverse-chronological; sort chronologically
                rows = []
                for item in reversed(raw_list):
                    rows.append({
                        "timestamp": int(item[0]),
                        "open": float(item[1]),
                        "high": float(item[2]),
                        "low": float(item[3]),
                        "close": float(item[4]),
                        "volume": float(item[5]),
                        "turnover": float(item[6]),
                    })

                df = pd.DataFrame(rows)
                df = calculate_clv_and_delta(df)

                # Fetch true historical 15m Open Interest (120 bars)
                oi_url = f"{PUBLIC_REST_URL}/v5/market/open-interest"
                oi_params = {"category": "linear", "symbol": symbol, "intervalTime": "15min", "limit": 120}
                latest_oi = 0.0
                try:
                    async with session.get(oi_url, params=oi_params, timeout=aiohttp.ClientTimeout(total=5)) as oi_resp:
                        oi_data = await oi_resp.json()
                        oi_list = oi_data.get("result", {}).get("list", [])
                        if oi_list:
                            latest_oi = float(oi_list[0]["openInterest"])
                            oi_map = {int(x["timestamp"]): float(x["openInterest"]) for x in oi_list}
                            df["open_interest"] = df["timestamp"].map(oi_map).ffill().bfill().fillna(latest_oi)
                        else:
                            df["open_interest"] = 0.0
                except Exception as e:
                    logger.debug("Historical OI fetch error for %s: %s", symbol, e)
                    df["open_interest"] = 0.0

                # Fetch funding rate
                fr_url = f"{PUBLIC_REST_URL}/v5/market/funding/history"
                fr_params = {"category": "linear", "symbol": symbol, "limit": 1}
                latest_fr = 0.0001
                try:
                    async with session.get(fr_url, params=fr_params, timeout=aiohttp.ClientTimeout(total=5)) as fr_resp:
                        fr_data = await fr_resp.json()
                        fr_list = fr_data.get("result", {}).get("list", [])
                        if fr_list:
                            latest_fr = float(fr_list[0]["fundingRate"])
                except Exception as e:
                    logger.debug("Funding rate fetch error for %s: %s", symbol, e)

                df["funding_rate"] = latest_fr
                self.latest_oi[symbol] = latest_oi
                self.latest_funding[symbol] = latest_fr

                # Calculate Step 5 features and profile levels
                df_sig = calculate_regime_signals(df, profile_window=96, profile_bins=24, va_pct=0.70)
                last_row = df_sig.iloc[-1]

                buf = SymbolBuffer(
                    symbol=symbol,
                    klines_df=df_sig,
                    last_price=float(last_row["close"]),
                    open_interest=latest_oi,
                    funding_rate=latest_fr,
                    poc=float(last_row.get("poc", 0.0)),
                    vah=float(last_row.get("vah", 0.0)),
                    val=float(last_row.get("val", 0.0)),
                    delta_z=float(last_row.get("delta_z", 0.0)),
                )
                self.buffers[symbol] = buf
                return True

        except Exception as e:
            logger.debug("Warmup error for %s: %s", symbol, e)
            return False

    async def initialize_universe_and_warmup(self) -> None:
        """Select Top 30 clean mid-caps and warm up all rolling profile levels."""
        self.log_event("Discovering clean mid-cap crypto universe...")
        selector = UniverseSelector()
        self.symbols = selector.get_midcap_universe(top_n=self.target_count)

        async with aiohttp.ClientSession() as session:
            self.log_event(f"Loading instrument trading filters for {len(self.symbols)} symbols...")
            await self.fetch_instrument_filters(session)

            self.log_event(f"Warming up last 120 bars for {len(self.symbols)} symbols concurrently...")
            t0 = time.time()
            sem = asyncio.Semaphore(10)

            async def warm(s: str) -> bool:
                async with sem:
                    return await self.warmup_symbol_data(session, s)

            results = await asyncio.gather(*(warm(s) for s in self.symbols))
            warmed = sum(1 for r in results if r)
            self.log_event(f"[bold green]✓ Warmed up {warmed}/{len(self.symbols)} symbols in {time.time()-t0:.2f}s[/bold green]")

            # Compute initial cross-sectional market breadth across all warmed coins
            breadth_df = self.update_cross_sectional_breadth()
            if not breadth_df.empty:
                self.log_event(f"[bold cyan]Breadth: {self.market_breadth:.1%} | 24h SMA: {self.market_breadth_sma24h:.1%} | Med24h Ret: {self.market_median_ret24h:+.2f}%[/bold cyan]")
                for sym, b in self.buffers.items():
                    if not b.klines_df.empty:
                        df_sig = calculate_regime_signals(b.klines_df, profile_window=96, profile_bins=24, va_pct=0.70, breadth_df=breadth_df)
                        b.klines_df = df_sig
                        last = df_sig.iloc[-1]
                        b.poc = float(last.get("poc", 0.0))
                        b.vah = float(last.get("vah", 0.0))
                        b.val = float(last.get("val", 0.0))
                        b.delta_z = float(last.get("delta_z", 0.0))

    def handle_candle_close(self, symbol: str, bar_data: Dict[str, Any]) -> None:
        """Process confirmed 15m candle close (confirm=True): inject live OI/funding, update breadth and signals."""
        buf = self.buffers.get(symbol)
        if not buf or buf.klines_df.empty:
            return

        c = float(bar_data["close"])
        o = float(bar_data["open"])
        h = float(bar_data["high"])
        l = float(bar_data["low"])
        v = float(bar_data["volume"])
        ts = int(bar_data["start"])

        # Intrabar Order Flow Delta via CLV
        hl = max(h - l, 1e-6)
        clv = ((c - l) - (h - c)) / hl
        delta = v * clv

        # Inject live Open Interest & Funding Rate cached from WebSocket tickers
        live_oi = self.latest_oi.get(symbol, buf.open_interest)
        live_fr = self.latest_funding.get(symbol, buf.funding_rate)

        new_row = {
            "timestamp": ts,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
            "turnover": float(bar_data.get("turnover", 0.0)),
            "clv": clv,
            "delta": delta,
            "open_interest": live_oi,
            "funding_rate": live_fr,
        }

        # Append and maintain last 150 bars
        df = pd.concat([buf.klines_df, pd.DataFrame([new_row])], ignore_index=True)
        if len(df) > 150:
            df = df.iloc[-150:].reset_index(drop=True)

        buf.klines_df = df
        breadth_df = self.update_cross_sectional_breadth()

        # Re-compute locked Step 7 features with market breadth
        df_sig = calculate_regime_signals(df, profile_window=96, profile_bins=24, va_pct=0.70, breadth_df=breadth_df)
        buf.klines_df = df_sig

        last = df_sig.iloc[-1]
        buf.last_price = c
        buf.poc = float(last.get("poc", 0.0))
        buf.vah = float(last.get("vah", 0.0))
        buf.val = float(last.get("val", 0.0))
        buf.delta_z = float(last.get("delta_z", 0.0))

        sig = last.get("signal")
        if pd.notna(sig) and sig is not None:
            buf.last_signal_name = str(sig)
            buf.last_signal_time = ts
            self.log_event(f"[bold yellow]⚡ [SIGNAL] {symbol} {sig} close=${c:.4f} ΔZ={buf.delta_z:.2f} Breadth={self.market_breadth:.1%}[/bold yellow]")

            # Check circuit breaker first (-4.0% daily UTC drawdown)
            if self.check_circuit_breaker():
                self.log_event(f"[yellow]Daily Circuit Breaker ACTIVE: Pausing new entry for {symbol}[/yellow]")
                return

            # Check execution constraints against active capital tier
            now_ms = int(time.time() * 1000)
            current_prices = {s: b.last_price for s, b in self.buffers.items()}
            current_eq = self.engine.get_equity(current_prices) if self.mode == "paper" else self.engine.get_equity()
            can_trade, reason = self.engine.can_open_position(symbol, buf.cooldown_until_ts, now_ms, current_eq)

            if can_trade:
                filt = self.filters.get(symbol, InstrumentFilter(symbol=symbol))
                self.engine.execute_signal(
                    symbol=symbol,
                    signal_name=str(sig),
                    direction=int(last["direction"]),
                    entry_price=c,
                    sl_price=float(last["sl_price"]),
                    tp1_price=float(last["tp1_price"]),
                    tp2_price=float(last["tp2_price"]),
                    tp1_ratio=float(last["tp1_ratio"]),
                    tp2_ratio=float(last["tp2_ratio"]),
                    filt=filt,
                    event_log_callback=self.log_event,
                    breadth_at_entry=self.market_breadth,
                )
            else:
                self.log_event(f"[dim]Signal skipped for {symbol}: {reason}[/dim]")

    async def catchup_missed_bars(self) -> None:
        """Fetch latest 5 bars via REST to catch up missed candle closes after a network pause."""
        self.log_event("[cyan]Catching up latest 5 bars across universe via REST...[/cyan]")
        url = f"{PUBLIC_REST_URL}/v5/market/kline"
        now_ms = int(time.time() * 1000)
        sem = asyncio.Semaphore(10)

        async def fetch_sym(session: aiohttp.ClientSession, sym: str):
            buf = self.buffers.get(sym)
            if not buf or buf.klines_df.empty:
                return
            last_recorded_ts = int(buf.klines_df["timestamp"].iloc[-1])
            params = {"category": "linear", "symbol": sym, "interval": "15", "limit": 5}
            try:
                async with sem:
                    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=5)) as resp:
                        data = await resp.json()
                        raw_list = data.get("result", {}).get("list", [])
                        if not raw_list:
                            return
                        # Sort chronologically
                        for item in reversed(raw_list):
                            bar_ts = int(item[0])
                            if bar_ts > last_recorded_ts:
                                bar_end_ms = bar_ts + 15 * 60 * 1000
                                if now_ms >= bar_end_ms:
                                    bar_data = {
                                        "start": bar_ts,
                                        "open": item[1],
                                        "high": item[2],
                                        "low": item[3],
                                        "close": item[4],
                                        "volume": item[5],
                                        "turnover": item[6],
                                    }
                                    self.handle_candle_close(sym, bar_data)
                                    last_recorded_ts = bar_ts
                                else:
                                    buf.last_price = float(item[4])
            except Exception as e:
                logger.debug("Catch-up fetch error for %s: %s", sym, e)

        async with aiohttp.ClientSession() as session:
            await asyncio.gather(*(fetch_sym(session, sym) for sym in self.symbols))
        self.log_event("[bold green]✓ REST catch-up complete.[/bold green]")

    async def ws_watchdog_loop(self) -> None:
        """Monitor WebSocket liveness. If no message received for 30s, force reconnect and REST catch-up."""
        while self.is_running:
            await asyncio.sleep(5.0)
            elapsed = time.time() - self.last_ws_message_ts
            if elapsed > 30.0 and self.symbols:
                self.log_event(f"[bold red]⚠ WebSocket watchdog alert: No messages for {elapsed:.1f}s! Reconnecting...[/bold red]")
                if self.active_ws and not self.active_ws.closed:
                    try:
                        await self.active_ws.close()
                    except Exception as e:
                        logger.debug("Error closing active_ws in watchdog: %s", e)
                await self.catchup_missed_bars()
                self.last_ws_message_ts = time.time()

    async def ws_stream_loop(self) -> None:
        """Maintain persistent WebSocket connection and dispatch live market data."""
        while self.is_running:
            try:
                self.log_event(f"Connecting to Bybit Public WebSocket ({PUBLIC_WS_URL})...")
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(PUBLIC_WS_URL, heartbeat=20.0) as ws:
                        self.active_ws = ws
                        self.last_ws_message_ts = time.time()
                        self.log_event("[bold green]✓ WebSocket connected successfully[/bold green]")

                        # Subscribe to kline.15.{symbol} and tickers.{symbol} in batches of 10
                        topics = []
                        for sym in self.symbols:
                            topics.append(f"kline.15.{sym}")
                            topics.append(f"tickers.{sym}")

                        for i in range(0, len(topics), 10):
                            batch = topics[i:i + 10]
                            await ws.send_str(json.dumps({"op": "subscribe", "args": batch}))
                            await asyncio.sleep(0.05)

                        self.log_event(f"Subscribed to {len(topics)} topics across {len(self.symbols)} symbols.")

                        # Message ingestion loop
                        async for msg in ws:
                            if not self.is_running:
                                break
                            self.last_ws_message_ts = time.time()

                            if msg.type == aiohttp.WSMsgType.TEXT:
                                data = json.loads(msg.data)
                                topic = data.get("topic", "")

                                # Handle Tickers
                                if topic.startswith("tickers."):
                                    t_data = data.get("data", {})
                                    sym = t_data.get("symbol")
                                    buf = self.buffers.get(sym)
                                    if buf:
                                        if "lastPrice" in t_data:
                                            buf.last_price = float(t_data["lastPrice"])
                                        if "bid1Price" in t_data and t_data["bid1Price"]:
                                            buf.bid1_price = float(t_data["bid1Price"])
                                        if "ask1Price" in t_data and t_data["ask1Price"]:
                                            buf.ask1_price = float(t_data["ask1Price"])
                                        if "openInterest" in t_data:
                                            oi_val = float(t_data["openInterest"])
                                            buf.open_interest = oi_val
                                            self.latest_oi[sym] = oi_val
                                        if "fundingRate" in t_data and t_data["fundingRate"]:
                                            fr_val = float(t_data["fundingRate"])
                                            buf.funding_rate = fr_val
                                            self.latest_funding[sym] = fr_val
                                        if "price24hPcnt" in t_data:
                                            buf.price_24h_pcnt = float(t_data["price24hPcnt"]) * 100.0

                                # Handle Klines
                                elif topic.startswith("kline.15."):
                                    k_data_list = data.get("data", [])
                                    if k_data_list:
                                        k_bar = k_data_list[0]
                                        sym = topic.replace("kline.15.", "")
                                        buf = self.buffers.get(sym)
                                        if buf:
                                            buf.forming_bar = k_bar
                                            buf.last_price = float(k_bar.get("close", buf.last_price))
                                            # Confirmed 15m candle close!
                                            if k_bar.get("confirm") is True:
                                                self.handle_candle_close(sym, k_bar)

                            elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                self.log_event("[yellow]WebSocket connection lost, reconnecting...[/yellow]")
                                break

            except asyncio.CancelledError:
                break
            except Exception as e:
                self.log_event(f"[red]WebSocket error: {e}, reconnecting in 3s...[/red]")
                await asyncio.sleep(3.0)
            finally:
                self.active_ws = None

    async def position_monitor_loop(self) -> None:
        """Monitor open positions every 1 second (paper) or 5 seconds (bybit-demo)."""
        interval = 1.0 if self.mode == "paper" else 5.0
        while self.is_running:
            try:
                now_ms = int(time.time() * 1000)
                if self.mode == "paper":
                    self.engine.update_positions(self.buffers, now_ms, self.log_event)
                else:
                    self.engine.monitor_positions_step(self.buffers, self.filters, now_ms, self.log_event)
            except Exception as e:
                logger.error("Error in position monitor: %s", e)
            await asyncio.sleep(interval)

    async def universe_refresh_loop(self) -> None:
        """Periodically refresh clean mid-cap universe every 4 hours."""
        while self.is_running:
            await asyncio.sleep(4 * 3600)
            try:
                self.log_event("[dim]Evaluating 4-hour universe refresh...[/dim]")
                selector = UniverseSelector()
                new_symbols = selector.get_midcap_universe(top_n=self.target_count)
                if set(new_symbols) != set(self.symbols):
                    self.log_event(f"Universe update detected: {len(new_symbols)} coins.")
                    self.symbols = new_symbols
                    async with aiohttp.ClientSession() as session:
                        await self.fetch_instrument_filters(session)
            except Exception as e:
                logger.error("Universe refresh failed: %s", e)

    def generate_dashboard(self) -> Layout:
        """Render Rich terminal dashboard."""
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="stats", size=4),
            Layout(name="positions", size=8),
            Layout(name="universe", size=14),
            Layout(name="events", size=8),
        )

        elapsed = int(time.time() - self.start_time)
        hrs, rem = divmod(elapsed, 3600)
        mins, secs = divmod(rem, 60)
        uptime = f"{hrs:02d}:{mins:02d}:{secs:02d}"

        smoke_str = ""
        if self.smoke_test:
            rem_smoke = max(0, self.smoke_duration - elapsed)
            smoke_str = f" | [bold yellow]Smoke Test: {rem_smoke}s remaining[/bold yellow]"

        # 1. Header
        breadth_color = "green" if self.market_breadth >= 0.50 else ("yellow" if self.market_breadth >= 0.35 else "red")
        current_prices = {sym: b.last_price for sym, b in self.buffers.items()}
        equity = self.engine.get_equity(current_prices) if self.mode == "paper" else self.engine.get_equity()
        tier_name, max_pos, risk_pct, max_lev = get_capital_tier_params(equity)

        cb_str = " | [bold red blink]⛔ CIRCUIT BREAKER ACTIVE[/bold red blink]" if self.circuit_breaker_active else ""

        header_text = Text.from_markup(
            f"[bold cyan]BYBIT LEAN REGIME: LIVE EXECUTOR[/bold cyan] | "
            f"Mode: [bold green]{self.mode.upper()}[/bold green] | "
            f"Tier: [bold yellow]{tier_name}[/bold yellow] | "
            f"Breadth: [{breadth_color}]{self.market_breadth * 100:.1f}%[/] (SMA: {self.market_breadth_sma24h * 100:.1f}%) | "
            f"Med24h: [{breadth_color}]{self.market_median_ret24h:+.2f}%[/] | "
            f"Uptime: {uptime}{smoke_str}{cb_str}"
        )
        layout["header"].update(Panel(header_text, style="cyan", border_style="cyan"))

        # 2. Stats
        open_pos_count = len(self.engine.positions)
        realized = getattr(self.engine, "realized_pnl", 0.0)
        unrealized = sum(p.unrealized_pnl for p in self.engine.positions.values())

        deposited = getattr(self, "deposited_capital", self.initial_equity)
        pure_pnl_usd = equity - deposited
        pure_pnl_pct = (pure_pnl_usd / deposited * 100.0) if deposited > 0 else 0.0

        daily_loss_str = f"${self.daily_closed_pnl:+.2f}"
        daily_loss_color = "red" if self.daily_closed_pnl < 0 else "green"

        stats_table = Table.grid(expand=True)
        stats_table.add_column(justify="center")
        stats_table.add_column(justify="center")
        stats_table.add_column(justify="center")
        stats_table.add_column(justify="center")
        stats_table.add_column(justify="center")

        stats_table.add_row(
            f"[bold]Account Equity[/bold]\n[cyan]${equity:,.2f}[/cyan] [dim](${deposited:,.2f} dep)[/dim]",
            f"[bold]Pure Trading PnL[/bold]\n[{'green' if pure_pnl_usd >= 0 else 'red'}]${pure_pnl_usd:+,.2f} ({pure_pnl_pct:+.1f}%)[/{'green' if pure_pnl_usd >= 0 else 'red'}]",
            f"[bold]Unrealized PnL[/bold]\n[{'green' if unrealized >= 0 else 'red'}]${unrealized:+,.2f}[/{'green' if unrealized >= 0 else 'red'}]",
            f"[bold]Daily UTC Loss[/bold]\n[{daily_loss_color}]{daily_loss_str}[/{daily_loss_color}] [dim](max -4%)[/dim]",
            f"[bold]Open Slots[/bold]\n[yellow]{open_pos_count}/{max_pos}[/yellow] [dim]({tier_name})[/dim]",
        )
        layout["stats"].update(Panel(stats_table, border_style="dim"))

        # 3. Positions Table
        pos_table = Table(title=f"[bold]Active Positions (Max {max_pos} for {tier_name})[/bold]", expand=True, box=None)
        pos_table.add_column("Symbol", style="cyan")
        pos_table.add_column("Mode", style="yellow")
        pos_table.add_column("Side")
        pos_table.add_column("Entry", justify="right")
        pos_table.add_column("Mark Price", justify="right")
        pos_table.add_column("Stop-Loss", justify="right")
        pos_table.add_column("TP1 / TP2", justify="right")
        pos_table.add_column("Size", justify="right")
        pos_table.add_column("U.PnL ($ / %)", justify="right")
        pos_table.add_column("Breadth", justify="right")
        pos_table.add_column("Status", justify="center")

        if not self.engine.positions:
            pos_table.add_row("[dim]No active positions[/dim]", "-", "-", "-", "-", "-", "-", "-", "-", "-", "[dim]SCANNING[/dim]")
        else:
            for p in self.engine.positions.values():
                side_style = "green" if p.direction == 1 else "red"
                pnl_style = "green" if p.unrealized_pnl >= 0 else "red"
                status_str = "[cyan]TP1 HIT (BE)[/cyan]" if p.be_activated else "[yellow]RUNNING[/yellow]"

                pos_table.add_row(
                    f"[bold]{p.symbol}[/bold]",
                    p.regime_mode,
                    f"[{side_style}]{p.side}[/{side_style}]",
                    f"${p.entry_price:.4f}",
                    f"${p.current_price:.4f}",
                    f"${p.sl_price:.4f}",
                    f"${p.tp1_price:.4f} / ${p.tp2_price:.4f}",
                    f"{p.remaining_qty:,.1f}",
                    f"[{pnl_style}]${p.unrealized_pnl:+.2f} ({p.unrealized_pnl_pct:+.2f}%)[/{pnl_style}]",
                    f"{p.breadth_at_entry * 100:.0f}%",
                    status_str,
                )
        layout["positions"].update(Panel(pos_table, border_style="blue"))

        # 4. Universe Table (Top 30 Clean Mid-Caps)
        univ_table = Table(title="[bold]Monitored Universe (Top 30 Clean Mid-Caps)[/bold]", expand=True, box=None)
        univ_table.add_column("Coin", style="bold cyan")
        univ_table.add_column("Price", justify="right")
        univ_table.add_column("24h %", justify="right")
        univ_table.add_column("Funding", justify="right")
        univ_table.add_column("15m ΔZ", justify="right")
        univ_table.add_column("POC", justify="right")
        univ_table.add_column("VAH", justify="right")
        univ_table.add_column("VAL", justify="right")
        univ_table.add_column("Last Signal", justify="center")

        # Show first 8 coins compactly in the dashboard panel
        for sym in self.symbols[:8]:
            b = self.buffers.get(sym)
            if not b:
                univ_table.add_row(sym, "-", "-", "-", "-", "-", "-", "-", "[dim]LOADING[/dim]")
                continue

            chg_style = "green" if b.price_24h_pcnt >= 0 else "red"
            fr_color = "red" if b.funding_rate < 0 else "green"
            sig_text = f"[bold yellow]{b.last_signal_name}[/bold yellow]" if b.last_signal_name else "[dim]NONE[/dim]"

            univ_table.add_row(
                sym,
                f"${b.last_price:.4f}" if b.last_price > 0 else "-",
                f"[{chg_style}]{b.price_24h_pcnt:+.2f}%[/{chg_style}]",
                f"[{fr_color}]{b.funding_rate * 100:.4f}%[/{fr_color}]",
                f"{b.delta_z:+.2f}",
                f"${b.poc:.4f}" if b.poc > 0 else "-",
                f"${b.vah:.4f}" if b.vah > 0 else "-",
                f"${b.val:.4f}" if b.val > 0 else "-",
                sig_text,
            )
        layout["universe"].update(Panel(univ_table, border_style="dim"))

        # 5. Events Log Panel
        log_content = "\n".join(self.event_log) if self.event_log else "[dim]No events yet...[/dim]"
        layout["events"].update(Panel(Text.from_markup(log_content), title="[bold]Execution & Signal Events[/bold]", border_style="dim"))

        return layout

    async def run(self) -> None:
        """Main execution entry point."""
        console.print(Panel.fit(
            f"[bold cyan]Bybit Lean Regime: Live Real-Time Execution Engine[/bold cyan]\n"
            f"[dim]Mode: {self.mode.upper()} | Clean Mid-Caps: {self.target_count} | 15m Timeframe[/dim]\n"
            f"[dim]Mainnet Public WS: {PUBLIC_WS_URL} | Journal: {JOURNAL_DB_PATH}[/dim]",
            border_style="cyan"
        ))

        # 1. Universe Selection & Warmup
        await self.initialize_universe_and_warmup()

        # 2. Restore State from DuckDB Journal (Crash-Proof Persistence)
        if self.reset_journal:
            self.journal.reset_journal(self.mode, self.initial_equity)
            if self.mode == "paper":
                self.engine.cash = self.initial_equity
                self.engine.realized_pnl = 0.0
                self.engine.positions.clear()
            self.deposited_capital = self.initial_equity
            self.log_event(f"[bold yellow]⚠ Journal reset to clean state with initial equity ${self.initial_equity:,.2f}[/bold yellow]")

        state = self.journal.load_account_state(self.mode)
        if state:
            if self.mode == "paper":
                self.engine.cash = state["equity"]
                self.engine.realized_pnl = state["realized_pnl"]
            self.deposited_capital = state.get("deposited_capital", self.initial_equity)
            self.log_event(f"[bold green]✓ Restored account state: equity=${state['equity']:,.2f}, deposited=${self.deposited_capital:,.2f}, realized_pnl=${state['realized_pnl']:+,.2f}[/bold green]")
        else:
            self.deposited_capital = self.initial_equity
            self.journal.save_account_state(self.mode, self.initial_equity, 0.0, self.initial_equity)

        saved_positions = self.journal.load_active_positions(self.mode)
        restored_pos_count = 0
        for sp in saved_positions:
            sym = sp["symbol"]
            cur_price = self.buffers[sym].last_price if sym in self.buffers and self.buffers[sym].last_price > 0 else sp["entry_price"]
            filt = self.filters.get(sym, InstrumentFilter(symbol=sym))
            pos = Position(
                symbol=sym,
                regime_mode=sp["mode"],
                side=sp["side"],
                direction=1 if sp["side"] == "Buy" else -1,
                entry_price=sp["entry_price"],
                current_price=cur_price,
                qty=sp["initial_qty"],
                remaining_qty=sp["remaining_qty"],
                sl_price=sp["sl_price"],
                original_sl_price=sp["sl_price"],
                tp1_price=sp["tp1_price"],
                tp2_price=sp["tp2_price"],
                tp1_qty=round_step(sp["initial_qty"] * 0.5, filt.qty_step),
                tp2_qty=sp["remaining_qty"],
                tp1_hit=sp["tp1_hit"],
                be_activated=sp["tp1_hit"],
                entry_time=sp["entry_time"],
                breadth_at_entry=sp["breadth_at_entry"],
            )
            self.engine.positions[sym] = pos
            restored_pos_count += 1

        saved_cooldowns = self.journal.load_symbol_cooldowns()
        for sym, cd_ts in saved_cooldowns.items():
            if sym in self.buffers:
                self.buffers[sym].cooldown_until_ts = cd_ts

        if restored_pos_count > 0 or saved_cooldowns:
            self.log_event(f"[bold green]✓ Restored {restored_pos_count} active positions and {len(saved_cooldowns)} active cooldowns from journal.[/bold green]")

        # 3. Launch Background Tasks (Including Zombie Watchdog)
        tasks = [
            asyncio.create_task(self.ws_stream_loop()),
            asyncio.create_task(self.ws_watchdog_loop()),
            asyncio.create_task(self.position_monitor_loop()),
            asyncio.create_task(self.universe_refresh_loop()),
        ]

        # 4. Live Dashboard Render Loop
        try:
            with Live(self.generate_dashboard(), refresh_per_second=2, console=console, screen=False) as live:
                while self.is_running:
                    live.update(self.generate_dashboard())
                    await asyncio.sleep(0.5)

                    if self.smoke_test:
                        elapsed = time.time() - self.start_time
                        if elapsed >= self.smoke_duration:
                            self.log_event(f"[bold green]✓ Smoke test completed successfully ({int(elapsed)}s).[/bold green]")
                            break

        except (KeyboardInterrupt, asyncio.CancelledError):
            console.print("\n[yellow]Shutdown signal received...[/yellow]")
        finally:
            self.is_running = False
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            console.print("[bold green]Live executor exited cleanly.[/bold green]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bybit Lean Regime Live Real-Time Executor")
    parser.add_argument("--mode", choices=["paper", "bybit-demo", "bybit-live"], default="paper", help="Execution mode (default: paper)")
    parser.add_argument("--top-n", type=int, default=30, help="Universe size (default: 30)")
    parser.add_argument("--initial-equity", "--equity", dest="initial_equity", type=float, default=10.0, help="Initial equity / starting capital (default: 10.0)")
    parser.add_argument("--reset-journal", action="store_true", help="Reset journal database to clean state with initial equity")
    parser.add_argument("--smoke-test", action="store_true", help="Run smoke test then exit cleanly")
    parser.add_argument("--duration", type=int, default=60, help="Smoke test duration in seconds (default: 60)")

    args = parser.parse_args()

    executor = BybitLiveExecutor(
        mode=args.mode,
        target_count=args.top_n,
        initial_equity=args.initial_equity,
        reset_journal=args.reset_journal,
        smoke_test=args.smoke_test,
        smoke_duration=args.duration,
    )

    try:
        asyncio.run(executor.run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
