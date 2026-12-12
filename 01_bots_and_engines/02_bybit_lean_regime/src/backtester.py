"""Time-synchronized multi-asset portfolio backtester with strict Bybit V5 friction models."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Strict architectural friction parameters per SKILL.md (Step 5 Doubled Stress-Test Invariants)
TAKER_FEE = 0.00110      # 0.110% (2x 0.055% baseline) for market entries and stop-loss exits
TAKER_SLIPPAGE = 0.00060 # 0.060% (2x 0.030% baseline) slippage on taker orders
MAKER_FEE = 0.00040      # 0.040% (2x 0.020% baseline) for passive limit TP1 and TP2 fills
MAKER_SLIPPAGE = 0.00000 # 0% slippage on limit order book fills


def get_capital_tier_params(equity: float) -> Tuple[str, int, float, float]:
    """Return (tier_name, max_positions, risk_pct, max_leverage) based on mark-to-market equity.
    
    Tiers (Step 9 Invariants):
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


@dataclass
class Position:
    symbol: str
    mode: str
    direction: int   # 1 for Long, -1 for Short
    entry_time: Any
    entry_price: float
    total_units: float
    remaining_units: float
    nominal_risk_usd: float # Initial 1R risk budget in dollars
    sl_price: float
    tp1_price: float
    tp2_price: float
    tp1_ratio: float
    tp2_ratio: float
    tp1_hit: bool = False
    tp2_hit: bool = False
    entry_fee_usd: float = 0.0
    realized_pnl_usd: float = 0.0
    exit_fee_usd: float = 0.0
    exit_time: Optional[Any] = None
    exit_reason: str = ""


@dataclass
class TradeRecord:
    symbol: str
    mode: str
    direction: int
    entry_time: Any
    exit_time: Any
    entry_price: float
    sl_price_init: float
    tp1_price: float
    tp2_price: float
    tp1_hit: bool
    tp2_hit: bool
    exit_reason: str
    nominal_risk_usd: float
    gross_pnl_usd: float
    net_pnl_usd: float
    pnl_r: float
    fees_paid_usd: float


class PortfolioBacktester:
    """Time-synchronized multi-asset portfolio execution simulator.
    
    Steps chronologically timestamp-by-timestamp across all universe symbols,
    enforcing portfolio-level capital constraints, max concurrent positions,
    per-symbol 16-bar cooldowns, signal ranking by |delta_z|, exact friction models,
    and fee-covered breakeven stops (+0.20%).
    """

    def __init__(
        self,
        initial_equity: float = 1000.0,
        risk_per_trade_pct: float = 0.01,       # 1.0% equity risk per trade (1R)
        max_notional_cap_pct: float = 2.50,     # Max notional = 250% current equity (up to 2.5x leverage)
        max_concurrent_positions: int = 4,
        cooldown_bars: int = 16,                # 16 bars = 4 hours per symbol cooldown
        fee_covered_be_pct: float = 0.0020,     # +0.20% fee-covered breakeven (covers 0.170% taker friction)
        taker_fee: float = TAKER_FEE,
        taker_slippage: float = TAKER_SLIPPAGE,
        maker_fee: float = MAKER_FEE,
        maker_slippage: float = MAKER_SLIPPAGE,
        enable_capital_tiering: bool = True,
        min_notional_guard: float = 5.50,
        weekly_deposit_amount: float = 0.0,
        weekly_deposit_interval_days: float = 7.0,
    ) -> None:
        self.initial_equity = initial_equity
        self.risk_per_trade_pct = risk_per_trade_pct
        self.max_notional_cap_pct = max_notional_cap_pct
        self.max_concurrent_positions = max_concurrent_positions
        self.cooldown_ms = cooldown_bars * 15 * 60 * 1000 # 16 * 15m in ms
        self.fee_covered_be_pct = fee_covered_be_pct
        self.taker_friction = taker_fee + taker_slippage   # 0.00170
        self.maker_friction = maker_fee + maker_slippage   # 0.00040
        self.enable_capital_tiering = enable_capital_tiering
        self.min_notional_guard = min_notional_guard
        self.weekly_deposit_amount = weekly_deposit_amount
        self.weekly_deposit_interval_days = weekly_deposit_interval_days

    def run_backtest(
        self,
        symbol_dfs: Dict[str, pd.DataFrame],
        days: float = 14.0,
    ) -> Dict[str, Any]:
        """Execute portfolio backtest across time-synchronized market streams."""
        if not symbol_dfs:
            return {"error": "No symbol data provided"}

        # Prepare fast timestamp-indexed lookup tables
        prepared_dfs: Dict[str, pd.DataFrame] = {}
        all_timestamps_set = set()

        for sym, df in symbol_dfs.items():
            if df.empty or "timestamp" not in df.columns:
                continue
            df_clean = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).copy()
            df_indexed = df_clean.set_index("timestamp")
            prepared_dfs[sym] = df_indexed
            all_timestamps_set.update(df_clean["timestamp"].tolist())

        if not prepared_dfs:
            return {"error": "Prepared data is empty"}

        sorted_timestamps = sorted(list(all_timestamps_set))

        # Simulation state
        cash = self.initial_equity
        total_deposited = self.initial_equity
        last_deposit_ts = sorted_timestamps[0] if sorted_timestamps else 0
        deposit_interval_ms = int(self.weekly_deposit_interval_days * 86400 * 1000)

        open_positions: Dict[str, Position] = {}
        last_exit_ts: Dict[str, int] = {} # Per-symbol cooldown tracking
        closed_trades: List[TradeRecord] = []
        equity_curve: List[Dict[str, Any]] = []

        for ts in sorted_timestamps:
            # Check weekly deposit injection if configured
            if self.weekly_deposit_amount > 0 and (ts - last_deposit_ts) >= deposit_interval_ms:
                cash += self.weekly_deposit_amount
                total_deposited += self.weekly_deposit_amount
                last_deposit_ts = ts
            # ─────────────────────────────────────────────────────────────
            # Phase 1: Process Open Positions Exits on Current Bar
            # ─────────────────────────────────────────────────────────────
            symbols_to_close = []

            for sym, pos in list(open_positions.items()):
                df_sym = prepared_dfs.get(sym)
                if df_sym is None or ts not in df_sym.index:
                    continue

                bar = df_sym.loc[ts]
                h = float(bar["high"])
                l = float(bar["low"])
                c = float(bar["close"])
                dt = bar.get("datetime", ts)

                # ── LONG POSITION EXIT LOGIC ──
                if pos.direction == 1:
                    if not pos.tp1_hit:
                        # 1. Stop-Loss check (Taker friction)
                        if l <= pos.sl_price:
                            loss_gross = pos.total_units * (pos.sl_price - pos.entry_price)
                            exit_fee = (pos.total_units * pos.sl_price) * self.taker_friction
                            net_loss = loss_gross - exit_fee
                            cash += net_loss
                            pos.realized_pnl_usd += net_loss
                            pos.exit_fee_usd += exit_fee
                            pos.exit_time = dt
                            pos.exit_reason = "STOP_LOSS"
                            symbols_to_close.append(sym)
                            last_exit_ts[sym] = ts
                            closed_trades.append(TradeRecord(
                                symbol=pos.symbol,
                                mode=pos.mode,
                                direction=1,
                                entry_time=pos.entry_time,
                                exit_time=dt,
                                entry_price=pos.entry_price,
                                sl_price_init=pos.sl_price,
                                tp1_price=pos.tp1_price,
                                tp2_price=pos.tp2_price,
                                tp1_hit=False,
                                tp2_hit=False,
                                exit_reason="STOP_LOSS",
                                nominal_risk_usd=pos.nominal_risk_usd,
                                gross_pnl_usd=loss_gross,
                                net_pnl_usd=net_loss - pos.entry_fee_usd,
                                pnl_r=(net_loss - pos.entry_fee_usd) / pos.nominal_risk_usd if pos.nominal_risk_usd > 0 else 0.0,
                                fees_paid_usd=pos.entry_fee_usd + exit_fee,
                            ))
                            continue

                        # 2. Take-Profit 1 check (Maker limit fill)
                        if h >= pos.tp1_price:
                            tp1_units = pos.total_units * pos.tp1_ratio
                            tp1_gross = tp1_units * (pos.tp1_price - pos.entry_price)
                            tp1_exit_fee = (tp1_units * pos.tp1_price) * self.maker_friction
                            cash += (tp1_gross - tp1_exit_fee)
                            pos.realized_pnl_usd += (tp1_gross - tp1_exit_fee)
                            pos.exit_fee_usd += tp1_exit_fee
                            pos.tp1_hit = True
                            pos.remaining_units = pos.total_units - tp1_units

                            # Smart TP2 Auto-Merge (100% position closed on TP1 fill)
                            if pos.tp2_ratio <= 0.0 or pos.remaining_units <= 0:
                                pos.exit_time = dt
                                pos.exit_reason = "FULL_WIN_TP1_ONLY"
                                symbols_to_close.append(sym)
                                last_exit_ts[sym] = ts
                                total_net = pos.realized_pnl_usd - pos.entry_fee_usd
                                closed_trades.append(TradeRecord(
                                    symbol=pos.symbol,
                                    mode=pos.mode,
                                    direction=1,
                                    entry_time=pos.entry_time,
                                    exit_time=dt,
                                    entry_price=pos.entry_price,
                                    sl_price_init=pos.sl_price,
                                    tp1_price=pos.tp1_price,
                                    tp2_price=pos.tp2_price,
                                    tp1_hit=True,
                                    tp2_hit=False,
                                    exit_reason="FULL_WIN_TP1_ONLY",
                                    nominal_risk_usd=pos.nominal_risk_usd,
                                    gross_pnl_usd=tp1_gross,
                                    net_pnl_usd=total_net,
                                    pnl_r=total_net / pos.nominal_risk_usd if pos.nominal_risk_usd > 0 else 0.0,
                                    fees_paid_usd=pos.entry_fee_usd + tp1_exit_fee,
                                ))
                                continue
                            
                            # Move stop to Fee-Covered Breakeven (+0.10%)
                            pos.sl_price = pos.entry_price * (1.0 + self.fee_covered_be_pct)

                            # Check if TP2 hit on the same bar
                            if h >= pos.tp2_price:
                                runner_gross = pos.remaining_units * (pos.tp2_price - pos.entry_price)
                                runner_fee = (pos.remaining_units * pos.tp2_price) * self.maker_friction
                                cash += (runner_gross - runner_fee)
                                pos.realized_pnl_usd += (runner_gross - runner_fee)
                                pos.exit_fee_usd += runner_fee
                                pos.tp2_hit = True
                                pos.exit_time = dt
                                pos.exit_reason = "FULL_WIN_TP1_TP2"
                                symbols_to_close.append(sym)
                                last_exit_ts[sym] = ts
                                total_net = pos.realized_pnl_usd - pos.entry_fee_usd
                                closed_trades.append(TradeRecord(
                                    symbol=pos.symbol,
                                    mode=pos.mode,
                                    direction=1,
                                    entry_time=pos.entry_time,
                                    exit_time=dt,
                                    entry_price=pos.entry_price,
                                    sl_price_init=pos.sl_price,
                                    tp1_price=pos.tp1_price,
                                    tp2_price=pos.tp2_price,
                                    tp1_hit=True,
                                    tp2_hit=True,
                                    exit_reason="FULL_WIN_TP1_TP2",
                                    nominal_risk_usd=pos.nominal_risk_usd,
                                    gross_pnl_usd=tp1_gross + runner_gross,
                                    net_pnl_usd=total_net,
                                    pnl_r=total_net / pos.nominal_risk_usd if pos.nominal_risk_usd > 0 else 0.0,
                                    fees_paid_usd=pos.entry_fee_usd + pos.exit_fee_usd,
                                ))
                                continue

                    else:
                        # TP1 already hit; managing remaining runner
                        # Check TP2 (Maker limit fill)
                        if h >= pos.tp2_price:
                            runner_gross = pos.remaining_units * (pos.tp2_price - pos.entry_price)
                            runner_fee = (pos.remaining_units * pos.tp2_price) * self.maker_friction
                            cash += (runner_gross - runner_fee)
                            pos.realized_pnl_usd += (runner_gross - runner_fee)
                            pos.exit_fee_usd += runner_fee
                            pos.tp2_hit = True
                            pos.exit_time = dt
                            pos.exit_reason = "FULL_WIN_TP1_TP2"
                            symbols_to_close.append(sym)
                            last_exit_ts[sym] = ts
                            total_net = pos.realized_pnl_usd - pos.entry_fee_usd
                            closed_trades.append(TradeRecord(
                                symbol=pos.symbol,
                                mode=pos.mode,
                                direction=1,
                                entry_time=pos.entry_time,
                                exit_time=dt,
                                entry_price=pos.entry_price,
                                sl_price_init=pos.sl_price,
                                tp1_price=pos.tp1_price,
                                tp2_price=pos.tp2_price,
                                tp1_hit=True,
                                tp2_hit=True,
                                exit_reason="FULL_WIN_TP1_TP2",
                                nominal_risk_usd=pos.nominal_risk_usd,
                                gross_pnl_usd=pos.realized_pnl_usd + pos.exit_fee_usd,
                                net_pnl_usd=total_net,
                                pnl_r=total_net / pos.nominal_risk_usd if pos.nominal_risk_usd > 0 else 0.0,
                                fees_paid_usd=pos.entry_fee_usd + pos.exit_fee_usd,
                            ))
                            continue

                        # Check Fee-Covered Breakeven Stop (Taker friction)
                        elif l <= pos.sl_price:
                            runner_gross = pos.remaining_units * (pos.sl_price - pos.entry_price)
                            runner_fee = (pos.remaining_units * pos.sl_price) * self.taker_friction
                            cash += (runner_gross - runner_fee)
                            pos.realized_pnl_usd += (runner_gross - runner_fee)
                            pos.exit_fee_usd += runner_fee
                            pos.exit_time = dt
                            pos.exit_reason = "TP1_THEN_BREAKEVEN"
                            symbols_to_close.append(sym)
                            last_exit_ts[sym] = ts
                            total_net = pos.realized_pnl_usd - pos.entry_fee_usd
                            closed_trades.append(TradeRecord(
                                symbol=pos.symbol,
                                mode=pos.mode,
                                direction=1,
                                entry_time=pos.entry_time,
                                exit_time=dt,
                                entry_price=pos.entry_price,
                                sl_price_init=pos.sl_price,
                                tp1_price=pos.tp1_price,
                                tp2_price=pos.tp2_price,
                                tp1_hit=True,
                                tp2_hit=False,
                                exit_reason="TP1_THEN_BREAKEVEN",
                                nominal_risk_usd=pos.nominal_risk_usd,
                                gross_pnl_usd=pos.realized_pnl_usd + pos.exit_fee_usd,
                                net_pnl_usd=total_net,
                                pnl_r=total_net / pos.nominal_risk_usd if pos.nominal_risk_usd > 0 else 0.0,
                                fees_paid_usd=pos.entry_fee_usd + pos.exit_fee_usd,
                            ))
                            continue

                # ── SHORT POSITION EXIT LOGIC ──
                elif pos.direction == -1:
                    if not pos.tp1_hit:
                        # 1. Stop-Loss check (Taker friction)
                        if h >= pos.sl_price:
                            loss_gross = pos.total_units * (pos.entry_price - pos.sl_price)
                            exit_fee = (pos.total_units * pos.sl_price) * self.taker_friction
                            net_loss = loss_gross - exit_fee
                            cash += net_loss
                            pos.realized_pnl_usd += net_loss
                            pos.exit_fee_usd += exit_fee
                            pos.exit_time = dt
                            pos.exit_reason = "STOP_LOSS"
                            symbols_to_close.append(sym)
                            last_exit_ts[sym] = ts
                            closed_trades.append(TradeRecord(
                                symbol=pos.symbol,
                                mode=pos.mode,
                                direction=-1,
                                entry_time=pos.entry_time,
                                exit_time=dt,
                                entry_price=pos.entry_price,
                                sl_price_init=pos.sl_price,
                                tp1_price=pos.tp1_price,
                                tp2_price=pos.tp2_price,
                                tp1_hit=False,
                                tp2_hit=False,
                                exit_reason="STOP_LOSS",
                                nominal_risk_usd=pos.nominal_risk_usd,
                                gross_pnl_usd=loss_gross,
                                net_pnl_usd=net_loss - pos.entry_fee_usd,
                                pnl_r=(net_loss - pos.entry_fee_usd) / pos.nominal_risk_usd if pos.nominal_risk_usd > 0 else 0.0,
                                fees_paid_usd=pos.entry_fee_usd + exit_fee,
                            ))
                            continue

                        # 2. Take-Profit 1 check (Maker limit fill)
                        if l <= pos.tp1_price:
                            tp1_units = pos.total_units * pos.tp1_ratio
                            tp1_gross = tp1_units * (pos.entry_price - pos.tp1_price)
                            tp1_exit_fee = (tp1_units * pos.tp1_price) * self.maker_friction
                            cash += (tp1_gross - tp1_exit_fee)
                            pos.realized_pnl_usd += (tp1_gross - tp1_exit_fee)
                            pos.exit_fee_usd += tp1_exit_fee
                            pos.tp1_hit = True
                            pos.remaining_units = pos.total_units - tp1_units

                            # Smart TP2 Auto-Merge (100% position closed on TP1 fill)
                            if pos.tp2_ratio <= 0.0 or pos.remaining_units <= 0:
                                pos.exit_time = dt
                                pos.exit_reason = "FULL_WIN_TP1_ONLY"
                                symbols_to_close.append(sym)
                                last_exit_ts[sym] = ts
                                total_net = pos.realized_pnl_usd - pos.entry_fee_usd
                                closed_trades.append(TradeRecord(
                                    symbol=pos.symbol,
                                    mode=pos.mode,
                                    direction=-1,
                                    entry_time=pos.entry_time,
                                    exit_time=dt,
                                    entry_price=pos.entry_price,
                                    sl_price_init=pos.sl_price,
                                    tp1_price=pos.tp1_price,
                                    tp2_price=pos.tp2_price,
                                    tp1_hit=True,
                                    tp2_hit=False,
                                    exit_reason="FULL_WIN_TP1_ONLY",
                                    nominal_risk_usd=pos.nominal_risk_usd,
                                    gross_pnl_usd=tp1_gross,
                                    net_pnl_usd=total_net,
                                    pnl_r=total_net / pos.nominal_risk_usd if pos.nominal_risk_usd > 0 else 0.0,
                                    fees_paid_usd=pos.entry_fee_usd + tp1_exit_fee,
                                ))
                                continue
                            
                            # Move stop to Fee-Covered Breakeven (-0.10%)
                            pos.sl_price = pos.entry_price * (1.0 - self.fee_covered_be_pct)

                            # Check if TP2 hit on the same bar
                            if l <= pos.tp2_price:
                                runner_gross = pos.remaining_units * (pos.entry_price - pos.tp2_price)
                                runner_fee = (pos.remaining_units * pos.tp2_price) * self.maker_friction
                                cash += (runner_gross - runner_fee)
                                pos.realized_pnl_usd += (runner_gross - runner_fee)
                                pos.exit_fee_usd += runner_fee
                                pos.tp2_hit = True
                                pos.exit_time = dt
                                pos.exit_reason = "FULL_WIN_TP1_TP2"
                                symbols_to_close.append(sym)
                                last_exit_ts[sym] = ts
                                total_net = pos.realized_pnl_usd - pos.entry_fee_usd
                                closed_trades.append(TradeRecord(
                                    symbol=pos.symbol,
                                    mode=pos.mode,
                                    direction=-1,
                                    entry_time=pos.entry_time,
                                    exit_time=dt,
                                    entry_price=pos.entry_price,
                                    sl_price_init=pos.sl_price,
                                    tp1_price=pos.tp1_price,
                                    tp2_price=pos.tp2_price,
                                    tp1_hit=True,
                                    tp2_hit=True,
                                    exit_reason="FULL_WIN_TP1_TP2",
                                    nominal_risk_usd=pos.nominal_risk_usd,
                                    gross_pnl_usd=tp1_gross + runner_gross,
                                    net_pnl_usd=total_net,
                                    pnl_r=total_net / pos.nominal_risk_usd if pos.nominal_risk_usd > 0 else 0.0,
                                    fees_paid_usd=pos.entry_fee_usd + pos.exit_fee_usd,
                                ))
                                continue

                    else:
                        # TP1 already hit; managing remaining runner
                        # Check TP2 (Maker limit fill)
                        if l <= pos.tp2_price:
                            runner_gross = pos.remaining_units * (pos.entry_price - pos.tp2_price)
                            runner_fee = (pos.remaining_units * pos.tp2_price) * self.maker_friction
                            cash += (runner_gross - runner_fee)
                            pos.realized_pnl_usd += (runner_gross - runner_fee)
                            pos.exit_fee_usd += runner_fee
                            pos.tp2_hit = True
                            pos.exit_time = dt
                            pos.exit_reason = "FULL_WIN_TP1_TP2"
                            symbols_to_close.append(sym)
                            last_exit_ts[sym] = ts
                            total_net = pos.realized_pnl_usd - pos.entry_fee_usd
                            closed_trades.append(TradeRecord(
                                symbol=pos.symbol,
                                mode=pos.mode,
                                direction=-1,
                                entry_time=pos.entry_time,
                                exit_time=dt,
                                entry_price=pos.entry_price,
                                sl_price_init=pos.sl_price,
                                tp1_price=pos.tp1_price,
                                tp2_price=pos.tp2_price,
                                tp1_hit=True,
                                tp2_hit=True,
                                exit_reason="FULL_WIN_TP1_TP2",
                                nominal_risk_usd=pos.nominal_risk_usd,
                                gross_pnl_usd=pos.realized_pnl_usd + pos.exit_fee_usd,
                                net_pnl_usd=total_net,
                                pnl_r=total_net / pos.nominal_risk_usd if pos.nominal_risk_usd > 0 else 0.0,
                                fees_paid_usd=pos.entry_fee_usd + pos.exit_fee_usd,
                            ))
                            continue

                        # Check Fee-Covered Breakeven Stop (Taker friction)
                        elif h >= pos.sl_price:
                            runner_gross = pos.remaining_units * (pos.entry_price - pos.sl_price)
                            runner_fee = (pos.remaining_units * pos.sl_price) * self.taker_friction
                            cash += (runner_gross - runner_fee)
                            pos.realized_pnl_usd += (runner_gross - runner_fee)
                            pos.exit_fee_usd += runner_fee
                            pos.exit_time = dt
                            pos.exit_reason = "TP1_THEN_BREAKEVEN"
                            symbols_to_close.append(sym)
                            last_exit_ts[sym] = ts
                            total_net = pos.realized_pnl_usd - pos.entry_fee_usd
                            closed_trades.append(TradeRecord(
                                symbol=pos.symbol,
                                mode=pos.mode,
                                direction=-1,
                                entry_time=pos.entry_time,
                                exit_time=dt,
                                entry_price=pos.entry_price,
                                sl_price_init=pos.sl_price,
                                tp1_price=pos.tp1_price,
                                tp2_price=pos.tp2_price,
                                tp1_hit=True,
                                tp2_hit=False,
                                exit_reason="TP1_THEN_BREAKEVEN",
                                nominal_risk_usd=pos.nominal_risk_usd,
                                gross_pnl_usd=pos.realized_pnl_usd + pos.exit_fee_usd,
                                net_pnl_usd=total_net,
                                pnl_r=total_net / pos.nominal_risk_usd if pos.nominal_risk_usd > 0 else 0.0,
                                fees_paid_usd=pos.entry_fee_usd + pos.exit_fee_usd,
                            ))
                            continue

            # Remove exited positions
            for sym in symbols_to_close:
                if sym in open_positions:
                    del open_positions[sym]

            # ─────────────────────────────────────────────────────────────
            # Phase 2: Compute Current Mark-to-Market Portfolio Equity
            # ─────────────────────────────────────────────────────────────
            unrealized_pnl = 0.0
            for sym, pos in open_positions.items():
                df_sym = prepared_dfs.get(sym)
                if df_sym is not None and ts in df_sym.index:
                    cur_close = float(df_sym.loc[ts]["close"])
                    if pos.direction == 1:
                        unrealized_pnl += pos.remaining_units * (cur_close - pos.entry_price)
                    else:
                        unrealized_pnl += pos.remaining_units * (pos.entry_price - cur_close)

            current_portfolio_equity = max(10.0, cash + unrealized_pnl)
            equity_curve.append({
                "timestamp": ts,
                "equity": current_portfolio_equity,
                "open_positions": len(open_positions),
            })

            # ─────────────────────────────────────────────────────────────
            # Phase 3: Evaluate New Signals on Current Bar (with Dynamic Tiering & Cooldown)
            # ─────────────────────────────────────────────────────────────
            if self.enable_capital_tiering:
                tier_name, max_pos, risk_pct, max_lev = get_capital_tier_params(current_portfolio_equity)
            else:
                tier_name, max_pos, risk_pct, max_lev = "FIXED", self.max_concurrent_positions, self.risk_per_trade_pct, self.max_notional_cap_pct

            available_slots = max_pos - len(open_positions)
            if available_slots > 0:
                candidate_signals = []

                for sym, df_sym in prepared_dfs.items():
                    if sym in open_positions or ts not in df_sym.index:
                        continue

                    # Cooldown check per symbol
                    if sym in last_exit_ts and (ts - last_exit_ts[sym]) < self.cooldown_ms:
                        continue

                    bar = df_sym.loc[ts]
                    sig = bar.get("signal")
                    if sig and pd.notna(sig):
                        dz = float(bar.get("delta_z", 0.0))
                        candidate_signals.append({
                            "symbol": sym,
                            "signal": sig,
                            "direction": int(bar["direction"]),
                            "close": float(bar["close"]),
                            "sl_price": float(bar["sl_price"]),
                            "tp1_price": float(bar["tp1_price"]),
                            "tp2_price": float(bar["tp2_price"]),
                            "tp1_ratio": float(bar["tp1_ratio"]),
                            "tp2_ratio": float(bar["tp2_ratio"]),
                            "abs_delta_z": abs(dz),
                            "datetime": bar.get("datetime", ts),
                        })

                if candidate_signals:
                    # Rank signals by abs(delta_z) descending
                    candidate_signals.sort(key=lambda x: x["abs_delta_z"], reverse=True)
                    selected_signals = candidate_signals[:available_slots]

                    for s in selected_signals:
                        c_px = s["close"]
                        sl_px = s["sl_price"]
                        risk_dollars = current_portfolio_equity * risk_pct
                        stop_pct = abs(c_px - sl_px) / c_px
                        if stop_pct <= 0:
                            continue

                        # Dynamic volatility-adjusted leverage sizing per capital tier:
                        position_notional = min(
                            risk_dollars / max(stop_pct, 0.006),
                            current_portfolio_equity * max_lev
                        )

                        # Enforce Bybit $5.50 min-notional guard
                        if position_notional < self.min_notional_guard:
                            continue

                        units = position_notional / c_px
                        actual_risk_usd = units * abs(c_px - sl_px)

                        # Smart TP2 Auto-Merge: if TP2 runner notional < $5.50, merge 100% into TP1
                        tp1_ratio = s["tp1_ratio"]
                        tp2_ratio = s["tp2_ratio"]
                        tp2_notional = units * tp2_ratio * s["tp2_price"]
                        if tp2_notional < self.min_notional_guard:
                            tp1_ratio = 1.0
                            tp2_ratio = 0.0

                        # Deduct entry friction (Taker fee + slippage = 0.170%)
                        entry_fee = position_notional * self.taker_friction
                        cash -= entry_fee

                        open_positions[s["symbol"]] = Position(
                            symbol=s["symbol"],
                            mode=s["signal"],
                            direction=s["direction"],
                            entry_time=s["datetime"],
                            entry_price=c_px,
                            total_units=units,
                            remaining_units=units,
                            nominal_risk_usd=actual_risk_usd,
                            sl_price=sl_px,
                            tp1_price=s["tp1_price"],
                            tp2_price=s["tp2_price"],
                            tp1_ratio=tp1_ratio,
                            tp2_ratio=tp2_ratio,
                            entry_fee_usd=entry_fee,
                        )

        # ─────────────────────────────────────────────────────────────
        # Final Summary Calculations
        # ─────────────────────────────────────────────────────────────
        final_equity = equity_curve[-1]["equity"] if equity_curve else self.initial_equity
        net_profit_usd = final_equity - self.initial_equity
        net_profit_pct = (net_profit_usd / self.initial_equity) * 100.0 if self.initial_equity > 0 else 0.0

        pure_profit_usd = final_equity - total_deposited
        pure_profit_pct = (pure_profit_usd / total_deposited) * 100.0 if total_deposited > 0 else 0.0

        total_trades = len(closed_trades)
        tp1_wins = [t for t in closed_trades if t.tp1_hit]
        tp2_wins = [t for t in closed_trades if t.tp2_hit]

        win_rate_tp1 = (len(tp1_wins) / total_trades * 100.0) if total_trades > 0 else 0.0
        full_win_rate = (len(tp2_wins) / total_trades * 100.0) if total_trades > 0 else 0.0

        gross_profits = [t.net_pnl_usd for t in closed_trades if t.net_pnl_usd > 0]
        gross_losses = [abs(t.net_pnl_usd) for t in closed_trades if t.net_pnl_usd <= 0]
        sum_profit = sum(gross_profits)
        sum_loss = sum(gross_losses)
        profit_factor = (sum_profit / sum_loss) if sum_loss > 0 else (float("inf") if sum_profit > 0 else 0.0)

        # Average trades per 3-day window
        avg_trades_3d = (total_trades / max(days, 1.0)) * 3.0

        # Expectancy
        expectancy_r = np.mean([t.pnl_r for t in closed_trades]) if closed_trades else 0.0
        expectancy_usd = (pure_profit_usd / total_trades) if total_trades > 0 else 0.0

        # Max Drawdown %
        equities = [eq["equity"] for eq in equity_curve]
        peak = np.maximum.accumulate(equities)
        drawdowns = (equities - peak) / peak
        max_drawdown_pct = abs(float(np.min(drawdowns))) * 100.0 if len(drawdowns) > 0 else 0.0

        # Regime Mode Breakdown across all 4 modes
        regime_breakdown = {}
        for mode in ["ROTATION_SHORT", "ROTATION_LONG", "SQUEEZE_LONG", "BREAKDOWN_SHORT"]:
            mode_trades = [t for t in closed_trades if t.mode == mode]
            m_count = len(mode_trades)
            m_tp1 = len([t for t in mode_trades if t.tp1_hit])
            m_tp2 = len([t for t in mode_trades if t.tp2_hit])
            m_net = sum([t.net_pnl_usd for t in mode_trades])
            m_gross_p = sum([t.net_pnl_usd for t in mode_trades if t.net_pnl_usd > 0])
            m_gross_l = sum([abs(t.net_pnl_usd) for t in mode_trades if t.net_pnl_usd <= 0])
            m_pf = (m_gross_p / m_gross_l) if m_gross_l > 0 else (float("inf") if m_gross_p > 0 else 0.0)
            m_exp_r = np.mean([t.pnl_r for t in mode_trades]) if mode_trades else 0.0

            regime_breakdown[mode] = {
                "trades": m_count,
                "win_rate_tp1": (m_tp1 / m_count * 100.0) if m_count > 0 else 0.0,
                "full_win_rate": (m_tp2 / m_count * 100.0) if m_count > 0 else 0.0,
                "net_pnl_usd": m_net,
                "profit_factor": m_pf,
                "expectancy_r": m_exp_r,
            }

        # Top 5 Most Traded Symbols
        symbol_counts = pd.Series([t.symbol for t in closed_trades]).value_counts().head(5).to_dict()

        return {
            "initial_equity": self.initial_equity,
            "total_deposited": total_deposited,
            "final_equity": final_equity,
            "net_profit_usd": net_profit_usd,
            "net_profit_pct": net_profit_pct,
            "pure_profit_usd": pure_profit_usd,
            "pure_profit_pct": pure_profit_pct,
            "total_trades": total_trades,
            "avg_trades_3d": avg_trades_3d,
            "win_rate_tp1": win_rate_tp1,
            "full_win_rate": full_win_rate,
            "profit_factor": profit_factor,
            "expectancy_r": expectancy_r,
            "expectancy_usd": expectancy_usd,
            "max_drawdown_pct": max_drawdown_pct,
            "regime_breakdown": regime_breakdown,
            "top_symbols": symbol_counts,
            "closed_trades": [t.__dict__ for t in closed_trades],
            "equity_curve": equity_curve,
        }
