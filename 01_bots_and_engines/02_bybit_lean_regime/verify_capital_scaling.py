"""Multi-Week Capital Scaling & Deposit Ledger Verification.

Compares:
- Run A: Micro-Capital Forward Test ($10.00 initial equity, 1 slot, 2.0% risk, 5x leverage, $5.50 min-notional guard)
- Run B: Starter Capital + Weekly Deposits ($100.00 initial equity + $25.00 weekly deposit ledger)
Evaluated across the full continuous 44-day dataset under both 2x Doubled Stress Fees and 1x Normal Fees.
"""

from __future__ import annotations

import sys
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.backtester import PortfolioBacktester, get_capital_tier_params
from src.data_loader import BybitDataLoader
from src.regime_core import calculate_regime_signals, compute_cross_sectional_breadth
from src.universe import UniverseSelector, TRADFI_EXCLUSIONS, EXCLUDED_MAJORS

console = Console(width=140)


def run_capital_scaling_verification() -> None:
    console.print(Panel.fit(
        "[bold cyan]Bybit Lean Regime: Step 9 Capital Scaling & Deposit Ledger Verification[/bold cyan]\n"
        "[dim]Comparing $10 Micro-Capital vs $100 + $25/Week Deposit Ledger | 44 Days (4,224 Bars/coin)[/dim]\n"
        "[dim]Testing Bybit $5.50 Min-Notional Guard, Smart TP2 Auto-Merge, and Micro-Capital Auto-Tiering[/dim]",
        border_style="cyan"
    ))

    db_path = "data/market_cache.duckdb"
    loader = BybitDataLoader(db_path=db_path, concurrency_limit=5)

    # 1. Purge forbidden TradFi tokens
    console.print("\n[bold yellow]Step 1: Auditing Cache for TradFi Tokens...[/bold yellow]")
    to_purge = list(TRADFI_EXCLUSIONS.union(EXCLUDED_MAJORS))
    loader.delete_symbols(to_purge)
    console.print(" [green]•[/green] Cache verified clean.")

    # 2. Universe Selection
    console.print("\n[bold yellow]Step 2: Selecting Clean Native Crypto Universe (Top 30)...[/bold yellow]")
    selector = UniverseSelector()
    top_symbols = selector.get_midcap_universe(top_n=30)
    console.print(f" [green]•[/green] Active clean mid-caps: {top_symbols[:8]}... (30 total)")

    # 3. Load 44-Day Multi-Stream Data
    console.print("\n[bold yellow]Step 3: Loading 44-Day Multi-Stream Data from Cache...[/bold yellow]")
    t0 = time.time()
    universe_dfs = loader.load_universe_data_sync(symbols=top_symbols, days=44, force_refresh=False)
    dl_time = time.time() - t0
    loaded_count = sum(1 for df in universe_dfs.values() if not df.empty and len(df) >= 3000)
    console.print(f" [bold green]✓ Loaded full 44-day dataset for {loaded_count}/{len(top_symbols)} symbols in {dl_time:.2f}s[/bold green]")

    # 4. Compute Breadth and Signals
    console.print("\n[bold yellow]Step 4: Computing Cross-Sectional Breadth & Step 7 Signals...[/bold yellow]")
    t_feat = time.time()
    breadth_df = compute_cross_sectional_breadth(universe_dfs)

    signaled_dfs: Dict[str, pd.DataFrame] = {}
    for sym, df in universe_dfs.items():
        if df.empty or len(df) < 500:
            continue
        df_sig = calculate_regime_signals(df, profile_window=96, profile_bins=24, va_pct=0.70, breadth_df=breadth_df)
        signaled_dfs[sym] = df_sig

    feat_time = time.time() - t_feat
    console.print(f" [bold green]✓ Computed signals across {len(signaled_dfs)} symbols in {feat_time:.2f}s[/bold green]")

    # 5. Run Portfolio Backtests across 4 Configurations:
    # Run A: $10 Micro-Capital (2x Stress Fees & 1x Normal Fees)
    # Run B: $100 Starter + $25/Week Deposit (2x Stress Fees & 1x Normal Fees)
    console.print("\n[bold yellow]Step 5: Executing Multi-Asset Time-Synchronized Backtests...[/bold yellow]")

    # Run A (2x Fees)
    bt_run_a_2x = PortfolioBacktester(
        initial_equity=10.0,
        enable_capital_tiering=True,
        min_notional_guard=5.50,
        weekly_deposit_amount=0.0,
        taker_fee=0.00110,
        taker_slippage=0.00060,
        maker_fee=0.00040,
        maker_slippage=0.00000,
        fee_covered_be_pct=0.0020,
    )
    res_a_2x = bt_run_a_2x.run_backtest(signaled_dfs, days=44.0)

    # Run A (1x Fees)
    bt_run_a_1x = PortfolioBacktester(
        initial_equity=10.0,
        enable_capital_tiering=True,
        min_notional_guard=5.50,
        weekly_deposit_amount=0.0,
        taker_fee=0.00055,
        taker_slippage=0.00030,
        maker_fee=0.00020,
        maker_slippage=0.00000,
        fee_covered_be_pct=0.0010,
    )
    res_a_1x = bt_run_a_1x.run_backtest(signaled_dfs, days=44.0)

    # Run B (2x Fees)
    bt_run_b_2x = PortfolioBacktester(
        initial_equity=100.0,
        enable_capital_tiering=True,
        min_notional_guard=5.50,
        weekly_deposit_amount=25.0,
        weekly_deposit_interval_days=7.0,
        taker_fee=0.00110,
        taker_slippage=0.00060,
        maker_fee=0.00040,
        maker_slippage=0.00000,
        fee_covered_be_pct=0.0020,
    )
    res_b_2x = bt_run_b_2x.run_backtest(signaled_dfs, days=44.0)

    # Run B (1x Fees)
    bt_run_b_1x = PortfolioBacktester(
        initial_equity=100.0,
        enable_capital_tiering=True,
        min_notional_guard=5.50,
        weekly_deposit_amount=25.0,
        weekly_deposit_interval_days=7.0,
        taker_fee=0.00055,
        taker_slippage=0.00030,
        maker_fee=0.00020,
        maker_slippage=0.00000,
        fee_covered_be_pct=0.0010,
    )
    res_b_1x = bt_run_b_1x.run_backtest(signaled_dfs, days=44.0)

    # ─────────────────────────────────────────────────────────────
    # Main Comparison Table
    # ─────────────────────────────────────────────────────────────
    t_comp = Table(
        title="[bold green]Table 1: Step 9 Capital Scaling & Deposit Ledger Verification (44 Continuous Days)[/bold green]",
        border_style="green"
    )
    t_comp.add_column("Configuration", style="bold cyan")
    t_comp.add_column("Fee Friction", justify="center")
    t_comp.add_column("Initial", justify="right")
    t_comp.add_column("Deposited", justify="right")
    t_comp.add_column("Final Equity", justify="right", style="bold")
    t_comp.add_column("Pure PnL ($)", justify="right")
    t_comp.add_column("Pure ROI (%)", justify="right", style="bold")
    t_comp.add_column("Trades", justify="right")
    t_comp.add_column("TP1 / Full Win", justify="center")
    t_comp.add_column("PF", justify="right")
    t_comp.add_column("Max DD %", justify="right")
    t_comp.add_column("Tier Progression", justify="center", style="yellow")

    runs = [
        ("Run A ($10 Micro-Forward Test)", "2x Stress", res_a_2x),
        ("Run A ($10 Micro-Forward Test)", "1x Normal", res_a_1x),
        ("Run B ($100 + $25/wk Deposits)", "2x Stress", res_b_2x),
        ("Run B ($100 + $25/wk Deposits)", "1x Normal", res_b_1x),
    ]

    for name, fee_label, r in runs:
        init_eq = r["initial_equity"]
        tot_dep = r["total_deposited"]
        fin_eq = r["final_equity"]
        pure_pnl = r["pure_profit_usd"]
        pure_roi = r["pure_profit_pct"]
        trades = r["total_trades"]
        tp1_wr = r["win_rate_tp1"]
        full_wr = r["full_win_rate"]
        pf = r["profit_factor"]
        mdd = r["max_drawdown_pct"]

        # Determine starting and ending tier
        s_tier, _, _, _ = get_capital_tier_params(init_eq)
        e_tier, _, _, _ = get_capital_tier_params(fin_eq)
        tier_str = f"{s_tier} → {e_tier}" if s_tier != e_tier else s_tier

        pnl_color = "green" if pure_pnl >= 0 else "red"
        roi_color = "green" if pure_roi >= 0 else "red"
        fee_color = "magenta" if "2x" in fee_label else "cyan"

        t_comp.add_row(
            name,
            f"[{fee_color}]{fee_label}[/{fee_color}]",
            f"${init_eq:,.2f}",
            f"${tot_dep:,.2f}",
            f"${fin_eq:,.2f}",
            f"[{pnl_color}]${pure_pnl:+,.2f}[/{pnl_color}]",
            f"[{roi_color}]{pure_roi:+.2f}%[/{roi_color}]",
            str(trades),
            f"{tp1_wr:.1f}% / {full_wr:.1f}%",
            f"{pf:.2f}" if pf < 100 else "∞",
            f"{mdd:.2f}%",
            tier_str,
        )

    console.print("\n")
    console.print(t_comp)

    # Print Clean Markdown Table for Reports
    print("\n### Markdown Summary Table:")
    print("| Configuration | Fee Friction | Initial | Deposited | Final Equity | Pure PnL ($) | Pure ROI (%) | Trades | TP1 / Full Win | PF | Max DD % | Active Tiers |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, fee_label, r in runs:
        s_tier, _, _, _ = get_capital_tier_params(r["initial_equity"])
        e_tier, _, _, _ = get_capital_tier_params(r["final_equity"])
        t_str = f"{s_tier} -> {e_tier}" if s_tier != e_tier else s_tier
        pf_s = f"{r['profit_factor']:.2f}" if r['profit_factor'] < 100 else "inf"
        print(f"| {name} | {fee_label} | ${r['initial_equity']:,.2f} | ${r['total_deposited']:,.2f} | ${r['final_equity']:,.2f} | ${r['pure_profit_usd']:+,.2f} | {r['pure_profit_pct']:+.2f}% | {r['total_trades']} | {r['win_rate_tp1']:.1f}% / {r['full_win_rate']:.1f}% | {pf_s} | {r['max_drawdown_pct']:.2f}% | {t_str} |")

    # ─────────────────────────────────────────────────────────────
    # Mode Breakdown Table for Run A & Run B (under 2x stress fees)
    # ─────────────────────────────────────────────────────────────
    t_modes = Table(
        title="[bold yellow]Table 2: Regime Mode Performance Breakdown Under 2x Stress Fees[/bold yellow]",
        border_style="yellow"
    )
    t_modes.add_column("Run", style="bold cyan")
    t_modes.add_column("Regime Mode", style="yellow")
    t_modes.add_column("Trades", justify="right")
    t_modes.add_column("TP1 WR %", justify="right")
    t_modes.add_column("Full WR %", justify="right")
    t_modes.add_column("Net PnL ($)", justify="right")
    t_modes.add_column("Profit Factor", justify="right")
    t_modes.add_column("Exp (R)", justify="right")

    for run_name, res in [("Run A ($10)", res_a_2x), ("Run B ($100+$25/wk)", res_b_2x)]:
        for mode, mstats in res["regime_breakdown"].items():
            if mstats["trades"] == 0:
                continue
            pnl_c = "green" if mstats["net_pnl_usd"] >= 0 else "red"
            pf_val = mstats["profit_factor"]
            pf_str = f"{pf_val:.2f}" if pf_val < 100 else "∞"
            t_modes.add_row(
                run_name,
                mode,
                str(mstats["trades"]),
                f"{mstats['win_rate_tp1']:.1f}%",
                f"{mstats['full_win_rate']:.1f}%",
                f"[{pnl_c}]${mstats['net_pnl_usd']:+,.2f}[/{pnl_c}]",
                pf_str,
                f"{mstats['expectancy_r']:+.2f}R",
            )

    console.print("\n")
    console.print(t_modes)
    console.print("\n[bold green]✓ Capital scaling and deposit ledger verification completed successfully![/bold green]\n")


if __name__ == "__main__":
    run_capital_scaling_verification()
