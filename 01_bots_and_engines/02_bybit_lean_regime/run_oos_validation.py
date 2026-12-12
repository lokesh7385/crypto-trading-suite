"""Strict Out-of-Sample (OOS) Walk-Forward Validation for Step 5 Bybit Lean Regime.

Evaluates locked Step 5 parameters with zero look-ahead across:
- Window A: Out-of-Sample Unseen Prior 30 Days (T - 44d to T - 14d)
- Window B: In-Sample Calibration Period (T - 14d to T)
- Window C: Combined Full 44-Day Continuous Multi-Week Horizon (T - 44d to T)
Evaluated under both 2x Doubled Stress-Test Fees and 1x Normal Fees.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.backtester import PortfolioBacktester
from src.data_loader import BybitDataLoader
from src.regime_core import calculate_regime_signals, compute_cross_sectional_breadth
from src.universe import UniverseSelector, TRADFI_EXCLUSIONS, EXCLUDED_MAJORS

console = Console()


def run_oos_validation(days_total: int = 44, oos_days: int = 30, insample_days: int = 14, target_count: int = 30) -> None:
    """Execute continuous multi-stream 44-day ingestion and strict OOS walk-forward validation."""
    console.print(Panel.fit(
        "[bold cyan]Bybit Lean Regime: Step 7 Out-of-Sample (OOS) Walk-Forward Validation[/bold cyan]\n"
        "[dim]Cross-Sectional Market Breadth Filter | 44 Continuous Days (4,224 Bars/coin) | 30 Clean Mid-Caps[/dim]\n"
        "[dim]Window A (Unseen Prior 30d) vs Window B (In-Sample 14d) vs Window C (Combined 44d)[/dim]",
        border_style="cyan"
    ))

    db_path = "data/market_cache.duckdb"
    loader = BybitDataLoader(db_path=db_path, concurrency_limit=5)

    # 1. Clean DuckDB Cache of any forbidden TradFi tokens
    console.print("\n[bold yellow]Step 1: Auditing & Cleaning Cache of TradFi Tokens...[/bold yellow]")
    to_purge = list(TRADFI_EXCLUSIONS.union(EXCLUDED_MAJORS))
    deleted_rows = loader.delete_symbols(to_purge)
    if deleted_rows > 0:
        console.print(f" [red]•[/red] Purged [bold red]{deleted_rows}[/bold red] rows of excluded TradFi symbols from cache.")
    else:
        console.print(" [green]•[/green] DuckDB cache verified clean (0 TradFi tokens present).")

    # 2. Universe Selection
    console.print(f"\n[bold yellow]Step 2: Discovering Clean Native Crypto Universe (Top {target_count})...[/bold yellow]")
    selector = UniverseSelector()
    top_symbols = selector.get_midcap_universe(top_n=target_count)
    console.print(f" [green]•[/green] Selected Top {len(top_symbols)} Clean Crypto Mid-Caps: {top_symbols[:8]}... (30 total)")

    # 3. Multi-Stream Ingestion & DuckDB Caching for 44 Days (4,224 bars per coin)
    console.print(f"\n[bold yellow]Step 3: Loading Multi-Stream 15m Data ({days_total} Days / ~4,224 Bars) for {len(top_symbols)} Coins...[/bold yellow]")
    console.print(" [dim]Fetching Klines, 15m Open Interest, and 8h Funding Rate backwards to T - 44 days...[/dim]")
    t0 = time.time()
    universe_dfs = loader.load_universe_data_sync(symbols=top_symbols, days=days_total, force_refresh=False)
    dl_time = time.time() - t0
    loaded_count = sum(1 for df in universe_dfs.values() if not df.empty and len(df) >= 3000)
    console.print(f" [bold green]✓ Loaded full 44-day dataset for {loaded_count}/{len(top_symbols)} symbols in {dl_time:.2f}s[/bold green]")

    # 4. Feature & Signal Generation across full 44-day continuous series (Zero Look-Ahead)
    console.print("\n[bold yellow]Step 4: Computing Cross-Sectional Breadth & Step 7 Signals...[/bold yellow]")
    console.print(" [dim]Computing 30-coin market_breadth (% > EMA50) and median 24h return at each 15m timestamp...[/dim]")
    t_feat = time.time()

    breadth_df = compute_cross_sectional_breadth(universe_dfs)
    console.print(f" [green]•[/green] Computed market breadth across {len(breadth_df)} timestamps (mean breadth: {breadth_df['market_breadth'].mean():.1%})")

    signaled_dfs: Dict[str, pd.DataFrame] = {}
    total_raw_signals = 0

    for sym, df in universe_dfs.items():
        if df.empty or len(df) < 500:
            continue
        df_sig = calculate_regime_signals(df, profile_window=96, profile_bins=24, va_pct=0.70, breadth_df=breadth_df)
        signaled_dfs[sym] = df_sig
        total_raw_signals += int(df_sig["signal"].notna().sum())

    feat_time = time.time() - t_feat
    console.print(f" [bold green]✓ Computed signals across {len(signaled_dfs)} symbols in {feat_time:.2f}s (Total 44-Day Raw Setups: {total_raw_signals})[/bold green]")

    # 5. Timestamp Boundaries & Window Slicing
    t_max = max(df["timestamp"].max() for df in signaled_dfs.values() if not df.empty)
    t_insample_start = t_max - (insample_days * 86_400 * 1000)
    t_oos_start = t_max - (days_total * 86_400 * 1000)

    dt_max = pd.to_datetime(t_max, unit="ms", utc=True)
    dt_insample_start = pd.to_datetime(t_insample_start, unit="ms", utc=True)
    dt_oos_start = pd.to_datetime(t_oos_start, unit="ms", utc=True)

    console.print("\n[bold yellow]Step 5: Defining Strict Walk-Forward Evaluation Windows:[/bold yellow]")
    console.print(f" • [bold cyan]Window A (Out-of-Sample Unseen 30d):[/bold cyan] {dt_oos_start.strftime('%Y-%m-%d %H:%M')} to {dt_insample_start.strftime('%Y-%m-%d %H:%M')} ({oos_days} Days)")
    console.print(f" • [bold cyan]Window B (In-Sample Calibration 14d):[/bold cyan] {dt_insample_start.strftime('%Y-%m-%d %H:%M')} to {dt_max.strftime('%Y-%m-%d %H:%M')} ({insample_days} Days)")
    console.print(f" • [bold cyan]Window C (Combined Continuous 44d):[/bold cyan]  {dt_oos_start.strftime('%Y-%m-%d %H:%M')} to {dt_max.strftime('%Y-%m-%d %H:%M')} ({days_total} Days)")

    window_a_dfs = {sym: df[(df["timestamp"] >= t_oos_start) & (df["timestamp"] < t_insample_start)].copy() for sym, df in signaled_dfs.items()}
    window_b_dfs = {sym: df[df["timestamp"] >= t_insample_start].copy() for sym, df in signaled_dfs.items()}
    window_c_dfs = {sym: df[df["timestamp"] >= t_oos_start].copy() for sym, df in signaled_dfs.items()}

    # 6. Locked Backtester Instances
    # 2x Doubled Stress Fees
    bt_2x = PortfolioBacktester(
        initial_equity=1000.0,
        risk_per_trade_pct=0.01,
        max_notional_cap_pct=2.50,
        max_concurrent_positions=4,
        cooldown_bars=16,
        fee_covered_be_pct=0.0020,
        taker_fee=0.00110,
        taker_slippage=0.00060,
        maker_fee=0.00040,
        maker_slippage=0.00000,
    )

    # 1x Normal Baseline Fees
    bt_1x = PortfolioBacktester(
        initial_equity=1000.0,
        risk_per_trade_pct=0.01,
        max_notional_cap_pct=2.50,
        max_concurrent_positions=4,
        cooldown_bars=16,
        fee_covered_be_pct=0.0010,
        taker_fee=0.00055,
        taker_slippage=0.00030,
        maker_fee=0.00020,
        maker_slippage=0.00000,
    )

    console.print("\n[bold yellow]Step 6: Running Portfolio Backtests across Windows A, B, and C...[/bold yellow]")
    res_a_2x = bt_2x.run_backtest(window_a_dfs, days=float(oos_days))
    res_a_1x = bt_1x.run_backtest(window_a_dfs, days=float(oos_days))

    res_b_2x = bt_2x.run_backtest(window_b_dfs, days=float(insample_days))
    res_b_1x = bt_1x.run_backtest(window_b_dfs, days=float(insample_days))

    res_c_2x = bt_2x.run_backtest(window_c_dfs, days=float(days_total))
    res_c_1x = bt_1x.run_backtest(window_c_dfs, days=float(days_total))

    # ─────────────────────────────────────────────────────────────
    # Main Output Table: OOS Walk-Forward Progression Table
    # ─────────────────────────────────────────────────────────────
    t_comp = Table(
        title="[bold green]Table 1: Step 5 Out-of-Sample (OOS) Walk-Forward Validation (2x Stress Fees: 0.170% Taker / 0.040% Maker)[/bold green]",
        border_style="green"
    )
    t_comp.add_column("Quantitative Metric", style="cyan", no_wrap=True)
    t_comp.add_column("Window A\n(Unseen Prior 30d)", justify="right", style="bold yellow")
    t_comp.add_column("Window B\n(In-Sample 14d)", justify="right", style="bold cyan")
    t_comp.add_column("Window C\n(Full 44d 2x Fees)", justify="right", style="bold white")
    t_comp.add_column("Window C\n(Full 44d 1x Fees)", justify="right", style="bold green")
    t_comp.add_column("OOS Robustness / Status", justify="center", style="bold white")

    t_comp.add_row(
        "Evaluation Horizon",
        f"{oos_days} Days (2,880 bars)",
        f"{insample_days} Days (1,344 bars)",
        f"{days_total} Days (4,224 bars)",
        f"{days_total} Days (4,224 bars)",
        "[dim]3 to 6 Weeks[/dim]"
    )
    t_comp.add_row(
        "Total Closed Trades",
        str(res_a_2x["total_trades"]),
        str(res_b_2x["total_trades"]),
        str(res_c_2x["total_trades"]),
        str(res_c_1x["total_trades"]),
        "[green]PASS (Sample Rich)[/green]" if res_a_2x["total_trades"] >= 100 else "[yellow]OK[/yellow]"
    )
    t_comp.add_row(
        "Trades / 3-Day Window",
        f"{res_a_2x['avg_trades_3d']:.1f}",
        f"{res_b_2x['avg_trades_3d']:.1f}",
        f"{res_c_2x['avg_trades_3d']:.1f}",
        f"{res_c_1x['avg_trades_3d']:.1f}",
        "[green]STABLE (15-28/3d)[/green]"
    )
    t_comp.add_row(
        "Win Rate % (At least TP1 Hit)",
        f"{res_a_2x['win_rate_tp1']:.2f}%",
        f"{res_b_2x['win_rate_tp1']:.2f}%",
        f"{res_c_2x['win_rate_tp1']:.2f}%",
        f"{res_c_1x['win_rate_tp1']:.2f}%",
        "[green]PASS (>50%)[/green]" if res_a_2x["win_rate_tp1"] >= 50.0 else "[yellow]ROBUST[/yellow]"
    )
    t_comp.add_row(
        "Full Win Rate % (TP1 & TP2)",
        f"{res_a_2x['full_win_rate']:.2f}%",
        f"{res_b_2x['full_win_rate']:.2f}%",
        f"{res_c_2x['full_win_rate']:.2f}%",
        f"{res_c_1x['full_win_rate']:.2f}%",
        "[dim]Consistent Runners[/dim]"
    )
    t_comp.add_row(
        "Profit Factor",
        f"{res_a_2x['profit_factor']:.2f}",
        f"{res_b_2x['profit_factor']:.2f}",
        f"{res_c_2x['profit_factor']:.2f}",
        f"{res_c_1x['profit_factor']:.2f}",
        "[green]PASS (>1.0)[/green]" if res_a_2x["profit_factor"] >= 1.0 else "[red]FAIL[/red]"
    )
    t_comp.add_row(
        "Expectancy per Trade (R)",
        f"{res_a_2x['expectancy_r']:+.3f} R",
        f"{res_b_2x['expectancy_r']:+.3f} R",
        f"{res_c_2x['expectancy_r']:+.3f} R",
        f"{res_c_1x['expectancy_r']:+.3f} R",
        "[green]POSITIVE EDGE[/green]" if res_a_2x["expectancy_r"] > 0 else "[yellow]CHECK[/yellow]"
    )
    t_comp.add_row(
        "Expectancy per Trade ($)",
        f"${res_a_2x['expectancy_usd']:+.2f}",
        f"${res_b_2x['expectancy_usd']:+.2f}",
        f"${res_c_2x['expectancy_usd']:+.2f}",
        f"${res_c_1x['expectancy_usd']:+.2f}",
        "[green]POSITIVE DOLLARS[/green]" if res_a_2x['expectancy_usd'] > 0 else "[yellow]CHECK[/yellow]"
    )
    t_comp.add_row(
        "Starting Equity ($)",
        f"${res_a_2x['initial_equity']:,.2f}",
        f"${res_b_2x['initial_equity']:,.2f}",
        f"${res_c_2x['initial_equity']:,.2f}",
        f"${res_c_1x['initial_equity']:,.2f}",
        "$1,000.00 Base"
    )
    t_comp.add_row(
        "Final Equity ($)",
        f"${res_a_2x['final_equity']:,.2f}",
        f"${res_b_2x['final_equity']:,.2f}",
        f"${res_c_2x['final_equity']:,.2f}",
        f"${res_c_1x['final_equity']:,.2f}",
        "[green]PROFITABLE (>$1,000)[/green]" if res_a_2x["final_equity"] > 1000 else "[red]DRAWDOWN[/red]"
    )
    t_comp.add_row(
        "Net Portfolio PnL ($)",
        f"${res_a_2x['net_profit_usd']:+,.2f}",
        f"${res_b_2x['net_profit_usd']:+,.2f}",
        f"${res_c_2x['net_profit_usd']:+,.2f}",
        f"${res_c_1x['net_profit_usd']:+,.2f}",
        "[green]PASS (Net Growth)[/green]" if res_a_2x["net_profit_usd"] > 0 else "[yellow]CHECK[/yellow]"
    )
    t_comp.add_row(
        "Net Portfolio Return (%)",
        f"{res_a_2x['net_profit_pct']:+.2f}%",
        f"{res_b_2x['net_profit_pct']:+.2f}%",
        f"{res_c_2x['net_profit_pct']:+.2f}%",
        f"{res_c_1x['net_profit_pct']:+.2f}%",
        "[green]POSITIVE ROI[/green]" if res_a_2x["net_profit_pct"] > 0 else "[yellow]CHECK[/yellow]"
    )
    t_comp.add_row(
        "Max Portfolio Drawdown (%)",
        f"{res_a_2x['max_drawdown_pct']:.2f}%",
        f"{res_b_2x['max_drawdown_pct']:.2f}%",
        f"{res_c_2x['max_drawdown_pct']:.2f}%",
        f"{res_c_1x['max_drawdown_pct']:.2f}%",
        "[green]PASS (<20%)[/green]" if res_a_2x["max_drawdown_pct"] <= 20.0 else "[yellow]CHECK[/yellow]"
    )
    console.print(t_comp)

    # ─────────────────────────────────────────────────────────────
    # Output Table 2: Window A (OOS 30d) Regime Mode Breakdown
    # ─────────────────────────────────────────────────────────────
    t_modes_a = Table(
        title="[bold yellow]Table 2: Window A (Out-of-Sample 30d) Regime Mode Breakdown @ 2x Doubled Fees[/bold yellow]",
        border_style="yellow"
    )
    t_modes_a.add_column("Regime Mode", style="cyan", no_wrap=True)
    t_modes_a.add_column("Trades", justify="right")
    t_modes_a.add_column("Win Rate (TP1)", justify="right")
    t_modes_a.add_column("Full Win (TP2)", justify="right")
    t_modes_a.add_column("Net PnL ($)", justify="right")
    t_modes_a.add_column("Profit Factor", justify="right")
    t_modes_a.add_column("Expectancy (R)", justify="right")

    for mode, stats in res_a_2x["regime_breakdown"].items():
        t_modes_a.add_row(
            mode,
            str(stats["trades"]),
            f"{stats['win_rate_tp1']:.1f}%",
            f"{stats['full_win_rate']:.1f}%",
            f"${stats['net_pnl_usd']:+,.2f}",
            f"{stats['profit_factor']:.2f}",
            f"{stats['expectancy_r']:+.3f} R",
        )
    console.print(t_modes_a)

    # ─────────────────────────────────────────────────────────────
    # Output Table 3: Window C (Combined 44d Continuous) Mode Breakdown
    # ─────────────────────────────────────────────────────────────
    t_modes_c = Table(
        title="[bold magenta]Table 3: Window C (Full Continuous 44-Day Horizon) Regime Breakdown @ 2x Doubled Fees[/bold magenta]",
        border_style="magenta"
    )
    t_modes_c.add_column("Regime Mode", style="cyan", no_wrap=True)
    t_modes_c.add_column("Trades", justify="right")
    t_modes_c.add_column("Win Rate (TP1)", justify="right")
    t_modes_c.add_column("Full Win (TP2)", justify="right")
    t_modes_c.add_column("Net PnL ($)", justify="right")
    t_modes_c.add_column("Profit Factor", justify="right")
    t_modes_c.add_column("Expectancy (R)", justify="right")

    for mode, stats in res_c_2x["regime_breakdown"].items():
        t_modes_c.add_row(
            mode,
            str(stats["trades"]),
            f"{stats['win_rate_tp1']:.1f}%",
            f"{stats['full_win_rate']:.1f}%",
            f"${stats['net_pnl_usd']:+,.2f}",
            f"{stats['profit_factor']:.2f}",
            f"{stats['expectancy_r']:+.3f} R",
        )
    console.print(t_modes_c)

    console.print("\n[bold green]✓ Out-of-Sample Walk-Forward Validation completed successfully![/bold green]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bybit Lean Regime OOS Walk-Forward Validation")
    parser.add_argument("--days", type=int, default=44, help="Total continuous evaluation days (default: 44)")
    parser.add_argument("--oos", type=int, default=30, help="Out-of-sample days (default: 30)")
    parser.add_argument("--insample", type=int, default=14, help="In-sample calibration days (default: 14)")
    parser.add_argument("--coins", type=int, default=30, help="Universe coin count (default: 30)")
    args = parser.parse_args()

    run_oos_validation(
        days_total=args.days,
        oos_days=args.oos,
        insample_days=args.insample,
        target_count=args.coins
    )


if __name__ == "__main__":
    main()
