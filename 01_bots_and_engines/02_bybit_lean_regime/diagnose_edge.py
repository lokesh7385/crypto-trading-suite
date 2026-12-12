"""Diagnostic verification script for Step 5 against local DuckDB market cache."""

from __future__ import annotations

from typing import Dict
import duckdb
import pandas as pd
from rich.console import Console

from src.backtester import PortfolioBacktester
from src.regime_core import calculate_regime_signals
from src.universe import EXCLUDED_MAJORS, TRADFI_EXCLUSIONS

console = Console()


def load_cached_universe(db_path: str = "data/market_cache.duckdb", days: int = 14) -> Dict[str, pd.DataFrame]:
    con = duckdb.connect(db_path, read_only=True)
    symbols = [r[0] for r in con.execute("SELECT DISTINCT symbol FROM market_data_15m ORDER BY symbol").fetchall()]
    clean_symbols = [s for s in symbols if s not in TRADFI_EXCLUSIONS and s not in EXCLUDED_MAJORS][:30]

    now_ms = con.execute("SELECT MAX(timestamp) FROM market_data_15m").fetchone()[0]
    start_ms = now_ms - (days * 86_400 * 1000)

    dfs = {}
    for s in clean_symbols:
        df = con.execute("""
            SELECT * FROM market_data_15m
            WHERE symbol = ? AND timestamp >= ? AND timestamp <= ?
            ORDER BY timestamp ASC
        """, [s, start_ms, now_ms]).fetchdf()
        if not df.empty:
            dfs[s] = df
    con.close()
    return dfs


def run_diagnostic() -> None:
    dfs = load_cached_universe(days=14)
    console.print(f"[bold cyan]Loaded {len(dfs)} cached symbols from DuckDB.[/bold cyan]")

    signaled_dfs = {}
    sig_counts: Dict[str, int] = {}
    total_signals = 0

    for s, df in dfs.items():
        sdf = calculate_regime_signals(df, profile_window=96, profile_bins=24, va_pct=0.70)
        signaled_dfs[s] = sdf
        counts = sdf["signal"].value_counts().to_dict()
        for k, v in counts.items():
            sig_counts[k] = sig_counts.get(k, 0) + v
            total_signals += v

    console.print(f"[bold green]Total Raw Signals: {total_signals}[/bold green]")
    for k, v in sig_counts.items():
        console.print(f"  {k}: {v}")

    # 2x Stress Fees (0.170% Taker / 0.040% Maker)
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
    res_2x = bt_2x.run_backtest(signaled_dfs, days=14)

    # 1x Normal Fees (0.085% Taker / 0.020% Maker)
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
    res_1x = bt_1x.run_backtest(signaled_dfs, days=14)

    console.print("\n[bold yellow]=== 2X STRESS-TEST FRICTION (0.170% TAKER / 0.040% MAKER) ===[/bold yellow]")
    console.print(f"Final Equity: ${res_2x['final_equity']:,.2f}")
    console.print(f"Net PnL: ${res_2x['net_profit_usd']:+,.2f} ({res_2x['net_profit_pct']:+.2f}%)")
    console.print(f"Total Trades: {res_2x['total_trades']} (Avg 3-Day: {res_2x['avg_trades_3d']:.1f})")
    console.print(f"Win Rate (TP1): {res_2x['win_rate_tp1']:.2f}% | Full Win (TP2): {res_2x['full_win_rate']:.2f}%")
    console.print(f"Profit Factor: {res_2x['profit_factor']:.2f}")
    console.print(f"Expectancy: {res_2x['expectancy_r']:+.3f} R (${res_2x['expectancy_usd']:+.2f})")
    console.print(f"Max Drawdown: {res_2x['max_drawdown_pct']:.2f}%")

    console.print("\n[bold cyan]Mode Breakdown (2x Fees):[/bold cyan]")
    for mode, stats in res_2x["regime_breakdown"].items():
        console.print(f"  {mode}: {stats['trades']} trades, WR {stats['win_rate_tp1']:.1f}%, Net ${stats['net_pnl_usd']:+,.2f}, PF {stats['profit_factor']:.2f}, Exp {stats['expectancy_r']:+.3f}R")

    console.print("\n[bold yellow]=== 1X NORMAL FRICTION (0.085% TAKER / 0.020% MAKER) ===[/bold yellow]")
    console.print(f"Final Equity: ${res_1x['final_equity']:,.2f}")
    console.print(f"Net PnL: ${res_1x['net_profit_usd']:+,.2f} ({res_1x['net_profit_pct']:+.2f}%)")
    console.print(f"Profit Factor: {res_1x['profit_factor']:.2f}")
    console.print(f"Expectancy: {res_1x['expectancy_r']:+.3f} R")


if __name__ == "__main__":
    run_diagnostic()
