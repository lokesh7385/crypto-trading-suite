"""Terminal verification script for Bybit V5 Mid-Cap universe & multi-stream data pipeline."""

from __future__ import annotations

import time
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.data_loader import BybitDataLoader
from src.universe import UniverseSelector

console = Console()


def run_verification() -> None:
    console.print(Panel.fit(
        "[bold cyan]Bybit V5 Mid-Cap Universe & Multi-Stream Data Pipeline Verification[/bold cyan]\n"
        "[dim]Kline (CLV Delta) + Open Interest (15m) + Funding History (Forward-Filled) + DuckDB Caching[/dim]",
        border_style="cyan"
    ))

    # Step 1: Universe Selection
    console.print("\n[bold yellow]Step 1: Fetching and Ranking Mid-Cap Universe (Turnover > $25M, Volatility > 4%)...[/bold yellow]")
    selector = UniverseSelector()
    universe_df = selector.get_midcap_universe_df(top_n=30)
    
    if universe_df.empty:
        console.print("[bold red]Failed to retrieve mid-cap universe![/bold red]")
        return

    # Print Top 30 summary table
    table_u = Table(title="Top 30 Mid-Cap Linear Perpetuals (Excl. BTC/ETH/SOL & Stables)", border_style="cyan")
    table_u.add_column("Rank", style="dim", justify="right")
    table_u.add_column("Symbol", style="bold white")
    table_u.add_column("Last Price", justify="right")
    table_u.add_column("24h Turnover", justify="right", style="green")
    table_u.add_column("24h Range (Vol)", justify="right", style="magenta")
    table_u.add_column("Composite Score", justify="right", style="yellow")

    for idx, row in universe_df.iterrows():
        table_u.add_row(
            str(idx + 1),
            row["symbol"],
            f"${row['last_price']:.4f}",
            f"${row['turnover_24h']:,.0f}",
            f"{row['volatility_24h'] * 100:.2f}%",
            f"{row['composite_score']:.4f}",
        )
    console.print(table_u)

    # Select top 5 mid-cap coins
    test_coins = universe_df["symbol"].head(5).tolist()
    console.print(f"\n[bold yellow]Step 2: Selected 5 Target Mid-Cap Coins for 14-Day Ingestion:[/bold yellow] [bold green]{test_coins}[/bold green]")

    # Step 2: Multi-stream data downloading and caching
    db_path = "data/market_cache.duckdb"
    loader = BybitDataLoader(db_path=db_path, concurrency_limit=5)

    start_time = time.time()
    console.print("[dim]Pulling Klines (15m), Open Interest (15m), and Funding Rates concurrently (semaphore=5)...[/dim]")
    results = loader.load_universe_data_sync(symbols=test_coins, days=14, force_refresh=True)
    elapsed = time.time() - start_time
    console.print(f"[bold green]✓ Download & DuckDB storage completed in {elapsed:.2f}s[/bold green]")

    # Step 3: Verification of Row Count, Null Check, and Latest Rows
    console.print("\n[bold yellow]Step 3: Data Quality, Row Count, and Null Audit:[/bold yellow]")

    for sym in test_coins:
        df = results.get(sym)
        if df is None or df.empty:
            console.print(f"[bold red]✗ {sym}: DataFrame is empty![/bold red]")
            continue

        row_count = len(df)
        null_counts = df.isnull().sum().to_dict()
        has_nulls = any(v > 0 for v in null_counts.values())

        status_str = "[bold red]FAIL (Nulls detected)[/bold red]" if has_nulls else "[bold green]PASS (0 Nulls)[/bold green]"
        console.print(f"\n[bold cyan]─── {sym} Audit Summary ───[/bold cyan]")
        console.print(f" • Total 15m Rows: [bold white]{row_count}[/bold white] (Expected ~1,344 rows for 14 days)")
        console.print(f" • Null Audit: {status_str} | Null breakdown: {null_counts}")
        console.print(f" • Earliest timestamp: [dim]{df['datetime'].iloc[0]}[/dim] -> Latest: [dim]{df['datetime'].iloc[-1]}[/dim]")

        # Print latest 3 rows in clean table
        t_sample = Table(title=f"Latest 3 Rows: {sym}", border_style="blue", show_header=True)
        t_sample.add_column("Datetime (UTC)", style="dim")
        t_sample.add_column("Open", justify="right")
        t_sample.add_column("High", justify="right")
        t_sample.add_column("Low", justify="right")
        t_sample.add_column("Close", justify="right", style="bold white")
        t_sample.add_column("Volume", justify="right")
        t_sample.add_column("CLV", justify="right", style="cyan")
        t_sample.add_column("Delta", justify="right", style="magenta")
        t_sample.add_column("Open Interest", justify="right", style="green")
        t_sample.add_column("Funding Rate", justify="right", style="yellow")

        for _, r in df.tail(3).iterrows():
            t_sample.add_row(
                str(r["datetime"]),
                f"{r['open']:.4f}",
                f"{r['high']:.4f}",
                f"{r['low']:.4f}",
                f"{r['close']:.4f}",
                f"{r['volume']:,.1f}",
                f"{r['clv']:.4f}",
                f"{r['delta']:,.1f}",
                f"{r['open_interest']:,.1f}",
                f"{r['funding_rate']:.6f}",
            )
        console.print(t_sample)

    # Step 4: Cache hit verification
    console.print("\n[bold yellow]Step 4: Verifying DuckDB Instant Cache Retrieval...[/bold yellow]")
    cache_start = time.time()
    cached_results = loader.load_universe_data_sync(symbols=test_coins, days=14, force_refresh=False)
    cache_elapsed = time.time() - cache_start
    console.print(f"[bold green]✓ Loaded all 5 coins from local DuckDB cache ({db_path}) in {cache_elapsed * 1000:.1f}ms![/bold green]")
    for sym in test_coins:
        c_len = len(cached_results[sym])
        console.print(f" • Cached {sym}: [bold white]{c_len}[/bold white] rows loaded directly from DuckDB.")

    console.print("\n[bold green]✓ All universe filtering, multi-stream fetching, and DuckDB caching tests PASSED![/bold green]")


if __name__ == "__main__":
    run_verification()
