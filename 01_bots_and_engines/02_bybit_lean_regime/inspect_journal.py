"""CLI Trade Journal & Performance Inspector for Bybit Lean Regime.

Queries data/live_journal.duckdb to display real-time terminal reports of:
- Account State (Equity, Deposited Capital, Pure Trading PnL, Capital Tier)
- Weekly Capital Deposit History
- Active Open Positions
- Closed Trade History
- Summary Win Rate & Expectancy Metrics
- Active Symbol Cooldowns

Runs completely independently without locking or interrupting the active live bot.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import duckdb
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()
DEFAULT_DB_PATH = "data/live_journal.duckdb"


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


def handle_deposit(db_path: str, mode: str, amount: float) -> None:
    """Record weekly capital deposit in DuckDB journal, updating equity and deposited_capital."""
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    with duckdb.connect(db_path) as con:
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
        """)
        try:
            con.execute("ALTER TABLE account_state ADD COLUMN deposited_capital DOUBLE DEFAULT 0.0;")
        except Exception:
            pass

        target_mode = "paper" if mode == "all" else mode
        res = con.execute("SELECT equity, deposited_capital FROM account_state WHERE mode = ?", (target_mode,)).fetchone()
        cur_eq = float(res[0]) if res else 10.0
        cur_dep = float(res[1]) if res and res[1] is not None else cur_eq
        new_eq = cur_eq + float(amount)
        new_dep = cur_dep + float(amount)
        dep_id = str(uuid.uuid4())[:8]

        con.execute(
            "INSERT INTO capital_deposits VALUES (?, ?, ?, ?, now())",
            (dep_id, target_mode, float(amount), new_eq),
        )
        con.execute("""
            INSERT INTO account_state (mode, equity, realized_pnl, deposited_capital, updated_at)
            VALUES (?, ?, 0.0, ?, now())
            ON CONFLICT (mode) DO UPDATE SET
                equity = EXCLUDED.equity,
                deposited_capital = EXCLUDED.deposited_capital,
                updated_at = EXCLUDED.updated_at
        """, (target_mode, new_eq, new_dep))

        tier_name, max_pos, risk_pct, max_lev = get_capital_tier_params(new_eq)

    console.print(Panel(
        f"[bold green]✓ Capital Deposit Logged Successfully[/bold green]\n"
        f"Mode: [cyan]{target_mode.upper()}[/cyan] | Deposit ID: [dim]{dep_id}[/dim]\n"
        f"Amount Deposited: [bold green]+${amount:,.2f}[/bold green]\n"
        f"Total Deposited: [cyan]${new_dep:,.2f}[/cyan] | New Equity: [bold cyan]${new_eq:,.2f}[/bold cyan]\n"
        f"Active Capital Tier: [bold yellow]{tier_name}[/bold yellow] ({max_pos} slots, {risk_pct*100:.1f}% risk, {max_lev}x leverage)",
        title="[bold green]Weekly Capital Deposit Ledger[/bold green]",
        border_style="green",
    ))


def inspect_journal(db_path: str = DEFAULT_DB_PATH, limit: int = 20, mode_filter: str = "all") -> None:
    """Read journal database and print Rich terminal summary."""
    if not os.path.exists(db_path):
        console.print(Panel(
            f"[bold yellow]No trade journal found at [cyan]{db_path}[/cyan].[/bold yellow]\n"
            f"[dim]Run live_executor.py to start trading and populate the journal.[/dim]",
            title="[bold cyan]Bybit Lean Regime: Journal Inspector[/bold cyan]",
            border_style="yellow",
        ))
        return

    try:
        # Use short-lived connection with read_only=True
        with duckdb.connect(db_path, read_only=True) as con:
            # Check for deposited_capital column
            cols = [r[1] for r in con.execute("PRAGMA table_info('account_state')").fetchall()]
            has_dep = "deposited_capital" in cols

            # 1. Account State
            if has_dep:
                acc_query = "SELECT mode, equity, realized_pnl, deposited_capital, updated_at FROM account_state"
            else:
                acc_query = "SELECT mode, equity, realized_pnl, equity as deposited_capital, updated_at FROM account_state"

            if mode_filter != "all":
                acc_query += f" WHERE mode = '{mode_filter}'"
            acc_query += " ORDER BY mode"
            account_rows = con.execute(acc_query).fetchall()

            # 2. Capital Deposits
            has_deposits_tbl = con.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_name = 'capital_deposits'"
            ).fetchone()[0] > 0

            deposits_rows = []
            if has_deposits_tbl:
                dep_q = "SELECT deposit_id, mode, amount_usd, equity_after, timestamp FROM capital_deposits"
                if mode_filter != "all":
                    dep_q += f" WHERE mode = '{mode_filter}'"
                dep_q += " ORDER BY timestamp DESC LIMIT 10"
                deposits_rows = con.execute(dep_q).fetchall()

            # 3. Active Positions
            pos_query = """
                SELECT symbol, mode, side, entry_price, sl_price, tp1_price, tp2_price,
                       initial_qty, remaining_qty, tp1_hit, entry_time, breadth_at_entry
                FROM active_positions
            """
            if mode_filter != "all":
                pos_query += f" WHERE mode = '{mode_filter}'"
            pos_query += " ORDER BY entry_time DESC"
            pos_rows = con.execute(pos_query).fetchall()

            # 4. Closed Trades
            trade_query = """
                SELECT trade_id, symbol, regime_mode, side, entry_price, exit_price,
                       tp1_hit, tp2_hit, pnl_usd, pnl_r, fees_paid, entry_time, exit_time, breadth_at_entry
                FROM closed_trades
            """
            trade_rows = con.execute(trade_query + " ORDER BY exit_time DESC LIMIT ?", (limit,)).fetchall()

            # 5. Aggregate Metrics (All closed trades)
            all_trades = con.execute(
                "SELECT pnl_usd, pnl_r, fees_paid FROM closed_trades ORDER BY exit_time"
            ).fetchall()

            # 6. Symbol Cooldowns
            now_ms = int(time.time() * 1000)
            cooldown_rows = con.execute(
                "SELECT symbol, cooldown_until_ms FROM symbol_cooldowns WHERE cooldown_until_ms > ? ORDER BY cooldown_until_ms",
                (now_ms,),
            ).fetchall()

    except Exception as e:
        console.print(f"[bold red]Failed to read journal from {db_path}: {e}[/bold red]")
        return

    # Header Panel
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    console.print(Panel.fit(
        f"[bold cyan]BYBIT LEAN REGIME: TRADE JOURNAL INSPECTOR[/bold cyan]\n"
        f"[dim]Database: {db_path} | Inspected at: {now_str} | Mode: {mode_filter.upper()}[/dim]",
        border_style="cyan",
    ))

    # --- 1. Account State Table ---
    acc_table = Table(title="[bold]Portfolio Account State & Capital Tiers[/bold]", expand=True, border_style="dim")
    acc_table.add_column("Mode", style="bold cyan")
    acc_table.add_column("Current Equity", justify="right")
    acc_table.add_column("Total Deposited", justify="right")
    acc_table.add_column("Pure Trading PnL ($ / %)", justify="right")
    acc_table.add_column("Capital Tier", justify="center")
    acc_table.add_column("Max Slots / Risk", justify="center")
    acc_table.add_column("Last Updated (UTC)", justify="center")

    if not account_rows:
        acc_table.add_row("[dim]No account state recorded[/dim]", "-", "-", "-", "-", "-", "-")
    else:
        for r in account_rows:
            mode_name, eq, r_pnl = r[0], float(r[1]), float(r[2])
            dep_cap = float(r[3]) if r[3] is not None and float(r[3]) > 0 else eq
            up_at = r[4]

            pure_pnl_usd = eq - dep_cap
            pure_pnl_pct = (pure_pnl_usd / dep_cap * 100.0) if dep_cap > 0 else 0.0

            pnl_style = "green" if pure_pnl_usd >= 0 else "red"
            tier_name, max_pos, risk_pct, max_lev = get_capital_tier_params(eq)
            up_str = str(up_at).split(".")[0] if up_at else "-"

            acc_table.add_row(
                f"[bold]{mode_name.upper()}[/bold]",
                f"[cyan]${eq:,.2f}[/cyan]",
                f"${dep_cap:,.2f}",
                f"[{pnl_style}]${pure_pnl_usd:+,.2f} ({pure_pnl_pct:+.2f}%)[/{pnl_style}]",
                f"[bold yellow]{tier_name}[/bold yellow]",
                f"{max_pos} slots | {risk_pct*100:.1f}% ({max_lev}x)",
                up_str,
            )
    console.print(acc_table)

    # --- 2. Capital Deposits Table (if any) ---
    if deposits_rows:
        dep_table = Table(title="[bold]Recent Capital Deposits (Weekly Ledger)[/bold]", expand=True, border_style="green")
        dep_table.add_column("Deposit ID", style="dim")
        dep_table.add_column("Mode", style="cyan")
        dep_table.add_column("Amount Deposited", justify="right", style="bold green")
        dep_table.add_column("Equity After Deposit", justify="right", style="cyan")
        dep_table.add_column("Timestamp (UTC)", justify="center")

        for d in deposits_rows:
            d_id, d_mode, d_amt, d_eq_after, d_ts = d
            ts_str = str(d_ts).split(".")[0] if d_ts else "-"
            dep_table.add_row(
                str(d_id),
                str(d_mode).upper(),
                f"+${float(d_amt):,.2f}",
                f"${float(d_eq_after):,.2f}",
                ts_str,
            )
        console.print(dep_table)

    # --- 3. Active Positions Table ---
    pos_table = Table(title="[bold]Active Open Positions[/bold]", expand=True, border_style="blue")
    pos_table.add_column("Symbol", style="bold cyan")
    pos_table.add_column("Mode", style="yellow")
    pos_table.add_column("Side")
    pos_table.add_column("Entry Price", justify="right")
    pos_table.add_column("Stop-Loss", justify="right")
    pos_table.add_column("TP1 / TP2", justify="right")
    pos_table.add_column("Remaining / Initial", justify="right")
    pos_table.add_column("TP1 Status", justify="center")
    pos_table.add_column("Breadth @ Entry", justify="right")
    pos_table.add_column("Duration", justify="center")

    if not pos_rows:
        pos_table.add_row("[dim]No active positions in journal[/dim]", "-", "-", "-", "-", "-", "-", "-", "-", "-")
    else:
        for r in pos_rows:
            sym, mode_str, side, entry_p, sl_p, tp1_p, tp2_p, init_q, rem_q, tp1_hit, e_time, b_entry = r
            side_style = "green" if side == "Buy" else "red"
            tp1_status = "[cyan]FILLED (BE)[/cyan]" if tp1_hit else "[dim]PENDING[/dim]"
            b_str = f"{float(b_entry) * 100:.0f}%" if b_entry is not None else "50%"

            elapsed_sec = int(time.time() - float(e_time)) if e_time else 0
            mins, secs = divmod(elapsed_sec, 60)
            hrs, mins = divmod(mins, 60)
            dur_str = f"{hrs}h {mins:02d}m" if hrs > 0 else f"{mins}m {secs:02d}s"

            pos_table.add_row(
                f"[bold]{sym}[/bold]",
                str(mode_str),
                f"[{side_style}]{side}[/{side_style}]",
                f"${float(entry_p):.4f}",
                f"${float(sl_p):.4f}",
                f"${float(tp1_p):.4f} / ${float(tp2_p):.4f}",
                f"{float(rem_q):,.1f} / {float(init_q):,.1f}",
                tp1_status,
                b_str,
                dur_str,
            )
    console.print(pos_table)

    # --- 4. Summary Performance Metrics ---
    if all_trades:
        total_n = len(all_trades)
        wins = [t for t in all_trades if float(t[0]) > 0]
        losses = [t for t in all_trades if float(t[0]) <= 0]
        win_rate = (len(wins) / total_n) * 100.0 if total_n > 0 else 0.0

        gross_profit = sum(float(t[0]) for t in wins)
        gross_loss = abs(sum(float(t[0]) for t in losses))
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

        tot_pnl = sum(float(t[0]) for t in all_trades)
        tot_fees = sum(float(t[2]) for t in all_trades)
        avg_pnl = tot_pnl / total_n if total_n > 0 else 0.0
        avg_r = sum(float(t[1]) for t in all_trades) / total_n if total_n > 0 else 0.0

        metrics_grid = Table.grid(expand=True)
        for _ in range(6):
            metrics_grid.add_column(justify="center")

        pnl_c = "green" if tot_pnl >= 0 else "red"
        pf_c = "green" if profit_factor >= 1.5 else ("yellow" if profit_factor >= 1.0 else "red")
        wr_c = "green" if win_rate >= 50.0 else "yellow"

        metrics_grid.add_row(
            f"[bold]Total Trades[/bold]\n[cyan]{total_n}[/cyan]",
            f"[bold]Win Rate[/bold]\n[{wr_c}]{win_rate:.1f}% ({len(wins)}W / {len(losses)}L)[/{wr_c}]",
            f"[bold]Profit Factor[/bold]\n[{pf_c}]{profit_factor:.2f}[/{pf_c}]",
            f"[bold]Net Realized PnL[/bold]\n[{pnl_c}]${tot_pnl:+,.2f}[/{pnl_c}]",
            f"[bold]Total Fees (2x)[/bold]\n[red]${tot_fees:,.2f}[/red]",
            f"[bold]Expectancy (Avg R)[/bold]\n[{pnl_c}]{avg_r:+.2f}R (${avg_pnl:+.2f})[/{pnl_c}]",
        )
        console.print(Panel(metrics_grid, title="[bold]Cumulative Performance Metrics[/bold]", border_style="dim"))

    # --- 5. Closed Trades History Table ---
    trade_table = Table(title=f"[bold]Recent Closed Trades (Last {min(limit, len(trade_rows))})[/bold]", expand=True, border_style="dim")
    trade_table.add_column("Trade ID", style="dim")
    trade_table.add_column("Symbol", style="bold cyan")
    trade_table.add_column("Regime Mode", style="yellow")
    trade_table.add_column("Side")
    trade_table.add_column("Entry", justify="right")
    trade_table.add_column("Exit", justify="right")
    trade_table.add_column("TP1 / TP2", justify="center")
    trade_table.add_column("Net PnL ($)", justify="right")
    trade_table.add_column("PnL (R)", justify="right")
    trade_table.add_column("Fees Paid", justify="right")
    trade_table.add_column("Breadth", justify="right")
    trade_table.add_column("Exit Time (UTC)", justify="center")

    if not trade_rows:
        trade_table.add_row("[dim]No closed trades recorded yet[/dim]", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-")
    else:
        for t in trade_rows:
            tid, sym, r_mode, side, entry_p, exit_p, tp1_hit, tp2_hit, pnl_usd, pnl_r, fees, e_time, x_time, b_entry = t
            side_style = "green" if side == "Buy" else "red"
            pnl_style = "green" if float(pnl_usd) >= 0 else "red"
            tp_str = f"{'✓' if tp1_hit else '✗'} / {'✓' if tp2_hit else '✗'}"
            x_time_str = str(x_time).split(".")[0] if x_time else "-"
            b_str = f"{float(b_entry) * 100:.0f}%" if b_entry is not None else "50%"

            trade_table.add_row(
                str(tid),
                f"[bold]{sym}[/bold]",
                str(r_mode),
                f"[{side_style}]{side}[/{side_style}]",
                f"${float(entry_p):.4f}",
                f"${float(exit_p):.4f}",
                tp_str,
                f"[{pnl_style}]${float(pnl_usd):+,.2f}[/{pnl_style}]",
                f"[{pnl_style}]{float(pnl_r):+.2f}R[/{pnl_style}]",
                f"${float(fees):.2f}",
                b_str,
                x_time_str,
            )
    console.print(trade_table)

    # --- 6. Active Symbol Cooldowns ---
    if cooldown_rows:
        cd_table = Table(title="[bold]Active Symbol Cooldowns (16 Bars / 4h Post-Exit)[/bold]", expand=True, border_style="dim")
        cd_table.add_column("Symbol", style="bold cyan")
        cd_table.add_column("Cooldown Until (UTC)", justify="center")
        cd_table.add_column("Time Remaining", justify="right", style="yellow")

        for sym, cd_ms in cooldown_rows:
            rem_sec = max(0, int((cd_ms - now_ms) / 1000))
            rem_min = rem_sec // 60
            cd_dt = datetime.fromtimestamp(cd_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            cd_table.add_row(sym, cd_dt, f"{rem_min} minutes")
        console.print(cd_table)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bybit Lean Regime CLI Trade Journal Inspector")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help=f"Path to DuckDB journal (default: {DEFAULT_DB_PATH})")
    parser.add_argument("--limit", type=int, default=20, help="Max closed trades to display (default: 20)")
    parser.add_argument("--mode", choices=["paper", "bybit-demo", "bybit-live", "all"], default="all", help="Filter by mode (default: all)")
    parser.add_argument("--deposit", type=float, default=None, help="Record capital deposit in USD (e.g. 25.0)")

    args = parser.parse_args()

    if args.deposit is not None and args.deposit > 0:
        handle_deposit(db_path=args.db, mode=args.mode, amount=args.deposit)

    inspect_journal(db_path=args.db, limit=args.limit, mode_filter=args.mode)


if __name__ == "__main__":
    main()
