from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pandas as pd

from supertrend_bot.strategy import StrategyParams, generate_signals
from supertrend_bot.backtest import BacktestConfig, backtest
from supertrend_bot.paper import PaperConfig, PaperTrader


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Normalize headers
    cols = {c.lower(): c for c in df.columns}
    # Require standard names
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    mapping = {}
    for r in required:
        if r in cols:
            mapping[cols[r]] = r
        else:
            # try exact existing
            if r in df.columns:
                mapping[r] = r
            else:
                raise ValueError(f"CSV is missing required column: {r}")
    df = df.rename(columns=mapping)
    # Set index to timestamp if present
    if "timestamp" in df.columns:
        try:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=False, errors="coerce")
            df = df.set_index("timestamp")
        except Exception:
            pass
    return df


def add_strategy_args(p: argparse.ArgumentParser):
    p.add_argument("--ema-length", type=int, default=200)
    p.add_argument("--st1-period", type=int, default=10)
    p.add_argument("--st1-mult", type=float, default=1.0)
    p.add_argument("--st2-period", type=int, default=11)
    p.add_argument("--st2-mult", type=float, default=2.0)
    p.add_argument("--st3-period", type=int, default=12)
    p.add_argument("--st3-mult", type=float, default=3.0)
    p.add_argument("--st4-period", type=int, default=20)
    p.add_argument("--st4-mult", type=float, default=5.0)


def params_from_args(args: argparse.Namespace) -> StrategyParams:
    return StrategyParams(
        emaLength=args.ema_length,
        stPeriod_fast1=args.st1_period,
        stMultiplier_fast1=args.st1_mult,
        stPeriod_fast2=args.st2_period,
        stMultiplier_fast2=args.st2_mult,
        stPeriod_fast3=args.st3_period,
        stMultiplier_fast3=args.st3_mult,
        stPeriod_lagging=args.st4_period,
        stMultiplier_lagging=args.st4_mult,
    )


def cmd_signals(args: argparse.Namespace) -> int:
    df = load_csv(args.csv)
    params = params_from_args(args)
    sig = generate_signals(df, params)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        sig.to_csv(args.out, index=True)
        print(f"Saved signals to {args.out}")
    else:
        # Print a compact tail with signals
        print(sig[["close", "ema200", "final_long_signal", "final_short_signal", "trade_state"]].tail(20))
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    df = load_csv(args.csv)
    params = params_from_args(args)
    sig = generate_signals(df, params)

    cfg = BacktestConfig(
        commission_bps=args.commission_bps,
        slippage_bps=args.slippage_bps,
        use_next_open=args.next_open,
    )
    res = backtest(sig, cfg)

    print("Summary:")
    for k, v in res.summary.items():
        print(f"- {k}: {v}")

    out = sig.copy()
    out["position"] = res.position
    out["strategy_return"] = res.returns
    out["equity"] = res.equity_curve

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out, index=True)
        print(f"Saved backtest with equity to {args.out}")
    else:
        print(out[["close", "final_long_signal", "final_short_signal", "position", "equity"]].tail(20))
    return 0


def cmd_paper(args: argparse.Namespace) -> int:
    params = params_from_args(args)
    cfg = PaperConfig(
        exchange=args.exchange,
        symbol=args.symbol,
        timeframe=args.timeframe,
        notional=args.notional,
        commission_bps=args.commission_bps,
        slippage_bps=args.slippage_bps,
        poll_seconds=args.poll_seconds,
        max_loops=args.max_loops,
    )
    trader = PaperTrader(cfg, params)
    summary = trader.run()
    print("Paper trading summary:")
    for k, v in summary.items():
        if k != "trades":
            print(f"- {k}: {v}")
    if args.out:
        trades_df = pd.DataFrame(summary["trades"]).set_index("timestamp") if summary.get("trades") else pd.DataFrame()
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        trades_df.to_csv(args.out)
        print(f"Saved trade log to {args.out}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Master Supertrend Strategy CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sig = sub.add_parser("signals", help="Generate signals from CSV")
    p_sig.add_argument("--csv", required=True, help="Path to CSV with timestamp, open, high, low, close, volume")
    p_sig.add_argument("--out", help="Optional path to save output CSV")
    add_strategy_args(p_sig)
    p_sig.set_defaults(func=cmd_signals)

    p_bt = sub.add_parser("backtest", help="Run backtest on CSV")
    p_bt.add_argument("--csv", required=True, help="Path to CSV with timestamp, open, high, low, close, volume")
    p_bt.add_argument("--out", help="Optional path to save output CSV with equity curve")
    p_bt.add_argument("--commission-bps", type=float, default=0.0)
    p_bt.add_argument("--slippage-bps", type=float, default=0.0)
    p_bt.add_argument("--next-open", action="store_true", help="Enter at next bar open instead of close")
    add_strategy_args(p_bt)
    p_bt.set_defaults(func=cmd_backtest)

    p_paper = sub.add_parser("paper", help="Run live paper trading using ccxt data")
    p_paper.add_argument("--exchange", required=True, help="ccxt exchange id, e.g., binance")
    p_paper.add_argument("--symbol", required=True, help="Trading symbol, e.g., BTC/USDT")
    p_paper.add_argument("--timeframe", default="1h", help="Candle timeframe, e.g., 1m, 5m, 1h")
    p_paper.add_argument("--notional", type=float, default=1000.0, help="Paper account starting equity in quote currency")
    p_paper.add_argument("--commission-bps", type=float, default=0.0)
    p_paper.add_argument("--slippage-bps", type=float, default=0.0)
    p_paper.add_argument("--poll-seconds", type=float, default=5.0)
    p_paper.add_argument("--max-loops", type=int, default=None, help="Stop after N polling loops (for testing)")
    p_paper.add_argument("--out", help="Optional path to save trade log CSV")
    add_strategy_args(p_paper)
    p_paper.set_defaults(func=cmd_paper)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
