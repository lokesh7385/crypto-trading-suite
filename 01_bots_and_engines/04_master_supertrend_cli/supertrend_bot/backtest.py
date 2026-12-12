from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class BacktestConfig:
    commission_bps: float = 0.0  # per side
    slippage_bps: float = 0.0    # applied on entry and exit
    use_next_open: bool = False  # if True, enter at next bar open; else bar close


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    returns: pd.Series
    position: pd.Series
    summary: dict


def build_position(signals: pd.DataFrame) -> pd.Series:
    pos = []
    current = 0
    for i in range(len(signals)):
        if signals["final_long_signal"].iat[i]:
            current = 1
        elif signals["final_short_signal"].iat[i]:
            current = -1
        pos.append(current)
    return pd.Series(pos, index=signals.index, dtype=int)


def compute_costs(position: pd.Series, commission_bps: float, slippage_bps: float) -> pd.Series:
    # cost as fraction of equity, applied on change days
    cost = pd.Series(0.0, index=position.index)
    prev = position.shift(1).fillna(0)
    changed = position != prev
    # Number of sides traded: 1 for enter/exit, 2 for flip
    sides = (changed.astype(int) * (1 + (position != 0) & (prev != 0))).astype(int)
    total_bps = commission_bps + slippage_bps
    cost.loc[changed] = - (total_bps / 10000.0) * sides.loc[changed]
    return cost


def summarize_equity(equity: pd.Series, returns: pd.Series, position: pd.Series) -> dict:
    total_return = equity.iloc[-1] - 1.0
    # Max drawdown
    roll_max = equity.cummax()
    drawdown = (equity / roll_max) - 1.0
    max_dd = drawdown.min()

    # Sharpe (non-annualized, simple)
    ret_mean = returns.mean()
    ret_std = returns.std(ddof=0)
    sharpe = ret_mean / ret_std if ret_std > 0 else np.nan

    trades = int((position != position.shift(1)).sum())

    return {
        "total_return": float(total_return),
        "max_drawdown": float(max_dd),
        "sharpe": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "num_trades": trades,
    }


def backtest(df: pd.DataFrame, config: BacktestConfig) -> BacktestResult:
    if not {"close", "open", "final_long_signal", "final_short_signal"}.issubset(df.columns):
        raise ValueError("Input DataFrame must contain close, open, final_long_signal, final_short_signal")

    position = build_position(df)

    if config.use_next_open:
        # Enter/exit at next bar's open; earn next open-to-open return using today's position
        next_open = df["open"].shift(-1)
        raw_ret = (next_open / df["open"] - 1.0).fillna(0.0) * position
    else:
        # Execute on close; earn next close-to-close return using today's position
        next_close = df["close"].shift(-1)
        raw_ret = (next_close / df["close"] - 1.0).fillna(0.0) * position

    costs = compute_costs(position, config.commission_bps, config.slippage_bps)

    strat_ret = raw_ret + costs
    equity = (1.0 + strat_ret).cumprod()

    summary = summarize_equity(equity, strat_ret, position)

    return BacktestResult(
        equity_curve=equity,
        returns=strat_ret,
        position=position,
        summary=summary,
    )
