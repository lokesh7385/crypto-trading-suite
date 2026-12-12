from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import pandas as pd

from .indicators import ema, supertrend


@dataclass
class StrategyParams:
    emaLength: int = 200
    stPeriod_fast1: int = 10
    stMultiplier_fast1: float = 1.0
    stPeriod_fast2: int = 11
    stMultiplier_fast2: float = 2.0
    stPeriod_fast3: int = 12
    stMultiplier_fast3: float = 3.0
    stPeriod_lagging: int = 20
    stMultiplier_lagging: float = 5.0


def generate_signals(df: pd.DataFrame, params: StrategyParams) -> pd.DataFrame:
    required_cols = {"open", "high", "low", "close"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy()
    out["ema200"] = ema(out["close"], params.emaLength)

    st1, dir1 = supertrend(out["high"], out["low"], out["close"], params.stMultiplier_fast1, params.stPeriod_fast1)
    st2, dir2 = supertrend(out["high"], out["low"], out["close"], params.stMultiplier_fast2, params.stPeriod_fast2)
    st3, dir3 = supertrend(out["high"], out["low"], out["close"], params.stMultiplier_fast3, params.stPeriod_fast3)
    st4, dir4 = supertrend(out["high"], out["low"], out["close"], params.stMultiplier_lagging, params.stPeriod_lagging)

    out["st1"] = st1
    out["st2"] = st2
    out["st3"] = st3
    out["st4"] = st4

    out["dir1"] = dir1
    out["dir2"] = dir2
    out["dir3"] = dir3
    out["dir4"] = dir4

    trade_state = 0  # 1=long, -1=short, 0=none
    pending_buy = False
    pending_sell = False

    final_long_signals = []
    final_short_signals = []
    trade_states = []

    for i in range(len(out)):
        close_i = out["close"].iat[i]
        ema_bull = close_i > out["ema200"].iat[i]
        ema_bear = close_i < out["ema200"].iat[i]

        buy_setup = (
            out["dir1"].iat[i] == -1
            and out["dir2"].iat[i] == -1
            and out["dir3"].iat[i] == -1
            and out["dir4"].iat[i] == -1
        )
        sell_setup = (
            out["dir1"].iat[i] == 1
            and out["dir2"].iat[i] == 1
            and out["dir3"].iat[i] == 1
            and out["dir4"].iat[i] == 1
        )

        final_long = False
        final_short = False

        # Buy Signal logic (structure mirrors the Pine else-if tree)
        if trade_state <= 0:
            if buy_setup and ema_bull:
                if trade_state != 1:
                    final_long = True
                    trade_state = 1
                    pending_buy = False
            elif buy_setup and (not pending_buy) and (not ema_bull):
                pending_buy = True
        elif pending_buy and ema_bull:
            if trade_state != 1:
                final_long = True
                trade_state = 1
                pending_buy = False
        elif pending_buy and (not buy_setup):
            pending_buy = False

        # Sell Signal logic (structure mirrors the Pine else-if tree)
        if trade_state >= 0:
            if sell_setup and ema_bear:
                if trade_state != -1:
                    final_short = True
                    trade_state = -1
                    pending_sell = False
            elif sell_setup and (not pending_sell) and (not ema_bear):
                pending_sell = True
        elif pending_sell and ema_bear:
            if trade_state != -1:
                final_short = True
                trade_state = -1
                pending_sell = False
        elif pending_sell and (not sell_setup):
            pending_sell = False

        final_long_signals.append(final_long)
        final_short_signals.append(final_short)
        trade_states.append(trade_state)

    out["final_long_signal"] = final_long_signals
    out["final_short_signal"] = final_short_signals
    out["trade_state"] = trade_states

    return out
