from __future__ import annotations

from typing import Tuple
import numpy as np
import pandas as pd


def ema(series: pd.Series, length: int) -> pd.Series:
    if length <= 0:
        raise ValueError("EMA length must be positive")
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def rma(series: pd.Series, period: int) -> pd.Series:
    if period <= 0:
        raise ValueError("RMA period must be positive")
    # Wilder's moving average
    return series.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr_components = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    )
    return tr_components.max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    tr = true_range(high, low, close)
    return rma(tr, period)


def supertrend(
    high: pd.Series, low: pd.Series, close: pd.Series, multiplier: float, period: int
) -> Tuple[pd.Series, pd.Series]:
    """
    Returns (supertrend_line, direction)
    direction: +1 for downtrend (bearish, red in the Pine), -1 for uptrend (bullish, green).
    This matches how the provided Pine script uses dir values.
    """
    if period <= 0:
        raise ValueError("Supertrend period must be positive")
    if multiplier <= 0:
        raise ValueError("Supertrend multiplier must be positive")

    hl2 = (high + low) / 2.0
    atr_val = atr(high, low, close, period)

    basic_upper = hl2 + multiplier * atr_val
    basic_lower = hl2 - multiplier * atr_val

    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()

    st_line = pd.Series(index=close.index, dtype=float)
    direction = pd.Series(index=close.index, dtype=int)

    for i in range(len(close)):
        if i == 0:
            final_upper.iat[i] = basic_upper.iat[i]
            final_lower.iat[i] = basic_lower.iat[i]
            st_line.iat[i] = np.nan
            direction.iat[i] = 1  # initialize as bearish by convention
            continue

        # Update final bands
        if basic_upper.iat[i] < final_upper.iat[i - 1] or close.iat[i - 1] > final_upper.iat[i - 1]:
            final_upper.iat[i] = basic_upper.iat[i]
        else:
            final_upper.iat[i] = final_upper.iat[i - 1]

        if basic_lower.iat[i] > final_lower.iat[i - 1] or close.iat[i - 1] < final_lower.iat[i - 1]:
            final_lower.iat[i] = basic_lower.iat[i]
        else:
            final_lower.iat[i] = final_lower.iat[i - 1]

        # Determine trend
        if pd.isna(st_line.iat[i - 1]):
            if close.iat[i] <= final_upper.iat[i]:
                st_line.iat[i] = final_upper.iat[i]
                direction.iat[i] = 1
            else:
                st_line.iat[i] = final_lower.iat[i]
                direction.iat[i] = -1
        else:
            if st_line.iat[i - 1] == final_upper.iat[i - 1]:
                if close.iat[i] <= final_upper.iat[i]:
                    st_line.iat[i] = final_upper.iat[i]
                    direction.iat[i] = 1
                else:
                    st_line.iat[i] = final_lower.iat[i]
                    direction.iat[i] = -1
            else:
                if close.iat[i] >= final_lower.iat[i]:
                    st_line.iat[i] = final_lower.iat[i]
                    direction.iat[i] = -1
                else:
                    st_line.iat[i] = final_upper.iat[i]
                    direction.iat[i] = 1

    return st_line, direction
