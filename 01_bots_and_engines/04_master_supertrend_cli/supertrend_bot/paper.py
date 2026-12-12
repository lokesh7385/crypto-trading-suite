from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Dict, Optional
import time
import pandas as pd

from .strategy import StrategyParams, generate_signals
from .data import get_exchange, fetch_ohlcv_df


@dataclass
class PaperConfig:
    exchange: str
    symbol: str
    timeframe: str = "1h"
    notional: float = 1000.0
    commission_bps: float = 0.0
    slippage_bps: float = 0.0
    poll_seconds: float = 5.0
    max_loops: Optional[int] = None  # None for infinite


@dataclass
class Trade:
    timestamp: pd.Timestamp
    side: str  # "long" or "short"
    price: float
    units: float
    commission_cost: float
    slippage_cost: float


@dataclass
class PaperState:
    cash: float
    position_units: float  # positive for long, negative for short
    entry_price: Optional[float]
    equity: float


class PaperTrader:
    def __init__(self, cfg: PaperConfig, params: StrategyParams) -> None:
        self.cfg = cfg
        self.params = params
        self.exchange = get_exchange(cfg.exchange)
        self.trades: List[Trade] = []
        self.state = PaperState(cash=cfg.notional, position_units=0.0, entry_price=None, equity=cfg.notional)
        self.last_bar_time: Optional[pd.Timestamp] = None

    def _apply_costs(self, price: float, is_flip: bool) -> float:
        sides = 2 if is_flip else 1
        total_bps = self.cfg.commission_bps + self.cfg.slippage_bps
        return (total_bps / 10000.0) * sides * self.state.equity

    def _enter_position(self, side: int, price: float, timestamp: pd.Timestamp) -> None:
        # side: 1 long, -1 short
        is_flip = self.state.position_units != 0.0 and (self.state.position_units > 0) != (side > 0)
        costs_value = self._apply_costs(price, is_flip)

        # Use full equity to size units
        units = (self.state.equity - costs_value) / price
        units = max(units, 0.0)
        self.state.cash -= costs_value

        if side > 0:
            # Long: pay price*units from cash, hold units
            self.state.cash -= price * units
            self.state.position_units = units
        else:
            # Short: receive price*units to cash, hold negative units
            self.state.cash += price * units
            self.state.position_units = -units

        self.state.entry_price = price

        self.trades.append(Trade(
            timestamp=timestamp,
            side="long" if side > 0 else "short",
            price=price,
            units=units,
            commission_cost=self.cfg.commission_bps / 10000.0 * (2 if is_flip else 1) * self.state.equity,
            slippage_cost=self.cfg.slippage_bps / 10000.0 * (2 if is_flip else 1) * self.state.equity,
        ))

    def _flat(self, price: float, timestamp: pd.Timestamp) -> None:
        if self.state.position_units == 0.0:
            return
        is_flip = False
        costs_value = self._apply_costs(price, is_flip)
        self.state.cash -= costs_value
        if self.state.position_units > 0:
            # Close long: sell units
            self.state.cash += price * self.state.position_units
        else:
            # Close short: buy back units
            self.state.cash -= price * abs(self.state.position_units)
        self.trades.append(Trade(
            timestamp=timestamp,
            side="flat",
            price=price,
            units=0.0,
            commission_cost=self.cfg.commission_bps / 10000.0 * self.state.equity,
            slippage_cost=self.cfg.slippage_bps / 10000.0 * self.state.equity,
        ))
        self.state.position_units = 0.0
        self.state.entry_price = None

    def _mark_to_market(self, price: float) -> None:
        pos_value = self.state.position_units * price
        self.state.equity = self.state.cash + pos_value

    def run(self) -> Dict:
        loops = 0
        while True:
            df = fetch_ohlcv_df(self.exchange, self.cfg.symbol, self.cfg.timeframe, limit=600)
            # Work only with closed candles: ignore the last one if the exchange uses current forming candle as last
            # Many ccxt exchanges include the current forming candle as the last element. We remove it.
            if len(df) >= 2:
                df_closed = df.iloc[:-1]
            else:
                df_closed = df

            if len(df_closed) == 0:
                time.sleep(self.cfg.poll_seconds)
                continue

            last_ts = df_closed.index[-1]
            if self.last_bar_time is None or last_ts > self.last_bar_time:
                self.last_bar_time = last_ts

                sig_df = generate_signals(df_closed, self.params)
                row = sig_df.iloc[-1]
                price = float(row["close"])  # execute on bar close

                # Update equity first using current close
                self._mark_to_market(price)

                long_sig = bool(row["final_long_signal"])
                short_sig = bool(row["final_short_signal"])

                if long_sig and self.state.position_units <= 0.0:
                    # Close short if any, then go long
                    if self.state.position_units < 0:
                        self._flat(price, last_ts)
                    self._enter_position(1, price, last_ts)
                elif short_sig and self.state.position_units >= 0.0:
                    # Close long if any, then go short
                    if self.state.position_units > 0:
                        self._flat(price, last_ts)
                    self._enter_position(-1, price, last_ts)

                # Final mark after possible trade
                self._mark_to_market(price)

                print(f"{last_ts} | close={price:.6f} | pos_units={self.state.position_units:.6f} | equity={self.state.equity:.2f}")

            loops += 1
            if self.cfg.max_loops is not None and loops >= self.cfg.max_loops:
                break
            time.sleep(self.cfg.poll_seconds)

        # Return summary
        return {
            "equity": self.state.equity,
            "cash": self.state.cash,
            "position_units": self.state.position_units,
            "num_trades": len(self.trades),
            "trades": [asdict(t) for t in self.trades],
        }
