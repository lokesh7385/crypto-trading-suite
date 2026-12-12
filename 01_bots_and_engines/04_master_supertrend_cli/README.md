# Master Supertrend Strategy (Python)

A Python replication of the TradingView Pine Script "Master Supertrend Strategy Signals & Plots Corrected v9" with a CLI, simple backtesting, and live paper trading via ccxt.

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Prepare a CSV with columns (headers): `timestamp, open, high, low, close, volume`.
   - `timestamp` should be parseable by pandas (e.g., ISO8601).

## CLI

### Signals from CSV
```bash
python main.py signals --csv path/to/data.csv --out signals.csv
```

### Backtest from CSV
```bash
python main.py backtest --csv path/to/data.csv --out backtest.csv --commission-bps 1 --slippage-bps 1
```
- `--next-open` to assume entries at next bar open.

### Live Paper Trading (ccxt)
Fetch candles from an exchange and paper-trade in real time on closed candles.

```bash
python main.py paper --exchange binance --symbol BTC/USDT --timeframe 1h --notional 1000 \
  --commission-bps 1 --slippage-bps 1 --poll-seconds 10 --max-loops 100 --out trades.csv
```

- Uses the exact strategy logic on each newly closed candle.
- Tracks paper cash, position units, trade log, and equity.
- Outputs a trade log CSV if `--out` is provided.

### Strategy Parameters
- `--ema-length` (default 200)
- `--st1-period` `--st1-mult` (default 10, 1.0)
- `--st2-period` `--st2-mult` (default 11, 2.0)
- `--st3-period` `--st3-mult` (default 12, 3.0)
- `--st4-period` `--st4-mult` (default 20, 5.0)

## Notes
- Signals replicate the Pine state machine, including pending flags and EMA filter.
- Supertrend implementation uses Wilder's ATR and common band rules to closely match TradingView's `ta.supertrend`.
- Backtest assumes execution at bar close by default; `--next-open` switches to open-to-open.
- Paper trading requires internet access and the specified exchange to be supported in `ccxt`.
