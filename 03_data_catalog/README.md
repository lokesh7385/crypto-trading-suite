# Market Data & Backtest Catalog

This directory indexes every dataset consolidated into `crypto-trading-suite`.

## Inventory Summary

| Dataset Category | Count | Location | Notes |
|---|---:|---|---|
| Market OHLCV CSVs | 2,751 | `../01_bots_and_engines/01_supertrend_pulse_suite/data_cache/` | 193 unique perpetual symbols across `1m`, `5m`, and `15m` timeframes (~2.2 GB raw CSVs) |
| Backtest Result CSVs | 176 | `../01_bots_and_engines/01_supertrend_pulse_suite/backtest_results/` | Strategy comparisons, walk-forward tests, winrate studies, and trade logs |
| Live / Paper Trade Logs | 3 | `01_supertrend_pulse_suite/trade_logs/` & `04_master_supertrend_cli/trades.csv` | Recorded live/paper trade histories |
| DuckDB State & Market Cache | 4 | `../01_bots_and_engines/02_bybit_lean_regime/data/` | `live_journal.duckdb`, `market_cache.duckdb`, `test_debug*.duckdb` |
| SQLite Trade DB | 1 | `../01_bots_and_engines/03_memecoin_15m_bot/trades.db` | Memecoin bot trade history & metrics |
| Excel Spreadsheets | 4 | `../02_datasets_and_spreadsheets/` | Trader logs, reverse-engineered trades, daily reports, capital plans |

## Catalog Files

- [`catalog_summary.json`](catalog_summary.json): Machine-readable summary of counts, symbols, and timeframes.
- [`market_csv_index.csv`](market_csv_index.csv): Row-per-file index of all 2,751 market CSV files (`filename`, `symbol`, `start_date`, `duration`, `timeframe`, `buffered`, `size_bytes`, `relative_path`).
- [`backtest_results_index.csv`](backtest_results_index.csv): Row-per-file index of all 176 backtest output CSVs (`filename`, `rows`, `size_bytes`, `columns`, `relative_path`).
