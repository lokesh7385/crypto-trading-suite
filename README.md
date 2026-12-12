# Crypto Trading Suite

A unified, ladder-structured repository consolidating automated cryptocurrency trading bots, quantitative regime detection engines, strategy backtesters, research sweeps, historical OHLCV market CSV datasets, trade databases, and trading spreadsheets.

![Architecture Overview](docs/screenshots/architecture_overview.png)

---

## Ladder Folder System

Everything is organized into four progressive tiers from executable engines down to raw datasets, catalogs, and visual documentation:

```text
crypto-trading-suite/
├── 01_bots_and_engines/                        # Tier 1: Executable trading systems & strategy suites
│   ├── 01_supertrend_pulse_suite/               # AlgoForex PULSE & Multi-Timeframe Supertrend Engine
│   │   ├── app.py                               # 5m Strategy 1 Multi-Trade Production Cloud Runner
│   │   ├── 1min.py / 1min_live.py               # 1m/5m Dual Supertrend limit-pullback engine & launcher
│   │   ├── 15_min.py / cloud_pulse_runner.py    # 15m PULSE backtester & cloud runner
│   │   ├── market_data_engine.py                # Bybit V5 market data & daily top-gainer engine
│   │   ├── fetch_pit_universe.py                # Point-in-time (PIT) liquid universe downloader
│   │   ├── strategy_*.py (10 modules)           # EMA50, ATR chop, RR 1:5, 15m/30m, HTF sniper, hybrid KAMA
│   │   ├── backtest_*.py (4 runners)            # Multi-day, EMA optimizer, PIT & top-3 gainers comparators
│   │   ├── indicators_bigbeluga.py / indicator.txt # BigBeluga Python port & Pine Script v6 source
│   │   ├── scratch/                             # 64 parameter sweep, winrate & robustness research scripts
│   │   ├── backtest_results/                    # 176 strategy & walk-forward backtest CSV reports
│   │   ├── trade_logs/                          # Live/paper execution trade CSV logs
│   │   └── data_cache/                          # 2,751 OHLCV CSVs (193 symbols, 1m/5m/15m) + JSON/OI caches
│   ├── 02_bybit_lean_regime/                    # Bybit V5 Cross-Sectional Volume Profile & Regime Engine
│   │   ├── src/                                 # universe.py, data_loader.py, regime_core.py, backtester.py, live_executor.py
│   │   ├── data/                                # DuckDB market cache & live journal databases (*.duckdb)
│   │   ├── logs/                                # Live executor runtime log
│   │   ├── run_pipeline.py / run_oos_validation.py / verify_capital_scaling.py / inspect_journal.py
│   │   └── SKILL.md                             # Architectural invariants & execution specification
│   ├── 03_memecoin_15m_bot/                     # 15m Memecoin CCXT Bot + Dash Web Dashboard
│   │   ├── trading_bot.py / trading_strategy.py / technical_analysis.py
│   │   ├── exchange_interface.py / database.py / config.py
│   │   ├── dashboard.py                         # Interactive Dash web UI for bot control & PnL charts
│   │   └── trades.db / trading_bot.log          # SQLite trade store & runtime logs
│   └── 04_master_supertrend_cli/                # TradingView Pine v9 Master Supertrend CLI & Paper Trader
│       ├── main.py / trades.csv
│       └── supertrend_bot/                      # indicators.py, strategy.py, backtest.py, data.py, paper.py
├── 02_datasets_and_spreadsheets/                # Tier 2: Standalone trader logs & capital plans
│   ├── 01_trader_logs/
│   │   ├── master_cleaned_trader_logs.xlsx      # Cleaned historical trade logs (5 sheets)
│   │   └── reverse_data.xlsx                    # Position history & ROI logs
│   └── 02_capital_and_risk_plans/
│       ├── daily_report.xlsx                    # Daily trading capital & savings tracker
│       └── final_plan.xlsx                      # Capital allocation & compounding plan
├── 03_data_catalog/                             # Tier 3: Machine-readable inventory of all datasets
│   ├── catalog_summary.json                     # Counts of CSVs, symbols, timeframes & subsystems
│   ├── market_csv_index.csv                     # Full index of all 2,751 market OHLCV CSV files
│   ├── backtest_results_index.csv               # Index of all 176 backtest CSV files & schemas
│   └── README.md
├── docs/screenshots/                            # Tier 4: Architecture, floorplan & backtest visuals
└── floorplan/                                   # Interactive codebase floorplan (floorplan/index.html)
```

> **Security & Size Hygiene**: Live `.env` files with API keys or webhook URLs were excluded during consolidation. Only template files (`.env.example`, `env_example.txt`) are committed. Large regenerable `.pkl` cache blobs (>50 MB) are excluded via `.gitignore` to keep the repository clean and compliant with GitHub file limits, while all **2,751 market CSVs**, **176 backtest CSVs**, **DuckDB/SQLite databases**, and **4 Excel workbooks** are included.

---

## Architecture / Codebase Floorplan

### Subsystem Overview

1. **Supertrend & PULSE Suite (`01_bots_and_engines/01_supertrend_pulse_suite/`)**
   - **Live Runners**: `app.py`, `1min.py`, `1min_live.py`, `cloud_pulse_runner.py`, and `strategy_1_live.py` connect to Bybit V5 linear perpetuals via `ccxt` and `pybit` to execute 1-minute and 5-minute trend-following and pullback strategies with position limits, hard stop-losses, and Discord alerts.
   - **Strategy & Indicator Modules**: Ten strategy files implement EMA 4/13/50 crossovers, ATR chop filters, fixed 1:5 R:R brackets, 15m split scale-outs, 30m dip-bounces, early volume ignition scanning, HTF sniper swings, and hybrid Dual Supertrend + EMA + KAMA + MACD setups, alongside BigBeluga indicator ports (`indicators_bigbeluga.py` and Pine Script `indicator.txt`).
   - **Data & Research**: `market_data_engine.py` and `fetch_pit_universe.py` pull and cache historical candles into `data_cache/` (2,751 CSVs across 193 pairs in `1m`, `5m`, `15m`) for zero-lookahead point-in-time backtesting across 4 main backtesters and 64 experimental scripts in `scratch/`.

2. **Bybit Lean Regime Engine (`01_bots_and_engines/02_bybit_lean_regime/`)**
   - **Core Engine (`src/`)**: Filters mid-cap Bybit V5 perpetuals (`universe.py`), downloads klines/open-interest/funding-rate streams (`data_loader.py`), computes zero-lookahead rolling Volume Profiles (`POC`, `VAH`, `VAL`) and cross-sectional market breadth (`regime_core.py`), simulates friction-adjusted multi-asset portfolios (`backtester.py`), and executes live WebSocket-driven paper, demo, or live trades (`live_executor.py`).
   - **Persistence & Validation**: Persists equity, active positions, cooldowns, and deposits in DuckDB (`data/live_journal.duckdb`, `data/market_cache.duckdb`), inspected via `inspect_journal.py` and validated via `run_oos_validation.py` and `verify_capital_scaling.py`.

3. **Memecoin 15m Bot & Dashboard (`01_bots_and_engines/03_memecoin_15m_bot/`)**
   - **Bot & Indicators**: `trading_bot.py` schedules 15-minute scans across Binance/KuCoin/OKX via `exchange_interface.py` (`ccxt`), scoring RSI, MACD, Bollinger Bands, Stochastic, and volume spikes (`technical_analysis.py`, `trading_strategy.py`).
   - **Dashboard & Storage**: `dashboard.py` serves a Dash web UI (`http://127.0.0.1:8050`) backed by SQLite (`trades.db`) for live PnL charts, position tables, and emergency stop controls.

4. **Master Supertrend CLI (`01_bots_and_engines/04_master_supertrend_cli/`)**
   - **Pine v9 Port**: `main.py` exposes `signals`, `backtest`, and `paper` commands built on `supertrend_bot/` (`indicators.py`, `strategy.py`, `backtest.py`, `data.py`, `paper.py`) replicating a 4-Supertrend + EMA200 TradingView state machine.

### Floorplan Diagram

```mermaid
flowchart LR
  subgraph Ext["External Exchanges & Storage"]
    BYBIT["Bybit V5 API & WebSocket"]
    CCXT["Multi-Exchange Feeds (Binance / KuCoin / OKX)"]
    DISK["Local Storage (2,751 CSVs · DuckDB · SQLite · XLSX)"]
  end

  subgraph Bots["01_bots_and_engines"]
    PULSE["01 · Supertrend & PULSE Suite\n(Live Runners · 10 Strategies · 64 Research Scripts)"]
    REGIME["02 · Bybit Lean Regime\n(Volume Profile · Market Breadth · Live Executor)"]
    MEME["03 · Memecoin 15m Bot\n(Scheduled Trader · Dash Web UI)"]
    CLI["04 · Master Supertrend CLI\n(Pine v9 State Machine · Paper Loop)"]
  end

  subgraph Catalog["02_datasets & 03_data_catalog"]
    XLSX["Trader Logs & Capital Plans (4 XLSX)"]
    INDEX["Catalog CSV & JSON Indexes"]
  end

  BYBIT -->|OHLCV & Live Orders| PULSE
  BYBIT -->|Klines, OI, Funding & WS| REGIME
  CCXT -->|Candles & Orders| MEME
  CCXT -->|Closed Candles| CLI

  PULSE -->|Reads/Writes 2,751 CSVs & 176 Reports| DISK
  REGIME -->|Persists State & Cache| DISK
  MEME -->|Stores Trades| DISK
  DISK --> INDEX
  XLSX --> INDEX
```

### Exploring the Interactive Floorplan Map

Open [`floorplan/index.html`](floorplan/index.html) directly in any web browser to explore the interactive system map, module relationships, data flows, and file-by-file descriptions (all 114 code files mapped with zero unassigned files).

![Interactive Codebase Floorplan](docs/screenshots/floorplan_map.png)

---

## Backtest Analytics Snapshot

Recorded performance metrics parsed from `01_bots_and_engines/01_supertrend_pulse_suite/backtest_results/`:

![Backtest Analytics Snapshot](docs/screenshots/backtest_analytics.png)
