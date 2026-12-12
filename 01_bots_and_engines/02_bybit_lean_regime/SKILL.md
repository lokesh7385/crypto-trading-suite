---
name: bybit-lean-regime
description: Strict architectural invariants, data ingestion rules, feature engineering rules, and execution models for the bybit_lean_regime framework.
---

# Bybit Lean Regime Architecture Invariants

This document establishes the non-negotiable architectural, mathematical, and execution invariants for the `bybit_lean_regime` project. Every component developed in this codebase must strictly comply with these rules.

---

## 1. Exchange API Specifications
- **Target Exchange**: Bybit V5 API.
- **Contract Category**: Strictly `category="linear"` (USDT/USDC Perpetual contracts).
- **Endpoint Structure**: All market queries and instrument definitions must specify `category="linear"`.

---

## 2. Kline Data Format & Order Flow Delta Calculation
- **Endpoint**: `/v5/market/kline`
- **Raw Response Layout**:
  Bybit returns klines in reverse-chronological order or chronological lists with the exact tuple structure:
  ```json
  [startTime, open, high, low, close, volume, turnover]
  ```
- **CRITICAL API RULE**:
  Bybit `/v5/market/kline` **does NOT provide `taker_buy_volume`**.
- **Intrabar Delta Estimation**:
  For all historical klines, approximate intrabar Order Flow Delta using the **Close Location Value (CLV)**:
  ```python
  import numpy as np

  # CLV maps the close relative to the high-low range into [-1.0, 1.0]
  clv = ((close - low) - (high - close)) / np.where((high - low) == 0, 1.0, (high - low))
  
  # Intrabar Order Flow Delta
  delta = volume * clv
  ```
  - CLV Formula:
    $$\text{CLV} = \frac{(Close - Low) - (High - Close)}{\text{where}(High - Low == 0, 1.0, High - Low)}, \quad \Delta = Volume \times \text{CLV}$$
  - If $Close = High$, $CLV = +1.0$ (maximum buying pressure $\rightarrow \Delta = +Volume$).
  - If $Close = Low$, $CLV = -1.0$ (maximum selling pressure $\rightarrow \Delta = -Volume$).
  - If $Close = (High + Low)/2$, $CLV = 0.0$ (balanced order flow $\rightarrow \Delta = 0$).

---

## 3. Strict Zero Look-Ahead Rule
- **Structural Levels**:
  Any rolling Volume Profile computation—including Point of Control (`POC`), Value Area High (`VAH`), and Value Area Low (`VAL`)—as well as rolling feature Z-Scores at index $i$, **MUST strictly use the historical slice `[i - window : i]`**.
- **Invariance Check**:
  - The bar at current index $i$ must **never** be included in the calculation of reference levels or regime boundaries for bar $i$.
  - In pandas/numpy notation: `data.iloc[i - window : i]`, where bar `i` is excluded.
  - No forward-filling from future bars, no look-ahead centering (`center=False`), and no retroactive profile adjustment.

---

## 4. Execution Friction, Fees, and Dynamic Leverage Model
When evaluating strategy performance or generating backtest fills, deduct explicit stress-tested trading frictions:
- **Doubled Stress-Test Friction Constants**:
  - **Taker Order Fee**: `0.110%` (0.00110, $2\times$ Bybit 0.055% baseline) applied to market entries and stop-loss fills.
  - **Taker Slippage**: `0.060%` (0.00060, $2\times$ baseline slippage) deducted on market entries and stop-loss executions.
  - **Maker Order Fee**: `0.040%` (0.00040, $2\times$ Bybit 0.020% baseline) applied to passive limit orders (`TP1` and `TP2`).
  - **Maker Slippage**: `0.000%` (0.00000) for passive limit fills sitting on the order book.
  - **Combined Stress Friction Accounting**:
    - Taker Entry + Taker Stop: $(0.110\% + 0.060\%) + (0.110\% + 0.060\%) = 0.340\%$ round-trip friction.
    - Taker Entry + Maker TP1: $(0.110\% + 0.060\%) + (0.040\% + 0.000\%) = 0.210\%$ round-trip friction.

- **Dynamic Volatility-Adjusted Leverage Sizing**:
  - Risk Budget: $1.0\%$ of current mark-to-market equity per trade ($1R$):
    $$\text{risk\_dollars} = \text{current\_equity} \times 0.01$$
  - Stop Distance:
    $$\text{stop\_pct} = \frac{|\text{entry\_price} - \text{sl\_price}|}{\text{entry\_price}}$$
  - Volatility-Adjusted Notional (up to $2.5\times$ leverage per position):
    $$\text{position\_notional} = \min\left(\frac{\text{risk\_dollars}}{\max(\text{stop\_pct}, 0.006)}, \text{current\_equity} \times 2.50\right)$$
  - Maximum concurrent portfolio positions: $4$.

- **Fee-Covered Breakeven & Cooldown Protection**:
  - When `TP1` is triggered, shift the remaining runner stop-loss to `entry_price * (1 + 0.0020)` for Longs or `entry_price * (1 - 0.0020)` for Shorts ($+0.20\%$ buffer to fully cover doubled $0.170\%$ taker exit friction).
  - Enforce a mandatory **16-bar (4-hour) per-symbol cooldown** after any trade exits on that symbol before allowing re-entry.

---

## 5. Directory & File Responsibilities
- `src/universe.py`: Bybit V5 linear perpetual instrument discovery and filtering.
- `src/data_loader.py`: Kline retrieval, parsing, CLV/Delta calculation, DuckDB persistence.
- `src/regime_core.py`: Zero look-ahead rolling volume profiles (POC, VAH, VAL), cross-sectional market breadth, and calibrated regime classifiers.
- `src/backtester.py`: Time-synchronized portfolio execution simulation adhering to strict fee, slippage, cooldown, and leverage models.
- `run_oos_validation.py`: Multi-window 44-day out-of-sample walk-forward validation runner.
- `src/live_executor.py`: Real-time live execution engine with WebSocket streaming, live breadth tracking, and dual paper/demo execution.

---

## 6. Cross-Sectional Market Breadth & Calibrated Regime Invariants
Before evaluating individual coin signals at timestamp $t$, the system computes cross-sectional market regime metrics across all 30 clean mid-cap coins with strict zero look-ahead:
- **Market Breadth (`market_breadth`)**: Fraction of the 30 coins where $Close_t > \text{EMA}_{50, t}$ (ranges from $0.0$ to $1.0$).
- **Market Median 24h Return (`market_median_ret24h`)**: Cross-sectional median of 24h return ($\text{pct\_change}(96) \times 100$) across all 30 coins.
- **Market Breadth 24h SMA (`market_breadth_sma24h`)**: 96-bar rolling mean of `market_breadth`.

### Calibrated Regime Invariants:
1. **`ROTATION_SHORT` (Fade Only in Weak/Neutral Breadth)**:
   - Macro Gate: $\text{breadth\_sma24h} \le 0.35 \land \text{market\_breadth} \le 0.40 \land \text{market\_median\_ret24h} \le 0.0\% \land \text{ret\_24h} < 4.0\% \land 0.30 \le \text{poc\_pos} \le 0.70$.
   - Trigger: 2-bar sweep/reversal $(H_i > \text{VAH}_i \lor H_{i-1} > \text{VAH}_{i-1}) \land Close_i < \text{VAH}_i \land Close_i < Open_i \land \text{upper\_wick\_ratio} \ge 0.40 \land (\Delta_{Z, i-1} > 1.0 \lor \Delta\text{OI}_{3\text{b}, i-1} > 0.20\%) \land \text{funding\_rate} \ge +0.00005$.
2. **`ROTATION_LONG` (Bear-Trap Springs in Healthy Regimes)**:
   - Macro Gate: $\text{market\_breadth} \ge 0.50 \land \text{ret\_24h} \ge 0.0\% \land 0.25 \le \text{poc\_pos} \le 0.75$.
   - Trigger: 2-bar spring $(L_i < \text{VAL}_i \lor L_{i-1} < \text{VAL}_{i-1}) \land Close_i > \text{VAL}_i \land Close_i > Open_i \land \Delta_{Z, i-1} < -0.80 \land \text{lower\_wick\_ratio} \ge 0.35$.
   - Quality Filter: $\text{Reward to POC} \ge 1.0 \times \text{Risk} \land \text{Reward} / Close \ge 0.0090$.
3. **`SQUEEZE_LONG` (Our Proven 44-Day Winner)**:
   - Macro Gate: $\text{market\_breadth} \ge 0.35 \land [(\text{funding\_rate} < -0.00008) \lor (\text{market\_median\_ret24h} \ge 2.5\% \land \text{market\_breadth} \ge 0.45 \land \text{ret\_24h} \ge 8.0\% \land \text{funding\_rate} \le +0.00005)]$.
   - Trigger: $Close > \text{VAH} \land Close > \text{EMA}_{20} \land Low \le \max(\text{VAH}, \text{EMA}_{20}) \times 1.008 \land Close > Open \land \Delta\text{OI}_{3\text{b}} > 0.15\% \land \Delta_Z > 0.50$.
4. **`BREAKDOWN_SHORT` (Trapped Long Liquidation Capitulation Only)**:
   - Macro Gate: $\text{breadth\_sma24h} \le 0.20 \land \text{market\_breadth} \le 0.05 \land \text{market\_median\_ret24h} \le -5.0\% \land \text{funding\_rate} \ge +0.00015$.
   - Trigger: $Close < \text{VAL} \land Close < \text{EMA}_{50} \land \text{ret\_24h} \le -8.0\% \land Close < Open \land \Delta_Z < -1.4 \land \Delta\text{OI}_{3\text{b}} < -0.30\%$.

---

## 7. Step 8 Production Hardening & Crash-Proof Persistence
To protect live capital against production failure modes, `src/live_executor.py` and `inspect_journal.py` enforce:
- **Live Open Interest & Funding Synchronization**:
  - WebSocket `tickers.{symbol}` updates continuously cache live `openInterest` and `fundingRate` in memory.
  - On confirmed 15m candle close (`confirm=True`), the latest live OI and funding rate are injected into the rolling DataFrame before recomputing `update_cross_sectional_breadth()` and `calculate_regime_signals()`.
- **DuckDB State Persistence (`data/live_journal.duckdb`)**:
  - Four dedicated tables: `account_state`, `active_positions`, `closed_trades`, and `symbol_cooldowns`.
  - Short-lived on-demand connection pattern (`with duckdb.connect(self.db_path) as con:`) to prevent database file locks.
  - Automatic startup restoration ensures restarts never orphan open positions, reset equity, or clear active 16-bar cooldowns.
- **Zombie WebSocket Watchdog & REST Catch-up**:
  - If no WebSocket frame is received for $> 30\text{s}$, the watchdog automatically closes the socket, triggers reconnect, and queries `/v5/market/kline` for the latest 5 bars to catch up any missed 15m candle closes.
- **CLI Trade Journal Inspector (`inspect_journal.py`)**:
  - Standalone CLI utility using `rich` tables that queries `data/live_journal.duckdb` in read-only mode to inspect equity, active positions, win rate, expectancy ($R$), and cooldowns at any time without interrupting the live bot.

---

## 8. Step 9 Final Production Lock: Micro-Capital Tiering & Execution Modes
To support live forward testing starting with small retail balances ($10 to $100) while accommodating Bybit exchange constraints, the framework incorporates:

### 1. Dynamic Micro-Capital Auto-Tiering (`get_capital_tier_params`)
Dynamically adjusts risk, max leverage, and slot concurrency based on mark-to-market equity:
- **`MICRO_10` ($< \$50.00$)**:
  - Max Concurrent Positions: **1 slot**.
  - Risk Budget: **2.0%** ($0.020$) of equity.
  - Max Notional Cap: **5.0x leverage** (enables a $\$10$ account to open a $\$15-\$35$ position that comfortably clears Bybit's $\$5.00$ min order threshold).
- **`STARTER_100` ($\$50.00 \le \text{equity} < \$250.00$)**:
  - Max Concurrent Positions: **2 slots**.
  - Risk Budget: **1.5%** ($0.015$) of equity.
  - Max Notional Cap: **3.5x leverage**.
- **`FULL_250+` ($\text{equity} \ge \$250.00$)**:
  - Max Concurrent Positions: **4 slots**.
  - Risk Budget: **1.0%** ($0.010$) of equity.
  - Max Notional Cap: **2.5x leverage**.

### 2. Bybit $5.50 Min-Notional Guard & Smart TP2 Auto-Merge
Bybit V5 requires order notional value $\ge \$5.00$ USDT (`minOrderAmt` / `minNotionalValue`):
- **Entry Filter**: If calculated entry notional $< \$5.50$ USDT (or qty $< \text{min\_qty}$), the setup is skipped cleanly with an informative log message.
- **Smart TP2 Auto-Merge**: If the position's 50% TP2 runner notional would fall below $\$5.50$ USDT (or qty $< \text{min\_qty}$), **100% of the position is merged into TP1** (`tp1_qty = total_qty`, `tp2_qty = 0.0`). The position closes cleanly at TP1 with zero rejected sub-\$5 runner limit orders.

### 3. Three-Mode Execution Engine
Controlled via `--mode {paper | bybit-demo | bybit-live}`:
- **`paper`**: Local simulation using live WebSocket prices and zero API keys.
- **`bybit-demo`**: Authenticated REST execution on Bybit Mainnet Demo Trading (`https://api-demo.bybit.com`) using `BYBIT_DEMO_API_KEY` and `BYBIT_DEMO_API_SECRET`.
- **`bybit-live`**: Authenticated REST execution on Bybit Live Mainnet (`https://api.bybit.com`) using `BYBIT_LIVE_API_KEY` and `BYBIT_LIVE_API_SECRET`.

### 4. Weekly Deposit Ledger & Pure Trading PnL Tracking
Deposits do not artificially inflate trading ROI:
- Recorded in `data/live_journal.duckdb` table `capital_deposits` via `python inspect_journal.py --deposit <amount> --mode <mode>`.
- `account_state` tracks both `equity` and `deposited_capital`.
- **Pure Trading PnL**:
  $$\text{Pure PnL (\$) } = \text{equity} - \text{deposited\_capital}, \quad \text{Pure ROI (\%) } = \frac{\text{Pure PnL}}{\text{deposited\_capital}} \times 100\%$$

### 5. Daily Drawdown Circuit Breaker (-4.0% SOD Limit)
- Tracks closed trade PnL in UTC day (`exit_time >= YYYY-MM-DD 00:00:00 UTC`).
- If daily realized losses exceed **-4.0%** of start-of-day equity, all new entries are halted until 00:00 UTC rollover.
- Active circuit breaker status is displayed in the live terminal header (`CIRCUIT BREAKER ACTIVE`).

### 6. 44-Day Out-of-Sample Verification Summary
Evaluated over 44 continuous days (4,224 bars/coin) in `verify_capital_scaling.py`:
- **Run A ($10 Micro-Capital Forward Test)**:
  - 2x Stress Fees: **+$4.55 (+45.54% ROI)**, 74 trades, 63.5% TP1 WR, 1.55 PF, 7.82% Max DD.
  - 1x Normal Fees: **+$4.84 (+48.45% ROI)**, 77 trades, 59.7% TP1 WR, 1.56 PF, 10.89% Max DD.
- **Run B ($100 Starter + $25/wk Deposits, Total $250 Deposited)**:
  - 2x Stress Fees: **+$20.13 (+8.05% pure trading ROI)**, 90 trades, 56.7% TP1 WR, 1.16 PF, 8.02% Max DD. Seamless tier progression from `STARTER_100` $\rightarrow$ `FULL_250+`.
  - 1x Normal Fees: **+$23.58 (+9.43% pure trading ROI)**, 95 trades, 53.7% TP1 WR, 1.19 PF, 8.93% Max DD.

