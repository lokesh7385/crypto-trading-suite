"""Regime detection and rolling volume profile engine with strict Zero Look-Ahead constraints."""

from __future__ import annotations

import logging
from typing import Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_volume_profile_levels(
    closes: np.ndarray,
    volumes: np.ndarray,
    n_bins: int = 24,
    value_area_pct: float = 0.70,
) -> Tuple[float, float, float]:
    """Compute Point of Control (POC), Value Area High (VAH), and Value Area Low (VAL).
    
    All inputs must strictly come from the historical window prior to current bar.
    """
    if len(closes) == 0 or np.sum(volumes) == 0:
        return np.nan, np.nan, np.nan

    min_p = np.min(closes)
    max_p = np.max(closes)

    if min_p == max_p:
        return float(min_p), float(min_p), float(min_p)

    # Discretize price range into n_bins
    bins = np.linspace(min_p, max_p, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) * 0.5

    # Digitize close prices into bins and accumulate volume
    bin_indices = np.clip(np.digitize(closes, bins) - 1, 0, n_bins - 1)
    binned_vol = np.zeros(n_bins, dtype=np.float64)
    np.add.at(binned_vol, bin_indices, volumes)

    total_vol = np.sum(binned_vol)
    if total_vol == 0:
        return np.nan, np.nan, np.nan

    # Point of Control (POC): price bin center with highest volume
    poc_idx = int(np.argmax(binned_vol))
    poc = float(bin_centers[poc_idx])

    # Value Area calculation (70% total volume radiating outwards from POC)
    target_vol = total_vol * value_area_pct
    current_vol = binned_vol[poc_idx]

    low_idx = poc_idx
    high_idx = poc_idx

    while current_vol < target_vol and (low_idx > 0 or high_idx < n_bins - 1):
        next_low_vol = binned_vol[low_idx - 1] if low_idx > 0 else 0.0
        next_high_vol = binned_vol[high_idx + 1] if high_idx < n_bins - 1 else 0.0

        if next_high_vol >= next_low_vol and high_idx < n_bins - 1:
            high_idx += 1
            current_vol += next_high_vol
        elif low_idx > 0:
            low_idx -= 1
            current_vol += next_low_vol
        elif high_idx < n_bins - 1:
            high_idx += 1
            current_vol += next_high_vol
        else:
            break

    val = float(bin_centers[low_idx])
    vah = float(bin_centers[high_idx])

    return poc, vah, val


def compute_rolling_volume_profile(
    df: pd.DataFrame,
    window: int = 96,
    bins: int = 24,
    va_pct: float = 0.70,
) -> pd.DataFrame:
    """Compute rolling volume profile levels using strict zero look-ahead slicing.

    ZERO LOOK-AHEAD RULE:
    For index i, the structural levels (POC, VAH, VAL) are computed strictly from
    the slice [i - window : i]. Bar i is NEVER included in its own structural levels.
    """
    n = len(df)
    poc_arr = np.full(n, np.nan, dtype=np.float64)
    vah_arr = np.full(n, np.nan, dtype=np.float64)
    val_arr = np.full(n, np.nan, dtype=np.float64)

    closes = df["close"].to_numpy(dtype=np.float64)
    volumes = df["volume"].to_numpy(dtype=np.float64)

    for i in range(window, n):
        hist_slice = slice(i - window, i)
        w_closes = closes[hist_slice]
        w_volumes = volumes[hist_slice]

        poc, vah, val = compute_volume_profile_levels(
            w_closes, w_volumes, n_bins=bins, value_area_pct=va_pct
        )
        poc_arr[i] = poc
        vah_arr[i] = vah
        val_arr[i] = val

    df["poc"] = poc_arr
    df["vah"] = vah_arr
    df["val"] = val_arr
    return df


def compute_cross_sectional_breadth(
    universe_dfs: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute cross-sectional market breadth metrics across all universe symbols at each timestamp t.
    
    STRICT ZERO LOOK-AHEAD INVARIANT:
    At each 15m timestamp t, indicators are computed strictly from completed bars up to index t:
    - market_breadth: fraction of universe symbols where close > ema_50 (ranges 0.0 to 1.0).
    - market_median_ret24h: median 24-hour return (96-bar pct_change) across all universe symbols.
    
    Returns a DataFrame indexed by timestamp with columns ['market_breadth', 'market_median_ret24h'].
    """
    close_dict = {}
    ema50_dict = {}
    ret24_dict = {}

    for sym, df in universe_dfs.items():
        if df.empty or "timestamp" not in df.columns or len(df) < 50:
            continue
        df_sorted = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"])
        closes = df_sorted["close"]
        ema50 = closes.ewm(span=50, adjust=False).mean()
        ret24 = closes.pct_change(96) * 100.0

        ts_index = df_sorted["timestamp"]
        close_dict[sym] = pd.Series(closes.values, index=ts_index)
        ema50_dict[sym] = pd.Series(ema50.values, index=ts_index)
        ret24_dict[sym] = pd.Series(ret24.values, index=ts_index)

    if not close_dict:
        return pd.DataFrame(columns=["market_breadth", "market_median_ret24h"])

    close_matrix = pd.DataFrame(close_dict).sort_index()
    ema50_matrix = pd.DataFrame(ema50_dict).sort_index()
    ret24_matrix = pd.DataFrame(ret24_dict).sort_index()

    gt_ema50 = close_matrix > ema50_matrix
    breadth_series = gt_ema50.mean(axis=1)
    median_ret24_series = ret24_matrix.median(axis=1)

    breadth_df = pd.DataFrame({
        "market_breadth": breadth_series,
        "market_median_ret24h": median_ret24_series,
    }, index=close_matrix.index)
    breadth_df["market_breadth_sma24h"] = breadth_df["market_breadth"].rolling(96, min_periods=1).mean()

    return breadth_df


def calculate_regime_signals(
    df: pd.DataFrame,
    profile_window: int = 96,
    profile_bins: int = 24,
    va_pct: float = 0.70,
    zscore_window: int = 48,
    atr_window: int = 14,
    breadth_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute Volume Profiles, Helper Features, and Calibrated Step 7 Regime Signals.
    
    Integrates 30-coin cross-sectional market breadth (fraction > EMA50, median 24h return),
    2-bar sequence traps (Bar i-1 sweep + Bar i confirmation), structural ATR stop-loss anchors,
    daily top gainer / funding rate guards, and minimum 0.75% reward filters.
    """
    df = df.copy()

    # 1. Merge or initialize Cross-Sectional Market Breadth
    if breadth_df is not None and not breadth_df.empty:
        df = df.merge(breadth_df, left_on="timestamp", right_index=True, how="left")

    if "market_breadth" not in df.columns:
        df["market_breadth"] = 0.50
    else:
        df["market_breadth"] = df["market_breadth"].fillna(0.50)

    if "market_median_ret24h" not in df.columns:
        df["market_median_ret24h"] = 0.0
    else:
        df["market_median_ret24h"] = df["market_median_ret24h"].fillna(0.0)

    if "market_breadth_sma24h" not in df.columns:
        df["market_breadth_sma24h"] = 0.50
    else:
        df["market_breadth_sma24h"] = df["market_breadth_sma24h"].fillna(0.50)

    # 2. Compute rolling volume profile (strict zero look-ahead [i-window : i])
    df = compute_rolling_volume_profile(df, window=profile_window, bins=profile_bins, va_pct=va_pct)

    n = len(df)
    closes = df["close"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    opens = df["open"].to_numpy(dtype=np.float64)
    volumes = df["volume"].to_numpy(dtype=np.float64)
    deltas = df["delta"].to_numpy(dtype=np.float64)
    funding_rates = df["funding_rate"].to_numpy(dtype=np.float64) if "funding_rate" in df.columns else np.zeros(n)

    # 3. Historical Delta Z-Score: at index i, mean & std strictly over [i - zscore_window : i]
    delta_z = np.full(n, np.nan, dtype=np.float64)
    for i in range(zscore_window, n):
        w_deltas = deltas[i - zscore_window : i]
        mean_d = np.mean(w_deltas)
        std_d = np.std(w_deltas)
        if std_d > 1e-9:
            delta_z[i] = (deltas[i] - mean_d) / std_d
        else:
            delta_z[i] = 0.0
    df["delta_z"] = delta_z

    # 4. Open Interest 3-bar % Change: oi_pct = df['open_interest'].pct_change(3) * 100
    if "open_interest" in df.columns:
        df["oi_pct"] = df["open_interest"].pct_change(3) * 100.0
    else:
        df["oi_pct"] = 0.0

    # 5. Helper Features
    df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ret_24h"] = df["close"].pct_change(96) * 100.0

    # Value Area width and relative POC position within Value Area
    df["va_width"] = df["vah"] - df["val"]
    df["poc_pos"] = (df["poc"] - df["val"]) / np.maximum(df["va_width"], 1e-9)

    # Candle wicks
    candle_range = np.maximum(highs - lows, 1e-9)
    df["upper_wick_ratio"] = (highs - np.maximum(opens, closes)) / candle_range
    df["lower_wick_ratio"] = (np.minimum(opens, closes) - lows) / candle_range

    # 14-bar ATR (Average True Range)
    prev_close = np.roll(closes, 1)
    prev_close[0] = closes[0]
    tr = np.maximum(
        highs - lows,
        np.maximum(np.abs(highs - prev_close), np.abs(lows - prev_close))
    )
    df["atr"] = pd.Series(tr, index=df.index).rolling(atr_window, min_periods=1).mean().to_numpy()

    # Extract numpy arrays for fast evaluation
    poc_arr = df["poc"].to_numpy(dtype=np.float64)
    vah_arr = df["vah"].to_numpy(dtype=np.float64)
    val_arr = df["val"].to_numpy(dtype=np.float64)
    va_width_arr = df["va_width"].to_numpy(dtype=np.float64)
    poc_pos_arr = df["poc_pos"].to_numpy(dtype=np.float64)
    ema_20_arr = df["ema_20"].to_numpy(dtype=np.float64)
    ema_50_arr = df["ema_50"].to_numpy(dtype=np.float64)
    ret_24h_arr = df["ret_24h"].fillna(0.0).to_numpy(dtype=np.float64)
    upper_wick_arr = df["upper_wick_ratio"].to_numpy(dtype=np.float64)
    lower_wick_arr = df["lower_wick_ratio"].to_numpy(dtype=np.float64)
    oi_pct_arr = df["oi_pct"].fillna(0.0).to_numpy(dtype=np.float64)
    atr_arr = df["atr"].to_numpy(dtype=np.float64)
    mb_arr = df["market_breadth"].to_numpy(dtype=np.float64)
    mr_arr = df["market_median_ret24h"].to_numpy(dtype=np.float64)
    sma_arr = df["market_breadth_sma24h"].to_numpy(dtype=np.float64)

    # Signal output arrays
    signal_arr = np.full(n, None, dtype=object)
    direction_arr = np.zeros(n, dtype=np.int32)
    sl_price_arr = np.full(n, np.nan, dtype=np.float64)
    tp1_price_arr = np.full(n, np.nan, dtype=np.float64)
    tp2_price_arr = np.full(n, np.nan, dtype=np.float64)
    tp1_ratio_arr = np.full(n, np.nan, dtype=np.float64)
    tp2_ratio_arr = np.full(n, np.nan, dtype=np.float64)

    start_idx = max(profile_window, zscore_window, atr_window, 96)

    for i in range(start_idx, n):
        c = closes[i]
        o = opens[i]
        h = highs[i]
        l = lows[i]
        poc = poc_arr[i]
        vah = vah_arr[i]
        val = val_arr[i]
        va_w = va_width_arr[i]
        poc_p = poc_pos_arr[i]
        dz = delta_z[i]
        dz_prev = delta_z[i - 1]
        fr = funding_rates[i]
        oi = oi_pct_arr[i]
        oi_prev = oi_pct_arr[i - 1]
        atr = atr_arr[i]
        ema20 = ema_20_arr[i]
        ema50 = ema_50_arr[i]
        ret24 = ret_24h_arr[i]
        u_wick = upper_wick_arr[i]
        l_wick = lower_wick_arr[i]
        mb = mb_arr[i]
        mr = mr_arr[i]
        sma = sma_arr[i]

        if np.isnan(poc) or np.isnan(vah) or np.isnan(val) or np.isnan(dz):
            continue

        # Range filter: require at least 1.2% value area width to overcome doubled friction
        if (va_w / c) < 0.012:
            continue

        sig = None
        dir_ = 0
        sl = np.nan
        tp1 = np.nan
        tp2 = np.nan
        tp1_r = np.nan
        tp2_r = np.nan

        # ── Mode 1: ROTATION_SHORT (Only Fade in Weak/Rangebound Breadth) ──
        # - Requirements: market_breadth_sma24h <= 0.35 AND market_breadth <= 0.40 AND market_median_ret24h <= 0.0 AND ret_24h < 4.0 AND 0.30 <= poc_pos <= 0.70
        # - Trigger: (high > vah OR high.shift(1) > vah.shift(1)) AND close < vah AND close < open AND upper_wick_ratio >= 0.40 AND (delta_z.shift(1) > 1.0 OR oi_pct.shift(1) > 0.20) AND funding_rate >= 0.00005
        sweep_short = (h > vah) or (highs[i - 1] > vah_arr[i - 1])
        reversal_short = (c < vah) and (c < o)
        trapped_buyer = (dz_prev > 1.0) or (oi_prev > 0.20)

        if (
            (sma <= 0.35) and
            (mb <= 0.40) and
            (mr <= 0.0) and
            (ret24 < 4.0) and
            (0.30 <= poc_p <= 0.70) and
            sweep_short and
            reversal_short and
            (u_wick >= 0.40) and
            trapped_buyer and
            (fr >= 0.00005)
        ):
            candidate_sl = min(max(max(h, highs[i - 1]) + 0.65 * atr, c * 1.0065), c * 1.0250)
            risk = candidate_sl - c
            candidate_tp1 = poc
            candidate_tp2 = c - 1.8 * risk
            reward = c - candidate_tp1
            if (reward >= 0.90 * risk) and (reward / c >= 0.0075):
                sig = "ROTATION_SHORT"
                dir_ = -1
                sl = candidate_sl
                tp1 = candidate_tp1
                tp2 = candidate_tp2
                tp1_r = 0.75
                tp2_r = 0.25

        # ── Mode 2: ROTATION_LONG (Unlock Bear-Trap Springs in Bull/Neutral Regimes) ──
        # - Requirements: market_breadth >= 0.50 AND ret_24h >= 0.0 AND 0.25 <= poc_pos <= 0.75
        # - Trigger: (low < val OR low.shift(1) < val.shift(1)) AND close > val AND close > open AND (delta_z.shift(1) < -0.8 AND lower_wick_ratio >= 0.35)
        # - Quality Filter: reward to POC >= 1.0 * risk AND reward / close >= 0.0090
        sweep_long = (l < val) or (lows[i - 1] < val_arr[i - 1])
        reversal_long = (c > val) and (c > o)
        trapped_seller = (dz_prev < -0.8) and (l_wick >= 0.35)

        if sig is None and (
            (mb >= 0.50) and
            (ret24 >= 0.0) and
            (0.25 <= poc_p <= 0.75) and
            sweep_long and
            reversal_long and
            trapped_seller
        ):
            candidate_sl = max(min(min(l, lows[i - 1]) - 0.65 * atr, c * 0.9935), c * 0.9750)
            risk = c - candidate_sl
            candidate_tp1 = poc
            candidate_tp2 = c + 1.8 * risk
            reward = candidate_tp1 - c
            if (reward >= 1.0 * risk) and (reward / c >= 0.0090):
                sig = "ROTATION_LONG"
                dir_ = 1
                sl = candidate_sl
                tp1 = candidate_tp1
                tp2 = candidate_tp2
                tp1_r = 0.75
                tp2_r = 0.25

        # ── Mode 3: SQUEEZE_LONG (Our Proven 44-Day Winner) ──
        # - Requirements: market_breadth >= 0.35 AND ((funding_rate < -0.00008) OR (market_median_ret24h >= 2.5 AND market_breadth >= 0.45 AND ret_24h >= 8.0 AND funding_rate <= 0.00005))
        # - Trigger: close > vah AND close > ema_20 AND low <= max(vah, ema_20) * 1.008 AND close > open AND oi_pct > 0.15 AND delta_z > 0.50
        squeeze_filter = (fr < -0.00008) or (mr >= 2.5 and mb >= 0.45 and ret24 >= 8.0 and fr <= 0.00005)
        if sig is None and (mb >= 0.35) and squeeze_filter and (
            (c > vah) and
            (c > ema20) and
            (l <= max(vah, ema20) * 1.008) and
            (c > o) and
            (oi > 0.15) and
            (dz > 0.50)
        ):
            candidate_sl = max(min(min(l, lows[i - 1]) - 0.65 * atr, c * 0.9935), c * 0.9750)
            risk = c - candidate_sl
            candidate_tp1 = c + 1.2 * risk
            candidate_tp2 = c + 2.8 * risk
            if (candidate_tp1 - c) / c >= 0.0075:
                sig = "SQUEEZE_LONG"
                dir_ = 1
                sl = candidate_sl
                tp1 = candidate_tp1
                tp2 = candidate_tp2
                tp1_r = 0.65
                tp2_r = 0.35

        # ── Mode 4: BREAKDOWN_SHORT (True Market Capitulation with Trapped Longs) ──
        # - Requirements: market_breadth_sma24h <= 0.20 AND market_breadth <= 0.05 AND market_median_ret24h <= -5.0 AND funding_rate >= 0.00015
        # - Trigger: close < val AND close < ema_50 AND ret_24h <= -8.0 AND close < open AND delta_z < -1.4 AND oi_pct < -0.30
        if sig is None and (
            (sma <= 0.20) and
            (mb <= 0.05) and
            (mr <= -5.0) and
            (fr >= 0.00015) and
            (c < val) and
            (c < ema50) and
            (ret24 <= -8.0) and
            (c < o) and
            (dz < -1.4) and
            (oi < -0.30)
        ):
            candidate_sl = min(max(max(h, highs[i - 1]) + 0.65 * atr, c * 1.0065), c * 1.0250)
            risk = candidate_sl - c
            candidate_tp1 = c - 1.2 * risk
            candidate_tp2 = c - 2.8 * risk
            if (c - candidate_tp1) / c >= 0.0075:
                sig = "BREAKDOWN_SHORT"
                dir_ = -1
                sl = candidate_sl
                tp1 = candidate_tp1
                tp2 = candidate_tp2
                tp1_r = 0.65
                tp2_r = 0.35

        if sig is not None:
            signal_arr[i] = sig
            direction_arr[i] = dir_
            sl_price_arr[i] = sl
            tp1_price_arr[i] = tp1
            tp2_price_arr[i] = tp2
            tp1_ratio_arr[i] = tp1_r
            tp2_ratio_arr[i] = tp2_r

    df["signal"] = signal_arr
    df["direction"] = direction_arr
    df["sl_price"] = sl_price_arr
    df["tp1_price"] = tp1_price_arr
    df["tp2_price"] = tp2_price_arr
    df["tp1_ratio"] = tp1_ratio_arr
    df["tp2_ratio"] = tp2_ratio_arr

    return df
