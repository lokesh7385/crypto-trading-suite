import pickle, sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from datetime import datetime, timezone
import importlib

from scratch.test_1m_optimizations import test_1m_setup

print("\n--- Testing HTF 5m / LTF 1m with Min SL Distance & Cooldown ---")
configs = [
    ("HTF 5m (Baseline Pure Trail)", dict(htf_mins=5, min_sl_dist_pct=0.0, tp_mult=None, be_mult=None, cooldown_bars=0, direction='both')),
    ("HTF 5m + Cooldown 15m", dict(htf_mins=5, min_sl_dist_pct=0.0, tp_mult=None, be_mult=None, cooldown_bars=15, direction='both')),
    ("HTF 5m + MinSL 0.25% + Cooldown 15m", dict(htf_mins=5, min_sl_dist_pct=0.25, tp_mult=None, be_mult=None, cooldown_bars=15, direction='both')),
    ("HTF 5m + MinSL 0.30% + Cooldown 15m", dict(htf_mins=5, min_sl_dist_pct=0.30, tp_mult=None, be_mult=None, cooldown_bars=15, direction='both')),
    ("HTF 5m + MinSL 0.35% + Cooldown 15m", dict(htf_mins=5, min_sl_dist_pct=0.35, tp_mult=None, be_mult=None, cooldown_bars=15, direction='both')),
    ("HTF 5m + MinSL 0.40% + Cooldown 15m", dict(htf_mins=5, min_sl_dist_pct=0.40, tp_mult=None, be_mult=None, cooldown_bars=15, direction='both')),
    ("HTF 5m + MinSL 0.30% + Cooldown 20m", dict(htf_mins=5, min_sl_dist_pct=0.30, tp_mult=None, be_mult=None, cooldown_bars=20, direction='both')),
    ("HTF 5m + MinSL 0.30% + Cooldown 15m (Long Only)", dict(htf_mins=5, min_sl_dist_pct=0.30, tp_mult=None, be_mult=None, cooldown_bars=15, direction='long')),
    ("HTF 5m + MinSL 0.35% + Cooldown 15m (Long Only)", dict(htf_mins=5, min_sl_dist_pct=0.35, tp_mult=None, be_mult=None, cooldown_bars=15, direction='long')),
]

for label, kw in configs:
    res = test_1m_setup(**kw)
    print(f"{label:48s} | Net: {res['net_profit']:+6.2f} ({res['roi_pct']:+6.1f}%) | WR: {res['win_rate']:4.1f}% | PF: {res['profit_factor']:4.2f} | DD: {res['max_dd_pct']:4.1f}% | Trades: {res['total_trades']:4d} | Friction: ${res['total_friction']:.2f}")
