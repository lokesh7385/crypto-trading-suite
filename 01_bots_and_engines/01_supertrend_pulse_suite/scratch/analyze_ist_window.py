import pandas as pd
from datetime import datetime, timezone, timedelta

df = pd.read_csv('backtest_results/dual_supertrend_1m_long_2026-08-01_30d.csv')
print(f"Total trades in 30d file: {len(df)}")

# Convert UTC to IST (+5:30)
df['entry_utc'] = pd.to_datetime(df['entry_time'], utc=True)
df['exit_utc'] = pd.to_datetime(df['exit_time'], utc=True)

ist_offset = timedelta(hours=5, minutes=30)
df['entry_ist'] = df['entry_utc'] + ist_offset
df['exit_ist'] = df['exit_utc'] + ist_offset

# Time of day in IST (minutes from midnight)
df['entry_ist_min'] = df['entry_ist'].dt.hour * 60 + df['entry_ist'].dt.minute
df['exit_ist_min'] = df['exit_ist'].dt.hour * 60 + df['exit_ist'].dt.minute

# 10:00 AM IST = 10 * 60 = 600 min
# 08:00 PM IST = 20 * 60 = 1200 min
t_start = 10 * 60  # 600
t_end = 20 * 60    # 1200

# Definition 1: Both Taken AND Closed between 10:00 AM IST and 8:00 PM IST
same_day_ist = df['entry_ist'].dt.date == df['exit_ist'].dt.date
mask_both = (df['entry_ist_min'] >= t_start) & (df['exit_ist_min'] <= t_end) & same_day_ist
df_both = df[mask_both].copy()

# Definition 2: Taken (Entered) between 10:00 AM IST and 8:00 PM IST (exits may close anytime)
mask_entry = (df['entry_ist_min'] >= t_start) & (df['entry_ist_min'] <= t_end)
df_entry = df[mask_entry].copy()

def compute_detailed_stats(sub_df, label):
    print(f"\n{'='*70}")
    print(f"📊 {label}")
    print(f"{'='*70}")
    n = len(sub_df)
    if n == 0:
        print("No trades found.")
        return
    wins = sub_df[sub_df['net_pnl'] > 0]
    losses = sub_df[sub_df['net_pnl'] <= 0]
    wr = len(wins) / n * 100.0
    gross_win = wins['net_pnl'].sum()
    gross_loss = abs(losses['net_pnl'].sum())
    pf = (gross_win / gross_loss) if gross_loss > 0 else 99.0
    
    # 1. As recorded in original backtest log
    orig_sum_pnl = sub_df['net_pnl'].sum()
    orig_friction = sub_df['total_friction'].sum()
    
    # 2. Sequential simulation if starting with $10 and compounding 10% margin @ 10x leverage
    balance_comp = 10.0
    equity_curve = [balance_comp]
    for _, r in sub_df.iterrows():
        # Margin = 10% of balance, leverage = 10 -> notional = balance
        notional = balance_comp
        # net_pnl = (return_pct / 100.0) * notional
        trade_pnl = (r['return_pct'] / 100.0) * notional
        balance_comp += trade_pnl
        equity_curve.append(balance_comp)
    
    net_profit_comp = balance_comp - 10.0
    roi_comp = (net_profit_comp / 10.0) * 100.0
    
    # Max DD of this isolated subset
    peak = equity_curve[0]
    max_dd = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0 if peak > 0 else 0
        if dd > max_dd:
            max_dd = dd
            
    # 3. Fixed sizing ($10 fixed notional per trade, no compounding)
    fixed_pnl = (sub_df['return_pct'] / 100.0 * 10.0).sum()
    
    print(f"• Total Trades Taken & Closed   : {n}")
    print(f"• Winning Trades                : {len(wins)} ({wr:.1f}% Win Rate)")
    print(f"• Losing Trades                 : {len(losses)} ({100.0 - wr:.1f}%)")
    print(f"• Profit Factor                 : {pf:.2f}")
    print(f"• Total Friction (Fees+Slip)    : ${orig_friction:.2f}")
    print(f"\n--- PROFIT SCENARIOS ---")
    print(f"1) Cumulative Net Profit (from log): ${orig_sum_pnl:+.2f}")
    print(f"2) If Compounded from $10.00       : Ending ${balance_comp:.2f} | Net: ${net_profit_comp:+.2f} ({roi_comp:+.1f}% ROI) | Max DD: {max_dd:.1f}%")
    print(f"3) If Fixed $10 Notional           : Net: ${fixed_pnl:+.2f} ({(fixed_pnl / 10.0)*100:+.1f}% ROI)")
    
    # Exit reasons breakdown
    print(f"\n• Exit Reasons:")
    print(sub_df['exit_reason'].value_counts().to_string())

compute_detailed_stats(df_both, "CRITERIA 1: BOTH Taken AND Closed Between 10:00 AM IST and 8:00 PM IST")
compute_detailed_stats(df_entry, "CRITERIA 2: Taken (Entered) Between 10:00 AM IST and 8:00 PM IST (Exits can close anytime)")

# Off-hours: Trades taken outside 10:00 AM to 8:00 PM IST
mask_outside = ~mask_entry
df_outside = df[mask_outside].copy()
compute_detailed_stats(df_outside, "COMPARISON: Trades Taken Outside 10:00 AM to 8:00 PM IST (Night / Early Morning)")

