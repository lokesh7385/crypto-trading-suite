import pandas as pd
import numpy as np

files = {
    '1. Baseline (3 slots, 20% margin, 15m Cooldown)': 'backtest_results/compare_baseline_cd15_2026-09-01_19d.csv',
    '2. Baseline (3 slots, 20% margin, NO Cooldown)': 'backtest_results/compare_baseline_cd0_2026-09-01_19d.csv',
    '3. 5 Slots @ 10% margin (WITH 15m Cooldown)': 'backtest_results/compare_5trades_10pct_cd15_2026-09-01_19d.csv',
    '4. 5 Slots @ 10% margin (WITHOUT Cooldown)': 'backtest_results/compare_5trades_10pct_cd0_2026-09-01_19d.csv',
}

summary = []
for label, fpath in files.items():
    df = pd.read_csv(fpath)
    tot = len(df)
    wins = df[df['net_pnl'] > 0]
    losses = df[df['net_pnl'] <= 0]
    wr = len(wins) / tot * 100
    gross_win = wins['net_pnl'].sum()
    gross_loss = abs(losses['net_pnl'].sum())
    pf = gross_win / gross_loss if gross_loss > 0 else 99.0
    end_bal = df['ending_balance'].iloc[-1]
    net_pnl = end_bal - 10.0
    roi = (net_pnl / 10.0) * 100.0
    
    eq = [10.0] + list(df['ending_balance'])
    peak = eq[0]
    mdd = 0
    for x in eq:
        if x > peak: peak = x
        dd = (peak - x) / peak * 100.0
        if dd > mdd: mdd = dd
        
    calmar = roi / mdd if mdd > 0 else 0
    fees = df['exchange_fees'].sum()
    slip = df['slippage_cost'].sum()
    funding = df['funding_drag'].sum()
    tot_fric = df['total_friction'].sum()
    avg_hold = df['bars_held'].mean()
    
    exits = df['exit_reason'].value_counts().to_dict()
    
    summary.append({
        'Strategy': label,
        'Trades': tot,
        'Wins': len(wins),
        'Losses': len(losses),
        'WinRate': f'{wr:.2f}%',
        'EndBalance': f'${end_bal:.2f}',
        'NetProfit': f'${net_pnl:+.2f}',
        'ROI': f'{roi:+.1f}%',
        'ProfitFactor': f'{pf:.2f}',
        'MaxDD': f'{mdd:.2f}%',
        'CalmarRatio': f'{calmar:.2f}',
        'AvgWin': f'${wins["net_pnl"].mean():+.2f}',
        'AvgLoss': f'${losses["net_pnl"].mean():+.2f}',
        'TotalFees': f'${fees:.2f}',
        'TotalFriction': f'${tot_fric:.2f}',
        'AvgHoldMins': f'{avg_hold:.1f}',
        'TrailExit': exits.get('LTF Slow Supertrend Trailing Exit', 0),
        'HardSL': exits.get('Catastrophic Stop (-3.0%)', 0),
        'SessionEOD': exits.get('Session Close (EOD Flat)', 0),
        'MacroFlip': exits.get('HTF Macro Invalidation (Chop/Reverse)', 0)
    })

res = pd.DataFrame(summary)
for i, r in res.iterrows():
    print('='*75)
    print(r['Strategy'])
    print('-'*75)
    for k, v in r.items():
        if k != 'Strategy':
            print(f'  {k:16}: {v}')
