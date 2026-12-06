import pandas as pd
import numpy as np
from indicators import add_all_indicators

df = pd.read_csv('/home/jodok79/stock/soxl-20230103-20261204.ohlcv-5m.csv')
df['ts_event'] = pd.to_datetime(df['ts_event'], utc=True)
df = df.sort_values('ts_event').reset_index(drop=True)
df = add_all_indicators(df)

# 피벗 로우(30,30) 발생 횟수
pvlow_count = df['PvLow_Point_30'].notna().sum()
print(f'PvLow_Point_30 발생: {pvlow_count}개')

# 처음 10개의 피벗 로우 확인
pvlows = df[df['PvLow_Point_30'].notna()][['ts_event', 'PvLow_Point_30', 'Prev_PvLow_30', 'Is_Bearish_240', 'RSI_Shift30', 'MA1920_Shift60']].head(10)
print('\n처음 10개 피벗 로우:')
print(pvlows)

# 진입 조건 등록 검증 (PvLow 확정 등록만)
entry_candidates = []
for i in range(len(df)):
    has_pvlow = not np.isnan(df['PvLow_Point_30'].iloc[i])
    if has_pvlow:
        cond_bearish = bool(df['Is_Bearish_240'].iloc[i])
        cond_pvlow_rise = df['PvLow_Point_30'].iloc[i] > df['Prev_PvLow_30'].iloc[i]
        cond_deep = not np.isnan(df['MA1920_Shift60'].iloc[i]) and (df['Prev_PvLow_30'].iloc[i] < df['MA1920_Shift60'].iloc[i] * 0.7)
        cond_price = (df['close'].iloc[i] < df['MA960'].iloc[i]) and (df['close'].iloc[i] > df['Prev_PvLow_30'].iloc[i] * 1.05)
        cond_rsi = not np.isnan(df['RSI_Shift30'].iloc[i]) and (df['RSI_Shift30'].iloc[i] < 30)
        entry_candidates.append({
            'idx': i, 'ts': df['ts_event'].iloc[i],
            'bearish': cond_bearish, 'rise': cond_pvlow_rise, 'deep': cond_deep,
            'price': cond_price, 'rsi': cond_rsi
        })

print(f'\n진입 후보: {len(entry_candidates)}개')
if entry_candidates:
    import pandas as pd
    cand_df = pd.DataFrame(entry_candidates)
    print(cand_df.head(20))
    print(f'\n모든 조건 충족: {cand_df[["bearish", "rise", "deep", "price", "rsi"]].all(axis=1).sum()}개')
