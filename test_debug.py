import pandas as pd
from indicators import add_all_indicators
from strategy import soxl_s1_stable_strategy, run_backtest

df = pd.read_csv('/home/jodok79/stock/soxl-itch-20221105-20261204.ohlcv-5m.csv')
df['ts_event'] = pd.to_datetime(df['ts_event'])
df = df.sort_values('ts_event').reset_index(drop=True)
df = add_all_indicators(df)

bt_start = pd.Timestamp('2023-01-03', tz=df['ts_event'].min().tz)
df = df[df['ts_event'] >= bt_start].reset_index(drop=True)

print(f'Data shape: {df.shape}')
print(f'MA480 NaN count: {df["MA480"].isna().sum()}')
print(f'S1_K NaN count: {df["S1_K"].isna().sum()}')
print(f'Last_PvLow NaN count: {df["Last_PvLow"].isna().sum()}')

strat_df = soxl_s1_stable_strategy(df)
buy_count = (strat_df['position'] == 2).sum()
sell_count = (strat_df['position'] == -2).sum()
print(f'Buy signals: {buy_count}')
print(f'Sell signals: {sell_count}')
print(f'Signal values: {strat_df["signal"].value_counts().to_dict()}')

result = run_backtest(strat_df, 5000, 0.0005)
print(f'Num trades: {result.num_trades}')
print(f'Total return: {result.total_return:.2f}%')
