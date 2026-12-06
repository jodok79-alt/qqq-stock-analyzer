import pandas as pd
from indicators import add_all_indicators
from strategy import soxl_s3_trend_strategy, run_backtest

df = pd.read_csv('/home/jodok79/stock/soxl-itch-20221105-20261204.ohlcv-5m.csv')
df['ts_event'] = pd.to_datetime(df['ts_event'])
df = df.sort_values('ts_event').reset_index(drop=True)
df = add_all_indicators(df)

bt_start = pd.Timestamp('2023-01-03', tz=df['ts_event'].min().tz)
df = df[df['ts_event'] >= bt_start].reset_index(drop=True)

print(f'Data shape: {df.shape}')
print(f'Slope_1920 NaN count: {df["Slope_1920"].isna().sum()}')
print(f'S3_K NaN count: {df["S3_K"].isna().sum()}')

strat_df = soxl_s3_trend_strategy(df)
buy_count = (strat_df['position'] == 2).sum()
sell_count = (strat_df['position'] == -2).sum()
print(f'Buy signals: {buy_count}')
print(f'Sell signals: {sell_count}')
print(f'Exit reasons: {strat_df["exit_reason"].value_counts().to_dict()}')

result = run_backtest(strat_df, 5000, 0.0005)
print(f'Num trades: {result.num_trades}')
print(f'Total return: {result.total_return:.2f}%')
print(f'Win rate: {result.win_rate:.1f}%')
print(f'MDD: {result.max_drawdown:.2f}%')
