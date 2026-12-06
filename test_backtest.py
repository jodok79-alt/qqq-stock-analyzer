import pandas as pd
from indicators import add_all_indicators
from strategy import (
    ma_crossover_strategy,
    rsi_strategy,
    bollinger_reversal_strategy,
    macd_strategy,
    run_backtest,
    buy_and_hold_backtest,
)

df = pd.read_csv('/tmp/qqq.csv')
df['ts_event'] = pd.to_datetime(df['ts_event'])
df = df.sort_values('ts_event').reset_index(drop=True)

# 최근 3개월 데이터로 제한
max_date = df['ts_event'].max()
df = df[df['ts_event'] >= max_date - pd.Timedelta(days=90)].reset_index(drop=True)
print(f'분석 데이터: {len(df)} 바, {df["ts_event"].min()} ~ {df["ts_event"].max()}')

# 지표 계산
df = add_all_indicators(df)
print(f'RSI 범위: {df["RSI"].min():.1f} ~ {df["RSI"].max():.1f}')
print(f'시작가: ${df["close"].iloc[0]:.2f} -> 종가: ${df["close"].iloc[-1]:.2f}')

# 백테스팅
strategies = {
    'MA 교차': lambda d: ma_crossover_strategy(d, 20, 50),
    'RSI 반등': lambda d: rsi_strategy(d, 14, 70, 30),
    '볼린저 반등': lambda d: bollinger_reversal_strategy(d, 20, 2.0),
    'MACD 크로스': lambda d: macd_strategy(d, 12, 26, 9),
}

bh = buy_and_hold_backtest(df, 100000)
print(f'\n버스앤홀드: 총수익률={bh.total_return:.2f}%, MDD={bh.max_drawdown:.2f}%')

for name, fn in strategies.items():
    sdf = fn(df)
    res = run_backtest(sdf, 100000, 0.001)
    print(f'{name}: 총수익률={res.total_return:.2f}%, 승률={res.win_rate:.1f}%, 거래={res.num_trades}회, MDD={res.max_drawdown:.2f}%')
