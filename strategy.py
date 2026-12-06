import pandas as pd
import numpy as np
from typing import Dict, List


class BacktestResult:
    """백테스팅 결과를 저장하는 클래스."""
    def __init__(self):
        self.trades: List[Dict] = []
        self.equity_curve: pd.Series = None
        self.total_return: float = 0.0
        self.annual_return: float = 0.0
        self.sharpe_ratio: float = 0.0
        self.max_drawdown: float = 0.0
        self.win_rate: float = 0.0
        self.num_trades: int = 0
        self.avg_trade_return: float = 0.0
        self.profit_factor: float = 0.0


def ma_crossover_strategy(df: pd.DataFrame, fast: int = 20, slow: int = 50) -> pd.DataFrame:
    """이동평균선 교차 전략 (Golden Cross / Death Cross)
    - fast MA가 slow MA를 상햨 시 매수 (1)
    - fast MA가 slow MA를 하햨 시 매도 (-1)
    """
    df = df.copy()
    df[f"MA{fast}"] = df["close"].rolling(window=fast, min_periods=1).mean()
    df[f"MA{slow}"] = df["close"].rolling(window=slow, min_periods=1).mean()
    df["signal"] = 0
    df.loc[df[f"MA{fast}"] > df[f"MA{slow}"], "signal"] = 1   # 매수
    df.loc[df[f"MA{fast}"] < df[f"MA{slow}"], "signal"] = -1  # 매도
    # 포지션 전환 시점에만 신호 발생으로 변환
    df["position"] = df["signal"].diff().fillna(0)
    return df


def rsi_strategy(df: pd.DataFrame, period: int = 14, overbought: float = 70, oversold: float = 30) -> pd.DataFrame:
    """
    RSI 반등 전략
    - RSI < oversold 시 매수 (1)
    - RSI > overbought 시 매도 (-1)
    """
    df = df.copy()
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))
    df["signal"] = 0
    df.loc[df["RSI"] < oversold, "signal"] = 1
    df.loc[df["RSI"] > overbought, "signal"] = -1
    df["position"] = df["signal"].diff().fillna(0)
    return df


def bollinger_reversal_strategy(df: pd.DataFrame, period: int = 20, std_dev: float = 2.0) -> pd.DataFrame:
    """
    볼린저 밴드 평균 반등 전략
    - 종가가 하밴 이하 시 매수 (1)
    - 종가가 상밴 이상 시 매도 (-1)
    """
    df = df.copy()
    ma = df["close"].rolling(window=period, min_periods=1).mean()
    std = df["close"].rolling(window=period, min_periods=1).std()
    df["BB_Upper"] = ma + (std * std_dev)
    df["BB_Lower"] = ma - (std * std_dev)
    df["signal"] = 0
    df.loc[df["close"] < df["BB_Lower"], "signal"] = 1
    df.loc[df["close"] > df["BB_Upper"], "signal"] = -1
    df["position"] = df["signal"].diff().fillna(0)
    return df


def macd_strategy(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """
    MACD 실크/ 데드 크로스 전략
    - MACD가 Signal을 상햨 시 매수 (1)
    - MACD가 Signal을 하햨 시 매도 (-1)
    """
    df = df.copy()
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    df["MACD"] = ema_fast - ema_slow
    df["MACD_Signal"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    df["signal"] = 0
    df.loc[df["MACD"] > df["MACD_Signal"], "signal"] = 1
    df.loc[df["MACD"] < df["MACD_Signal"], "signal"] = -1
    df["position"] = df["signal"].diff().fillna(0)
    return df


def soxl_s1_stable_strategy(
    df: pd.DataFrame,
    ma50_gap: float = 0.02,
    ma240_gap: float = 0.06,
    pvlow_reb: float = 0.03,
    tp_pct: float = 0.15,
    sl_pct: float = 0.20,
    req_profit_240: bool = True,
) -> pd.DataFrame:
    """
    SOXL 안정형 Ver0.7 S1 전략 (롱온리)
    - 매수: MA50 이격 하락 + MA240 이격 하락 + 피벗저점 반등
    - 익절: tp_pct 달성 또는 (req_profit_240 시 수익구간에서 MA240 상향돌파)
    - 손절: slpct 손실
    """
    df = df.copy()
    n = len(df)
    df["signal"] = 0
    df["position"] = 0

    # 필요한 컬럼 확인
    if "MA50" not in df.columns or "MA240" not in df.columns:
        return df

    # 피벗 저점 계산 (최근 20봉 내 최저가)
    df["pivot_low"] = df["low"].rolling(window=20, min_periods=1).min()

    in_position = False
    entry_price = 0.0

    for i in range(1, n):
        close = df["close"].iloc[i]
        high = df["high"].iloc[i]
        low = df["low"].iloc[i]
        ma50 = df["MA50"].iloc[i]
        ma240 = df["MA240"].iloc[i]
        pivot = df["pivot_low"].iloc[i]

        if not in_position:
            # 매수 조건
            cond1 = close < ma50 * (1 - ma50_gap)          # MA50 이격 하락
            cond2 = close < ma240 * (1 - ma240_gap)        # MA240 이격 하락
            cond3 = close >= pivot * (1 + pvlow_reb)       # 피벗저점 반등
            if cond1 and cond2 and cond3:
                df.iloc[i, df.columns.get_loc("signal")] = 1
                df.iloc[i, df.columns.get_loc("position")] = 2
                in_position = True
                entry_price = close
        else:
            pnl = (close - entry_price) / entry_price
            # 익절 조건
            tp_hit = pnl >= tp_pct
            # 240익절: 수익 구간 + MA240 상향 돌파
            ma240_tp = False
            if req_profit_240 and pnl > 0 and close > ma240:
                ma240_tp = True
            # 손절
            sl_hit = pnl <= -sl_pct

            if tp_hit or ma240_tp or sl_hit:
                df.iloc[i, df.columns.get_loc("signal")] = -1
                df.iloc[i, df.columns.get_loc("position")] = -2
                in_position = False
                entry_price = 0.0

    return df


def run_backtest(df: pd.DataFrame, initial_capital: float = 100000.0, commission: float = 0.001, long_only: bool = True) -> BacktestResult:
    """
등락유 방식의 백테스팅을 실행합니다.
    데이터프레임은 'signal' 열을 포함해야 합니다 (1=매수, -1=매도, 0=포지션 없음).
    long_only=True 시 매도 신호를 매수 청산으로 처리합니다.
    """
    result = BacktestResult()
    df = df.copy()
    
    # 전략 신호가 없는 경우
    if "signal" not in df.columns:
        result.equity_curve = pd.Series([initial_capital] * len(df), index=df.index)
        return result
    
    # 일반화: 지속적인 포지션 유지
    raw_signal = df["signal"].shift(1).fillna(0)
    if long_only:
        # 매수(1) 또는 중립(0)
        df["position"] = raw_signal.apply(lambda x: 1 if x > 0 else 0)
    else:
        df["position"] = raw_signal
    
    # 등락율 계산
    df["returns"] = df["close"].pct_change().fillna(0)
    df["strategy_returns"] = df["position"] * df["returns"]
    
    # 수수료 계산 (포지션 변경 시)
    df["position_change"] = df["position"].diff().abs().fillna(0)
    df["commission_cost"] = df["position_change"] * commission
    df["strategy_returns"] = df["strategy_returns"] - df["commission_cost"]
    
    # 자본골선
    result.equity_curve = initial_capital * (1 + df["strategy_returns"]).cumprod()
    
    # 매매 내역 추출
    trades = []
    entry_idx = None
    entry_price = None
    position = 0
    
    for i, row in df.iterrows():
        current_pos = row["position"]
        
        if position == 0 and current_pos > 0:
            # 매수 진입
            entry_idx = i
            entry_price = row["close"]
            position = current_pos
        elif position > 0 and current_pos == 0:
            # 매수 청산
            if entry_price is not None:
                pnl = (row["close"] - entry_price) / entry_price
                trades.append({
                    "entry_time": df.loc[entry_idx, "ts_event"] if "ts_event" in df.columns else entry_idx,
                    "exit_time": row["ts_event"] if "ts_event" in df.columns else i,
                    "entry_price": entry_price,
                    "exit_price": row["close"],
                    "position": position,
                    "pnl_pct": pnl * 100,
                })
            position = 0
            entry_idx = None
            entry_price = None
    
    result.trades = trades
    result.num_trades = len(trades)
    
    if len(trades) > 0:
        pnls = [t["pnl_pct"] for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        result.win_rate = len(wins) / len(pnls) * 100 if pnls else 0
        result.avg_trade_return = np.mean(pnls) if pnls else 0
        total_profit = sum(wins) if wins else 0
        total_loss = abs(sum(losses)) if losses else 1e-9
        result.profit_factor = total_profit / total_loss
    
    # 총 수익률
    final_value = result.equity_curve.iloc[-1]
    result.total_return = (final_value - initial_capital) / initial_capital * 100
    
    # 연간 수익률 (전체 기간을 달로 산출)
    days = (df.index[-1] - df.index[0]).days if hasattr(df.index[-1], 'days') else len(df) / (252 * 78)
    years = max(days / 365, 1e-6)
    result.annual_return = ((final_value / initial_capital) ** (1 / years) - 1) * 100
    
    # 샤프 비율 (연간화 후 무위험 수익률 / 연간화 변동성)
    strategy_returns = df["strategy_returns"].dropna()
    if strategy_returns.std() > 0:
        result.sharpe_ratio = (strategy_returns.mean() * 252 * 78) / (strategy_returns.std() * np.sqrt(252 * 78))
    else:
        result.sharpe_ratio = 0
    
    # 최대 드로우다운
    cummax = result.equity_curve.cummax()
    drawdown = (result.equity_curve - cummax) / cummax
    result.max_drawdown = drawdown.min() * 100
    
    return result


def buy_and_hold_backtest(df: pd.DataFrame, initial_capital: float = 100000.0) -> BacktestResult:
    """버스앤홀드 전략의 백테스팅 결과를 반환합니다."""
    result = BacktestResult()
    df = df.copy()
    df["returns"] = df["close"].pct_change().fillna(0)
    result.equity_curve = initial_capital * (1 + df["returns"]).cumprod()
    
    final_value = result.equity_curve.iloc[-1]
    result.total_return = (final_value - initial_capital) / initial_capital * 100
    
    days = len(df) / (252 * 78)
    years = max(days / 365, 1e-6)
    result.annual_return = ((final_value / initial_capital) ** (1 / years) - 1) * 100
    
    returns = df["returns"].dropna()
    if returns.std() > 0:
        result.sharpe_ratio = (returns.mean() * 252 * 78) / (returns.std() * np.sqrt(252 * 78))
    
    cummax = result.equity_curve.cummax()
    drawdown = (result.equity_curve - cummax) / cummax
    result.max_drawdown = drawdown.min() * 100
    result.num_trades = 1
    
    return result
