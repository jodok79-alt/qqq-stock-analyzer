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
    """이동평균선 교차 전략 (Golden Cross / Death Cross)"""
    df = df.copy()
    ma_fast = df[f"MA{fast}"] if f"MA{fast}" in df.columns else df["close"].rolling(window=fast, min_periods=fast).mean()
    ma_slow = df[f"MA{slow}"] if f"MA{slow}" in df.columns else df["close"].rolling(window=slow, min_periods=slow).mean()
    df["signal"] = 0
    df.loc[ma_fast > ma_slow, "signal"] = 1
    df.loc[ma_fast < ma_slow, "signal"] = -1
    df["position"] = df["signal"].diff().fillna(0)
    return df




def rsi_strategy(df: pd.DataFrame, period: int = 14, overbought: float = 70, oversold: float = 30) -> pd.DataFrame:
    """RSI 반등 전략 (과매도 진입 후 과매수까지 포지션 유지)"""
    df = df.copy()
    if "RSI" in df.columns and period == 14:
        rsi = df["RSI"]
    else:
        delta = df["close"].diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
    df["signal"] = 0
    df.loc[rsi < oversold, "signal"] = 1
    df.loc[rsi > overbought, "signal"] = -1
    df["signal"] = df["signal"].replace(0, np.nan).ffill().fillna(-1)
    df["position"] = df["signal"].diff().fillna(0)
    return df




def bollinger_reversal_strategy(df: pd.DataFrame, period: int = 20, std_dev: float = 2.0) -> pd.DataFrame:
    """볼린저 밴드 평균 반등 전략 (하단 이탈 매수, 상단 돌파 매도까지 유지)"""
    df = df.copy()
    if "BB_Upper" in df.columns and "BB_Lower" in df.columns and period == 20 and std_dev == 2.0:
        bb_upper = df["BB_Upper"]
        bb_lower = df["BB_Lower"]
    else:
        ma = df["close"].rolling(window=period, min_periods=period).mean()
        std = df["close"].rolling(window=period, min_periods=period).std(ddof=0)
        bb_upper = ma + (std * std_dev)
        bb_lower = ma - (std * std_dev)
    df["signal"] = 0
    df.loc[df["close"] < bb_lower, "signal"] = 1
    df.loc[df["close"] > bb_upper, "signal"] = -1
    df["signal"] = df["signal"].replace(0, np.nan).ffill().fillna(-1)
    df["position"] = df["signal"].diff().fillna(0)
    return df




def macd_strategy(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD 골든/데드 크로스 전략"""
    df = df.copy()
    if "MACD" in df.columns and "MACD_Signal" in df.columns and (fast, slow, signal) == (12, 26, 9):
        macd_line = df["MACD"]
        sig_line = df["MACD_Signal"]
    else:
        ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
        ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        sig_line = macd_line.ewm(span=signal, adjust=False).mean()
    df["signal"] = 0
    df.loc[macd_line > sig_line, "signal"] = 1
    df.loc[macd_line < sig_line, "signal"] = -1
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
    SOXL Ver0.7 (S1 안정형) 역추세 반등 매매 전략
    - 진입: MA50 < MA240 < MA480 역배열, Slow Stoch(240,80,80) <= 20,
            종가 <= MA50*(1-ma50_gap), 종가 <= MA240*(1-ma240_gap),
            2연속 양봉, 종가 > 직전 피벗저점(20,20)*(1+pvlow_reb)
    - 청산: 익절(+tp_pct), 손절(-sl_pct), 또는 high > MA240 (req_profit_240=True 시 수익 구간 한정)
    """
    df = df.copy()


    # 필요 지표가 없으면 즉석 계산
    if "S1_K" not in df.columns or "Last_PvLow" not in df.columns or "MA480" not in df.columns:
        from indicators import add_soxl_s1_indicators
        df = add_soxl_s1_indicators(df, copy=False)


    c_arr = df["close"].values
    h_arr = df["high"].values
    ma50_arr = df["MA50"].values
    ma240_arr = df["MA240"].values
    ma480_arr = df["MA480"].values
    s1k_arr = df["S1_K"].values
    s1d_arr = df["S1_D"].values
    pvlow_arr = df["Last_PvLow"].values
    bulls_arr = df["Is_Two_Bulls"].values


    n = len(df)
    sig_arr = np.full(n, -1, dtype=int)
    reason_arr = np.full(n, "", dtype=object)


    in_pos = False
    avg_p = 0.0


    for i in range(n):
        c = c_arr[i]
        if in_pos:
            exit_reason = ""
            if c >= avg_p * (1.0 + tp_pct):
                exit_reason = "S1익절"
            elif c <= avg_p * (1.0 - sl_pct):
                exit_reason = "S1손절"
            elif h_arr[i] > ma240_arr[i] and ((not req_profit_240) or (c > avg_p)):
                exit_reason = "240익절"


            if exit_reason:
                in_pos = False
                avg_p = 0.0
                sig_arr[i] = -1
                reason_arr[i] = exit_reason
            else:
                sig_arr[i] = 1
        else:
            if (
                not np.isnan(ma480_arr[i])
                and not np.isnan(s1d_arr[i])
                and not np.isnan(pvlow_arr[i])
                and (ma50_arr[i] < ma240_arr[i] < ma480_arr[i])
                and (s1k_arr[i] <= 20.0)
                and (s1d_arr[i] <= 20.0)
                and (c <= ma50_arr[i] * (1.0 - ma50_gap))
                and (c <= ma240_arr[i] * (1.0 - ma240_gap))
                and bool(bulls_arr[i])
                and (c > pvlow_arr[i] * (1.0 + pvlow_reb))
            ):
                in_pos = True
                avg_p = c
                sig_arr[i] = 1
                reason_arr[i] = "S1진입"
            else:
                sig_arr[i] = -1


    df["signal"] = sig_arr
    df["position"] = df["signal"].diff().fillna(0)
    df["exit_reason"] = reason_arr
    return df




def _calc_years(df: pd.DataFrame) -> float:
    """ts_event 기준으로 실제 경과 연수를 정확히 계산합니다."""
    if "ts_event" in df.columns and len(df) > 1:
        secs = (pd.to_datetime(df["ts_event"].iloc[-1]) - pd.to_datetime(df["ts_event"].iloc[0])).total_seconds()
        return max(secs / (365.25 * 86400), 1e-6)
    return max(len(df) / (252 * 78), 1e-6)




def run_backtest(
    df: pd.DataFrame,
    initial_capital: float = 100000.0,
    commission: float = 0.001,
    long_only: bool = True,
) -> BacktestResult:
    """
    백테스팅을 실행합니다. (봉 마감 체결 기준)
    signal: 1=매수 유지, -1=청산/관망, 0=이전 상태 유지
    """
    result = BacktestResult()
    df = df.copy().reset_index(drop=True)


    if "signal" not in df.columns or df.empty:
        result.equity_curve = pd.Series([initial_capital] * len(df), index=df.index)
        return result


    held_signal = df["signal"].replace(0, np.nan).ffill().fillna(-1)
    raw_signal = held_signal.shift(1).fillna(-1)
    df["pos_state"] = np.where(raw_signal > 0, 1, 0) if long_only else raw_signal


    df["returns"] = df["close"].pct_change().fillna(0)
    df["position_change"] = df["pos_state"].diff().abs().fillna(0)
    df["strategy_returns"] = df["pos_state"] * df["returns"] - df["position_change"] * commission
    result.equity_curve = initial_capital * (1 + df["strategy_returns"]).cumprod()


    # 거래 내역 추출 (자본곡선과 동일한 진입/청산가 및 수수료 반영)
    pos_arr = df["pos_state"].values
    close_arr = df["close"].values
    ts_arr = df["ts_event"].values if "ts_event" in df.columns else df.index.values
    reason_arr = df["exit_reason"].values if "exit_reason" in df.columns else None


    trades = []
    in_pos = False
    entry_price = 0.0
    entry_time = None


    for i in range(1, len(df)):
        if not in_pos and pos_arr[i] > 0:
            in_pos = True
            entry_price = close_arr[i - 1]
            entry_time = ts_arr[i - 1]
        elif in_pos and pos_arr[i] == 0:
            exit_price = close_arr[i - 1]
            pnl_pct = ((exit_price / entry_price) * (1 - commission) / (1 + commission) - 1.0) * 100
            trade = {
                "entry_time": entry_time,
                "exit_time": ts_arr[i - 1],
                "entry_price": round(float(entry_price), 4),
                "exit_price": round(float(exit_price), 4),
                "position": 1,
                "pnl_pct": round(float(pnl_pct), 2),
            }
            if reason_arr is not None:
                trade["reason"] = reason_arr[i - 1]
            trades.append(trade)
            in_pos = False


    result.trades = trades
    result.num_trades = len(trades)


    if trades:
        pnls = [t["pnl_pct"] for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        result.win_rate = len(wins) / len(pnls) * 100
        result.avg_trade_return = float(np.mean(pnls))
        total_loss = abs(sum(losses))
        result.profit_factor = (sum(wins) / total_loss) if total_loss > 0 else float("inf")


    final_value = result.equity_curve.iloc[-1]
    result.total_return = (final_value / initial_capital - 1) * 100


    years = _calc_years(df)
    result.annual_return = ((final_value / initial_capital) ** (1 / years) - 1) * 100


    bars_per_year = len(df) / years
    strat_ret = df["strategy_returns"].dropna()
    if strat_ret.std() > 0:
        result.sharpe_ratio = (strat_ret.mean() / strat_ret.std()) * np.sqrt(bars_per_year)


    cummax = result.equity_curve.cummax()
    result.max_drawdown = ((result.equity_curve - cummax) / cummax).min() * 100


    return result




def buy_and_hold_backtest(df: pd.DataFrame, initial_capital: float = 100000.0) -> BacktestResult:
    """바이앤홀드(Buy & Hold) 전략의 백테스팅 결과를 반환합니다."""
    result = BacktestResult()
    df = df.copy().reset_index(drop=True)
    if df.empty:
        result.equity_curve = pd.Series(dtype=float)
        return result


    df["returns"] = df["close"].pct_change().fillna(0)
    result.equity_curve = initial_capital * (1 + df["returns"]).cumprod()


    final_value = result.equity_curve.iloc[-1]
    result.total_return = (final_value / initial_capital - 1) * 100


    years = _calc_years(df)
    result.annual_return = ((final_value / initial_capital) ** (1 / years) - 1) * 100


    bars_per_year = len(df) / years
    ret = df["returns"].dropna()
    if ret.std() > 0:
        result.sharpe_ratio = (ret.mean() / ret.std()) * np.sqrt(bars_per_year)


    cummax = result.equity_curve.cummax()
    result.max_drawdown = ((result.equity_curve - cummax) / cummax).min() * 100
    result.num_trades = 1


    return result
