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







def soxl_s2_rsi_strategy(
    df: pd.DataFrame,
    rsi_low: float = 15.0,
    rsi_break: float = 30.0,
    pullback_bars: int = 5,
    pullback_pct: float = 0.03,
    tp_pct: float = 0.15,
    sl_pct: float = 0.20,
    req_profit_240: bool = True,
) -> pd.DataFrame:
    """
    SOXL Ver0.7 (S2 RSI 과매도) 반등 매매 전략
    - 과매도 감지: RSI < rsi_low + close < MA1920 + MA10 < MA50 < MA240 < MA960 역배열
    - 1차 반등: 저점 까지 깨지 않고 low > MA10 → is_rsi_ma10 = True
    - 2차 눈림목: high < MA10 뜯 수 계산, 반등 고점 기록
    - 진입: 눈림목 6봉 이상 + 직전 close < 고점*(1-pullback_pct) + close > MA10 + RSI > rsi_break
    """
    df = df.copy()


    # 필요 지표 확인
    required = ["RSI", "MA10", "MA50", "MA240", "MA960", "MA1920"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"S2 전략 필요 컬럼 누락: {missing}")


    c_arr = df["close"].values
    h_arr = df["high"].values
    l_arr = df["low"].values
    rsi_arr = df["RSI"].values
    ma10_arr = df["MA10"].values
    ma50_arr = df["MA50"].values
    ma240_arr = df["MA240"].values
    ma960_arr = df["MA960"].values
    ma1920_arr = df["MA1920"].values


    n = len(df)
    sig_arr = np.full(n, -1, dtype=int)
    reason_arr = np.full(n, "", dtype=object)


    in_pos = False
    avg_p = 0.0


    # S2 상태 기억
    is_rsi_low = False
    is_rsi_ma10 = False
    rsi_low_val = 0.0
    S2_low_count = 0
    S2_high_val = 0.0


    for i in range(n):
        c = c_arr[i]
        h = h_arr[i]
        l = l_arr[i]
        rsi = rsi_arr[i]
        ma10 = ma10_arr[i]
        ma50 = ma50_arr[i]
        ma240 = ma240_arr[i]
        ma960 = ma960_arr[i]
        ma1920 = ma1920_arr[i]


        if in_pos:
            exit_reason = ""
            if c >= avg_p * (1.0 + tp_pct):
                exit_reason = "S2익절"
            elif c <= avg_p * (1.0 - sl_pct):
                exit_reason = "S2손절"
            elif h > ma240 and ((not req_profit_240) or (c > avg_p)):
                exit_reason = "240익절"


            if exit_reason:
                in_pos = False
                avg_p = 0.0
                sig_arr[i] = -1
                reason_arr[i] = exit_reason
                # 상태 초기화
                is_rsi_low = False
                is_rsi_ma10 = False
                rsi_low_val = 0.0
                S2_low_count = 0
                S2_high_val = 0.0
            else:
                sig_arr[i] = 1
            continue


        # 과매도 감지
        if not is_rsi_low:
            if (
                not np.isnan(ma1920)
                and not np.isnan(ma10)
                and (rsi < rsi_low)
                and (c < ma1920)
                and (ma10 < ma50 < ma240 < ma960)
            ):
                is_rsi_low = True
                rsi_low_val = c
                # 반등 상태 초기화
                is_rsi_ma10 = False
                S2_low_count = 0
                S2_high_val = 0.0


        # 1차 반등 확인 (저점 까지 깨지 않고 전체가 10선 위)
        if is_rsi_low and not is_rsi_ma10:
            if l > ma10 and c >= rsi_low_val * 0.995:
                is_rsi_ma10 = True
                S2_low_count = 0
                S2_high_val = c


        # 2차 눈림목 카운트 (진입 전 상태)
        if is_rsi_ma10 and not in_pos:
            if h < ma10:
                S2_low_count += 1
            # 반등 고점 갱신 (눈림목 중에도 고점 업데이트)
            if c > S2_high_val:
                S2_high_val = c


            # 진입 조건
            prev_c = c_arr[i - 1] if i > 0 else c
            if (
                S2_low_count > pullback_bars
                and prev_c < S2_high_val * (1.0 - pullback_pct)
                and c > ma10
                and rsi > rsi_break
            ):
                in_pos = True
                avg_p = c
                sig_arr[i] = 1
                reason_arr[i] = "S2진입"
                # 진입 후 상태 초기화
                is_rsi_low = False
                is_rsi_ma10 = False
                rsi_low_val = 0.0
                S2_low_count = 0
                S2_high_val = 0.0
            else:
                sig_arr[i] = -1
        else:
            sig_arr[i] = -1


    df["signal"] = sig_arr
    df["position"] = df["signal"].diff().fillna(0)
    df["exit_reason"] = reason_arr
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





