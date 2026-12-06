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
    df["signal"] = df["signal"].replace(0, np.nan).ffill().fillna(-1).astype(int)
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
        rsi = 100.0 - (100.0 / (1.0 + rs))
        rsi = np.where((avg_loss == 0) & (avg_gain > 0), 100.0, rsi)
        rsi = np.where((avg_gain == 0) & (avg_loss > 0), 0.0, rsi)
    df["signal"] = 0
    df.loc[rsi < oversold, "signal"] = 1
    df.loc[rsi > overbought, "signal"] = -1
    df["signal"] = df["signal"].replace(0, np.nan).ffill().fillna(-1).astype(int)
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
    df["signal"] = df["signal"].replace(0, np.nan).ffill().fillna(-1).astype(int)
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
    df["signal"] = df["signal"].replace(0, np.nan).ffill().fillna(-1).astype(int)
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
    """SOXL Ver0.7 (S1 안정형) 역추세 반등 매매 전략"""
    df = df.copy()
    if "S1_K" not in df.columns or "Last_PvLow" not in df.columns or "MA480" not in df.columns:
        from indicators import add_soxl_strategy_indicators
        df = add_soxl_strategy_indicators(df, copy=False)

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
    exec_price_arr = np.full(n, np.nan, dtype=float)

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
                exec_price_arr[i] = c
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
                exec_price_arr[i] = c
            else:
                sig_arr[i] = -1

    df["signal"] = sig_arr
    df["position"] = df["signal"].diff().fillna(0)
    df["exit_reason"] = reason_arr
    df["exec_price"] = exec_price_arr
    return df


def soxl_s2_rsi_strategy(
    df: pd.DataFrame,
    rsi_thresh: float = 11.0,
    tp_pct: float = 0.05,
    sl_pct: float = 0.05,
    use_1bar_stop: bool = True,
) -> pd.DataFrame:
    """
    SOXL S2 RSI 과매도 전략 (최적화 완료: RSI < 11, 지정가 +5%/-5%, 1봉 손절)
    - 저점 이탈 시 is_rsi_ma10 & S2_high_val 완전 초기화
    - S2_high_val은 반드시 3단계(high < MA10) 안에서만 갱신
    """
    df = df.copy()
    if "RSI_High_10" not in df.columns or "MA1920" not in df.columns:
        from indicators import add_soxl_strategy_indicators
        df = add_soxl_strategy_indicators(df, copy=False)

    o_arr = df["open"].values
    c_arr = df["close"].values
    h_arr = df["high"].values
    l_arr = df["low"].values
    ma10_arr = df["MA10"].values
    ma50_arr = df["MA50"].values
    ma240_arr = df["MA240"].values
    ma960_arr = df["MA960"].values
    ma1920_arr = df["MA1920"].values
    rsi_arr = df["RSI"].values
    rhigh_arr = df["RSI_High_10"].values

    n = len(df)
    sig_arr = np.full(n, -1, dtype=int)
    reason_arr = np.full(n, "", dtype=object)
    exec_price_arr = np.full(n, np.nan, dtype=float)

    in_pos = False
    avg_p = 0.0
    entry_idx = -1

    is_rsi_low = False
    is_rsi_ma10 = False
    rsi_low_val = np.nan
    s2_low_cout = 0
    s2_high_val = 0.0

    for i in range(n):
        o, c, h, l = o_arr[i], c_arr[i], h_arr[i], l_arr[i]

        if in_pos:
            duration = i - entry_idx
            exit_price = np.nan
            exit_reason = ""

            # 1) 장중 지정가 익절/손절 (진입 다음 봉부터 활성)
            if duration >= 1:
                stop_p = avg_p * (1.0 - sl_pct)
                limit_p = avg_p * (1.0 + tp_pct)
                if o <= stop_p:
                    exit_price = o
                    exit_reason = f"S2손절(-{int(sl_pct*100)}%)"
                elif o >= limit_p:
                    exit_price = o
                    exit_reason = f"S2익절(+{int(tp_pct*100)}%)"
                elif l <= stop_p:
                    exit_price = stop_p
                    exit_reason = f"S2손절(-{int(sl_pct*100)}%)"
                elif h >= limit_p:
                    exit_price = limit_p
                    exit_reason = f"S2익절(+{int(tp_pct*100)}%)"

            # 2) 1봉 즉시 손절
            if not exit_reason and use_1bar_stop and (duration == 1) and (h < avg_p):
                exit_price = c
                exit_reason = "S2_1봉손절"

            if exit_reason:
                in_pos = False
                avg_p = 0.0
                entry_idx = -1
                sig_arr[i] = -1
                reason_arr[i] = exit_reason
                exec_price_arr[i] = exit_price
            else:
                sig_arr[i] = 1

            # 보유 중 상태 초기화
            is_rsi_low = False
            is_rsi_ma10 = False
            s2_high_val = 0.0
            s2_low_cout = 0
        else:
            if not np.isnan(ma1920_arr[i]) and not np.isnan(rsi_arr[i]):
                # 1단계: 극단적 과매도 감지
                if (rsi_arr[i] < rsi_thresh) and (c < ma1920_arr[i]) and (ma10_arr[i] < ma50_arr[i] < ma240_arr[i] < ma960_arr[i]):
                    is_rsi_low = True
                    rsi_low_val = l
                    is_rsi_ma10 = False
                    s2_high_val = 0.0
                    s2_low_cout = 0

                # 저점 이탈 시 전체 리셋
                if not np.isnan(rsi_low_val) and (l < rsi_low_val):
                    is_rsi_low = False
                    is_rsi_ma10 = False
                    s2_high_val = 0.0
                    s2_low_cout = 0

                # 2단계: 1차 반등 (MA10 안착)
                if is_rsi_low and (l > ma10_arr[i]):
                    is_rsi_ma10 = True
                    is_rsi_low = False

                # 3단계: 2차 눌림목 카운트 및 반등 고점 갱신 (반드시 high < MA10 내부)
                if is_rsi_ma10 and (h < ma10_arr[i]):
                    s2_low_cout += 1
                    if s2_high_val < rhigh_arr[i]:
                        s2_high_val = rhigh_arr[i]

                # 4단계: 최종 진입
                if i > 0 and is_rsi_ma10 and (s2_low_cout > 5) and (c > ma10_arr[i]) and (c_arr[i - 1] < s2_high_val * 0.97) and (rsi_arr[i] > 30.0):
                    in_pos = True
                    avg_p = c
                    entry_idx = i
                    sig_arr[i] = 1
                    reason_arr[i] = "S2진입"
                    exec_price_arr[i] = c
                    is_rsi_ma10 = False
                    s2_high_val = 0.0
                    s2_low_cout = 0
                else:
                    sig_arr[i] = -1
            else:
                sig_arr[i] = -1

    df["signal"] = sig_arr
    df["position"] = df["signal"].diff().fillna(0)
    df["exit_reason"] = reason_arr
    df["exec_price"] = exec_price_arr
    return df


def soxl_s3_trend_strategy(
    df: pd.DataFrame,
    sl_pct: float = 0.07,
) -> pd.DataFrame:
    """
    SOXL S3 상승 전환 전략 (최적화 완료: 무조건 -7% 손절, 각도 Degree 기반 slope_1920, 정확한 crossunder)
    """
    df = df.copy()
    if "S2_K_Rising" not in df.columns or "Slope_1920" not in df.columns:
        from indicators import add_soxl_strategy_indicators
        df = add_soxl_strategy_indicators(df, copy=False)

    o_arr = df["open"].values
    c_arr = df["close"].values
    h_arr = df["high"].values
    ma50_arr = df["MA50"].values
    ma240_arr = df["MA240"].values
    ma480_arr = df["MA480"].values
    ma1920_arr = df["MA1920"].values
    s2k_ris = df["S2_K_Rising"].values
    ma50_fal = df["MA50_Falling"].values
    ma480_fal = df["MA480_Falling"].values
    two_bulls = df["Is_Two_Bulls"].values
    slp1920 = df["Slope_1920"].values
    pvlow_arr = df["PvLow_Point"].values
    ma50_s20 = df["MA50_Shift20"].values
    cu_l_240 = df["CU_Low_MA240"].values
    cu_c_50 = df["CU_Close_MA50"].values

    n = len(df)
    sig_arr = np.full(n, -1, dtype=int)
    reason_arr = np.full(n, "", dtype=object)
    exec_price_arr = np.full(n, np.nan, dtype=float)

    in_pos = False
    avg_p = 0.0
    entry_idx = -1

    last_pvlow_val = np.nan
    ma50_pvlow_cout = 0
    limit_active = False
    limit_price = 0.0
    limit_reason = ""

    for i in range(n):
        o_v, c_v, h_v = o_arr[i], c_arr[i], h_arr[i]

        # 피벗 저점 카운터 갱신
        if not np.isnan(pvlow_arr[i]):
            pvl = pvlow_arr[i]
            if in_pos:
                if not np.isnan(last_pvlow_val):
                    if (pvl < ma50_s20[i]) and (pvl > last_pvlow_val * 1.01):
                        ma50_pvlow_cout += 1
                    if pvl < last_pvlow_val:
                        ma50_pvlow_cout = 0
            else:
                ma50_pvlow_cout = 0
            last_pvlow_val = pvl

        if in_pos:
            duration = i - entry_idx
            exit_price = np.nan
            exit_reason = ""

            if limit_active and duration >= 1:
                if o_v >= limit_price:
                    exit_price = o_v
                    exit_reason = limit_reason
                elif h_v >= limit_price:
                    exit_price = limit_price
                    exit_reason = limit_reason

            if not exit_reason:
                if (duration > 20) and (c_v >= avg_p * 1.03) and bool(ma50_fal[i]) and bool(cu_l_240[i]):
                    exit_price = c_v
                    exit_reason = "S3수익이탈"
                elif c_v <= avg_p * (1.0 - sl_pct):
                    exit_price = c_v
                    exit_reason = f"S3손절(-{int(sl_pct*100)}%)"
                elif (ma50_pvlow_cout >= 2) and bool(cu_c_50[i]) and (c_v > ma1920_arr[i]):
                    exit_price = c_v
                    exit_reason = "S3_ma50하락"
                else:
                    if (duration < 10) and (h_v >= avg_p * 1.03):
                        limit_active = True
                        limit_price = avg_p * 1.03
                        limit_reason = "S3_단기3%"
                    elif (slp1920[i] > 0.0) and (slp1920[i] < 0.05) and (c_v >= avg_p * 1.03):
                        limit_active = True
                        limit_price = avg_p * 1.03
                        limit_reason = "S3_횡보3%"

            if exit_reason:
                in_pos = False
                avg_p = 0.0
                entry_idx = -1
                limit_active = False
                ma50_pvlow_cout = 0
                sig_arr[i] = -1
                reason_arr[i] = exit_reason
                exec_price_arr[i] = exit_price
            else:
                sig_arr[i] = 1
        else:
            if (
                not np.isnan(slp1920[i])
                and bool(s2k_ris[i])
                and bool(ma480_fal[i])
                and (ma50_arr[i] > ma240_arr[i] > ma480_arr[i])
                and bool(two_bulls[i])
                and (c_v < ma50_arr[i])
                and (c_v > ma240_arr[i])
                and (slp1920[i] > 0.0)
            ):
                in_pos = True
                avg_p = c_v
                entry_idx = i
                limit_active = False
                ma50_pvlow_cout = 0
                sig_arr[i] = 1
                reason_arr[i] = "S3진입"
                exec_price_arr[i] = c_v
            else:
                sig_arr[i] = -1

    df["signal"] = sig_arr
    df["position"] = df["signal"].diff().fillna(0)
    df["exit_reason"] = reason_arr
    df["exec_price"] = exec_price_arr
    return df


def _calc_years(df: pd.DataFrame) -> float:
    """ts_event 기준으로 실제 경과 연수를 정확히 계산합니다."""
    if "ts_event" in df.columns and len(df) > 1:
        secs = (pd.to_datetime(df["ts_event"].iloc[-1]) - pd.to_datetime(df["ts_event"].iloc[0])).total_seconds()
        return max(secs / (365.25 * 86400), 1e-6)
    return max(len(df) / (252 * 78), 1e-6)


def run_backtest(
    df: pd.DataFrame,
    initial_capital: float = 5000.0,
    commission: float = 0.0005,
    long_only: bool = True,
) -> BacktestResult:
    """
    백테스팅을 실행합니다.
    - exec_price 컬럼이 있으면 장중 지정가(limit/stop) 체결가를 정확히 반영
    - 없으면 봉 마감(close) 기준 체결
    """
    result = BacktestResult()
    df = df.copy().reset_index(drop=True)

    if "signal" not in df.columns or df.empty:
        result.equity_curve = pd.Series([initial_capital] * len(df), index=df.index)
        return result

    sig_arr = df["signal"].replace(0, np.nan).ffill().fillna(-1).values
    close_arr = df["close"].values
    ts_arr = df["ts_event"].values if "ts_event" in df.columns else df.index.values
    reason_arr = df["exit_reason"].values if "exit_reason" in df.columns else None
    exec_arr = df["exec_price"].values if "exec_price" in df.columns else None

    n = len(df)
    eq_curve = np.empty(n, dtype=float)
    trades: List[Dict] = []

    capital = float(initial_capital)
    shares = 0.0
    entry_price = 0.0
    entry_time = None
    in_pos = False

    for i in range(n):
        sig = sig_arr[i]
        c = close_arr[i]
        ex_p = exec_arr[i] if (exec_arr is not None and not np.isnan(exec_arr[i])) else c

        if not in_pos and sig > 0:
            # 매수 진입
            entry_price = ex_p
            entry_time = ts_arr[i]
            shares = (capital * (1.0 - commission)) / entry_price
            in_pos = True
        elif in_pos and sig <= 0:
            # 매도 청산
            exit_price = ex_p
            exit_val = shares * exit_price * (1.0 - commission)
            pnl_pct = (exit_val / capital - 1.0) * 100.0
            trade = {
                "entry_time": entry_time,
                "exit_time": ts_arr[i],
                "entry_price": round(float(entry_price), 4),
                "exit_price": round(float(exit_price), 4),
                "position": 1,
                "pnl_pct": round(float(pnl_pct), 2),
            }
            if reason_arr is not None:
                trade["reason"] = reason_arr[i]
            trades.append(trade)
            capital = exit_val
            shares = 0.0
            in_pos = False

        eq_curve[i] = capital if not in_pos else shares * c

    result.equity_curve = pd.Series(eq_curve, index=df.index)
    result.trades = trades
    result.num_trades = len(trades)

    if trades:
        pnls = [t["pnl_pct"] for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        result.win_rate = len(wins) / len(pnls) * 100.0
        result.avg_trade_return = float(np.mean(pnls))
        total_loss = abs(sum(losses))
        result.profit_factor = (sum(wins) / total_loss) if total_loss > 0 else float("inf")

    final_value = result.equity_curve.iloc[-1]
    result.total_return = (final_value / initial_capital - 1.0) * 100.0

    years = _calc_years(df)
    result.annual_return = ((final_value / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    bars_per_year = len(df) / years
    eq_ret = result.equity_curve.pct_change().dropna()
    if eq_ret.std() > 0:
        result.sharpe_ratio = (eq_ret.mean() / eq_ret.std()) * np.sqrt(bars_per_year)

    cummax = result.equity_curve.cummax()
    result.max_drawdown = ((result.equity_curve - cummax) / cummax).min() * 100.0

    return result


def buy_and_hold_backtest(df: pd.DataFrame, initial_capital: float = 5000.0) -> BacktestResult:
    """바이앤홀드(Buy & Hold) 전략의 백테스팅 결과를 반환합니다."""
    result = BacktestResult()
    df = df.copy().reset_index(drop=True)
    if df.empty:
        result.equity_curve = pd.Series(dtype=float)
        return result

    df["returns"] = df["close"].pct_change().fillna(0)
    result.equity_curve = initial_capital * (1 + df["returns"]).cumprod()

    final_value = result.equity_curve.iloc[-1]
    result.total_return = (final_value / initial_capital - 1.0) * 100.0

    years = _calc_years(df)
    result.annual_return = ((final_value / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    bars_per_year = len(df) / years
    ret = df["returns"].dropna()
    if ret.std() > 0:
        result.sharpe_ratio = (ret.mean() / ret.std()) * np.sqrt(bars_per_year)

    cummax = result.equity_curve.cummax()
    result.max_drawdown = ((result.equity_curve - cummax) / cummax).min() * 100.0
    result.num_trades = 1

    return result
