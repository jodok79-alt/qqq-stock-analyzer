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
    rsi_low: float = 11.0,
    rsi_break: float = 30.0,
    pullback_bars: int = 5,
    pullback_pct: float = 0.03,
    tp_pct: float = 0.03,
    sl_pct: float = 0.05,
) -> pd.DataFrame:
    """
    SOXL Ver0.7 (S2 RSI 과매도) 반등 매매 전략 — 최적화 백테스팅 기준
    - 진입: 4단계 순차 통과 (과매돀 → 1차 반등 → 2차 눈림목 → 재도파)
    - 청산: +3% 지정가 익절 / -5% 지정가 손절 / 1봉 즉시 손절
    """
    df = df.copy()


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
    # 최근 10봉 최고가 미리 계산 (ta.highest(high, 10))
    rhigh_arr = np.full(n, np.nan, dtype=float)
    for i in range(n):
        window_start = max(0, i - 9)
        rhigh_arr[i] = np.nanmax(h_arr[window_start : i + 1])
    sig_arr = np.full(n, -1, dtype=int)
    reason_arr = np.full(n, "", dtype=object)
    exec_price_arr = np.full(n, np.nan, dtype=float)


    in_pos = False
    avg_p = 0.0
    entry_idx = -1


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
            duration = i - entry_idx
            exit_reason = ""
            exit_px = np.nan


            # 1봉 즉시 손절: 진입 다음 봉 고가가 평단가를 넘지 못함
            if duration == 1 and h < avg_p:
                exit_reason = "S2_1봉손절"
                exit_px = c  # 봉 마감 체결
            # 지정가 익절 (+3%) — 장중 고가가 도달하면 즉시 체결
            elif h >= avg_p * (1.0 + tp_pct):
                exit_reason = "S2_+3%익절"
                exit_px = avg_p * (1.0 + tp_pct)
            # 지정가 손절 (-5%) — 장중 저가가 도달하면 즉시 체결
            elif l <= avg_p * (1.0 - sl_pct):
                exit_reason = "S2_-5%손절"
                exit_px = avg_p * (1.0 - sl_pct)


            if exit_reason:
                in_pos = False
                avg_p = 0.0
                entry_idx = -1
                sig_arr[i] = -1
                reason_arr[i] = exit_reason
                exec_price_arr[i] = exit_px
                # 대기 상태 초기화
                is_rsi_low = False
                is_rsi_ma10 = False
                rsi_low_val = 0.0
                S2_low_count = 0
                S2_high_val = 0.0
            else:
                sig_arr[i] = 1
            continue


        # 1단계: 규단적 과매돀 감지 — 모든 진행 상태 반드시 리셋
        if (rsi < rsi_low) and (c < ma1920) and (ma10 < ma50 < ma240 < ma960):
            is_rsi_low = True
            rsi_low_val = l
            is_rsi_ma10 = False   # 기존 2단계 상태 리셋
            S2_high_val = 0.0     # 고점 리셋
            S2_low_count = 0


        # 저점 이탈 시 1·2단계 상태 모두 리셋 (핵심 수정 ①)
        if not np.isnan(rsi_low_val) and (l < rsi_low_val):
            is_rsi_low = False
            is_rsi_ma10 = False   # 누락 시 6건 추가 진입 발생
            S2_high_val = 0.0
            S2_low_count = 0


        # 2단계: 1차 반등 확인
        if is_rsi_low and (l > ma10):
            is_rsi_ma10 = True
            is_rsi_low = False


        # 3단계: 반드시 (high < ma10) 안에서만 카운트 및 고점 갱신 (핵심 수정 ②)
        if is_rsi_ma10 and (h < ma10):
            S2_low_count += 1
            if S2_high_val < rhigh_arr[i]:
                S2_high_val = rhigh_arr[i]


        # 4단계: 최종 진입
        if i > 0 and is_rsi_ma10 and (S2_low_count > 5) and (c > ma10) and (c_arr[i - 1] < S2_high_val * 0.97) and (rsi > 30.0):
            in_pos = True
            avg_p = c
            entry_idx = i
            sig_arr[i] = 1
            reason_arr[i] = "S2진입"
            exec_price_arr[i] = c
            # 진입 후 대기 상태 초기화
            is_rsi_low = False
            is_rsi_ma10 = False
            rsi_low_val = 0.0
            S2_low_count = 0
            S2_high_val = 0.0
        else:
            sig_arr[i] = -1


    df["signal"] = sig_arr
    df["position"] = df["signal"].diff().fillna(0)
    df["exit_reason"] = reason_arr
    df["exec_price"] = exec_price_arr
    return df




def soxl_s3_trend_strategy(
    df: pd.DataFrame,
    tp_pct: float = 0.03,
    sl_pct: float = 0.07,
) -> pd.DataFrame:
    """
    SOXL Ver0.7 (S3 상승 전환) 추세 추종형 스윙 전략
    - 진입: 장기 우상향(slope_1920>0) + 정배열 초입(ma50>ma240>ma480, ma480 하락) +
            240선 지지 눈림목(ma240<close<ma50) + s3_k 상승 + 2연속 양봉
    - 청산: 수익이탈/ 무조건 -7% 손절/ ma50하락이탈/ 흡보장 3%/ 단기 3% 지정가
    """
    df = df.copy()


    required = ["Slope_1920", "MA50", "MA240", "MA480", "MA1920",
                "MA480_Falling", "MA50_Falling", "S3_K", "Is_Two_Bulls"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"S3 전략 필요 컬럼 누락: {missing}")


    c_arr = df["close"].values
    h_arr = df["high"].values
    l_arr = df["low"].values
    ma50_arr = df["MA50"].values
    ma240_arr = df["MA240"].values
    ma480_arr = df["MA480"].values
    ma1920_arr = df["MA1920"].values
    slope1920_arr = df["Slope_1920"].values
    ma480_falling_arr = df["MA480_Falling"].values
    ma50_falling_arr = df["MA50_Falling"].values
    s3k_arr = df["S3_K"].values
    bulls_arr = df["Is_Two_Bulls"].values


    n = len(df)
    sig_arr = np.full(n, -1, dtype=int)
    reason_arr = np.full(n, "", dtype=object)
    exec_price_arr = np.full(n, np.nan, dtype=float)


    in_pos = False
    avg_p = 0.0
    entry_idx = -1


    # 보유 중 50선 아래 피벗 저점 카운트
    ma50_pvlow_count = 0


    for i in range(n):
        c = c_arr[i]
        h = h_arr[i]
        l = l_arr[i]
        ma50 = ma50_arr[i]
        ma240 = ma240_arr[i]
        ma480 = ma480_arr[i]
        ma1920 = ma1920_arr[i]
        slope1920 = slope1920_arr[i]
        ma480_falling = bool(ma480_falling_arr[i]) if not np.isnan(ma480_falling_arr[i]) else False
        ma50_falling = bool(ma50_falling_arr[i]) if not np.isnan(ma50_falling_arr[i]) else False
        s3k = s3k_arr[i]
        bulls = bulls_arr[i]


        # S3_K 상승 전환: 현재 > 직전
        s3k_rising = False
        if i > 0 and not np.isnan(s3k) and not np.isnan(s3k_arr[i - 1]):
            s3k_rising = s3k > s3k_arr[i - 1]


        if in_pos:
            duration = i - entry_idx
            exit_reason = ""
            exit_px = np.nan


            # 1. 수익 이탈: duration>20 & close>=avg_p*1.03 & ma50_falling & low<ma240
            if duration > 20 and c >= avg_p * (1.0 + tp_pct) and ma50_falling and l < ma240:
                exit_reason = "S3_수익이탈"
                exit_px = c
            # 2. 무조건 손절: close <= avg_p * 0.93
            elif c <= avg_p * (1.0 - sl_pct):
                exit_reason = "S3_손절(-7%)"
                exit_px = c
            # 3. 50선 하락 이탈: pvlow>=2 & close<ma50 & close>ma1920
            elif ma50_pvlow_count >= 2 and c < ma50 and c > ma1920:
                exit_reason = "S3_ma50하락"
                exit_px = c
            # 4. 흡보장 익절: 0 < slope_1920 < 0.05 & close >= avg_p * 1.03
            elif 0.0 < slope1920 < 0.05 and c >= avg_p * (1.0 + tp_pct):
                exit_reason = "S3_흡보3%"
                exit_px = c
            # 5. 단기 익절: duration<10 & high >= avg_p * 1.03 (지정가)
            elif duration < 10 and h >= avg_p * (1.0 + tp_pct):
                exit_reason = "S3_단기3%"
                exit_px = avg_p * (1.0 + tp_pct)


            if exit_reason:
                in_pos = False
                avg_p = 0.0
                entry_idx = -1
                sig_arr[i] = -1
                reason_arr[i] = exit_reason
                exec_price_arr[i] = exit_px
                ma50_pvlow_count = 0
            else:
                sig_arr[i] = 1
                # 보유 중 50선 아래 피벗 저점 카운트
                if c < ma50 and i >= 20 and i < n - 20:
                    window_start = max(0, i - 20)
                    window_end = min(n, i + 21)
                    is_pv_low = l_arr[i - 20] == np.min(l_arr[window_start:window_end])
                    if is_pv_low:
                        ma50_pvlow_count += 1
            continue


        # 진입 조건
        if (
            not np.isnan(slope1920) and slope1920 > 0.0
            and not np.isnan(ma50) and not np.isnan(ma240) and not np.isnan(ma480)
            and (ma50 > ma240 > ma480)
            and ma480_falling
            and (c < ma50)
            and (c > ma240)
            and s3k_rising
            and bool(bulls)
        ):
            in_pos = True
            avg_p = c
            entry_idx = i
            sig_arr[i] = 1
            reason_arr[i] = "S3진입"
            exec_price_arr[i] = c
            ma50_pvlow_count = 0
        else:
            sig_arr[i] = -1


    df["signal"] = sig_arr
    df["position"] = df["signal"].diff().fillna(0)
    df["exit_reason"] = reason_arr
    df["exec_price"] = exec_price_arr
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
    백테스팅을 실행합니다.
    - signal: 1=매수 유지, -1=청산/관망
    - exec_price 컬럼 존재 시 지정가 체결 반영
    - 데이터 종료 시 미청산 포지션은 강제 청산 기록
    """
    result = BacktestResult()
    df = df.copy().reset_index(drop=True)


    if "signal" not in df.columns or df.empty:
        result.equity_curve = pd.Series([initial_capital] * len(df), index=df.index)
        return result


    c_arr = df["close"].values
    ts_arr = df["ts_event"].values if "ts_event" in df.columns else df.index.values
    reason_arr = df["exit_reason"].values if "exit_reason" in df.columns else None
    exec_arr = df["exec_price"].values if "exec_price" in df.columns else None


    n = len(df)
    trades = []
    in_pos = False
    entry_price = 0.0
    entry_time = None
    entry_idx = -1
    position = 0


    # === Phase 1: 거래 내역 추출 ===
    for i in range(n):
        sig = df["signal"].iloc[i]


        if not in_pos and sig == 1:
            in_pos = True
            entry_idx = i
            entry_price = exec_arr[i] if exec_arr is not None and not np.isnan(exec_arr[i]) else c_arr[i]
            entry_time = ts_arr[i]
            position = 1 if long_only else 1


        elif in_pos and sig == -1:
            exit_price = exec_arr[i] if exec_arr is not None and not np.isnan(exec_arr[i]) else c_arr[i]
            pnl_pct = ((exit_price / entry_price) * (1 - commission) / (1 + commission) - 1.0) * 100


            trade = {
                "entry_time": entry_time,
                "exit_time": ts_arr[i],
                "entry_price": round(float(entry_price), 4),
                "exit_price": round(float(exit_price), 4),
                "position": position,
                "pnl_pct": round(float(pnl_pct), 2),
            }
            if reason_arr is not None:
                trade["reason"] = reason_arr[i]
            trades.append(trade)


            in_pos = False
            position = 0


    # 데이터 종료 시 미청산 포지션 강제 청산
    if in_pos:
        exit_price = c_arr[-1]
        pnl_pct = ((exit_price / entry_price) * (1 - commission) / (1 + commission) - 1.0) * 100
        trade = {
            "entry_time": entry_time,
            "exit_time": ts_arr[-1],
            "entry_price": round(float(entry_price), 4),
            "exit_price": round(float(exit_price), 4),
            "position": position,
            "pnl_pct": round(float(pnl_pct), 2),
            "reason": "강제청산(종료)",
        }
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


    # === Phase 2: 자본곱선 계산 ===
    has_exec = exec_arr is not None and trades


    if has_exec:
        # exec_price 지원: 거래 기반 자본곱선 (지정가 체결 반영)
        eq_arr = np.full(n, initial_capital, dtype=float)
        curr_cap = initial_capital
        trade_idx = 0


        for i in range(n):
            if trade_idx < len(trades):
                t = trades[trade_idx]
                et = pd.Timestamp(t["entry_time"])
                xt = pd.Timestamp(t["exit_time"])
                curr_t = pd.Timestamp(ts_arr[i])


                if curr_t > et and curr_t <= xt:
                    if curr_t == xt:
                        pnl_mult = (1 + t["pnl_pct"] / 100)
                        curr_cap *= pnl_mult
                        trade_idx += 1
                elif curr_t > xt:
                    trade_idx += 1


            eq_arr[i] = curr_cap


        result.equity_curve = pd.Series(eq_arr, index=df.index)
    else:
        # S1: 봉 마감 체결 (기존 방식)
        held_signal = df["signal"].replace(0, np.nan).ffill().fillna(-1)
        raw_signal = held_signal.shift(1).fillna(-1)
        df["pos_state"] = np.where(raw_signal > 0, 1, 0) if long_only else raw_signal


        df["returns"] = df["close"].pct_change().fillna(0)
        df["position_change"] = df["pos_state"].diff().abs().fillna(0)
        df["strategy_returns"] = df["pos_state"] * df["returns"] - df["position_change"] * commission
        result.equity_curve = initial_capital * (1 + df["strategy_returns"]).cumprod()


    final_value = result.equity_curve.iloc[-1]
    result.total_return = (final_value / initial_capital - 1) * 100


    years = _calc_years(df)
    result.annual_return = ((final_value / initial_capital) ** (1 / years) - 1) * 100


    bars_per_year = len(df) / years
    daily_rets = result.equity_curve.pct_change().fillna(0)
    if daily_rets.std() > 0:
        result.sharpe_ratio = (daily_rets.mean() / daily_rets.std()) * np.sqrt(bars_per_year)


    cummax = result.equity_curve.cummax()
    result.max_drawdown = ((result.equity_curve - cummax) / cummax).min() * 100


    return result





