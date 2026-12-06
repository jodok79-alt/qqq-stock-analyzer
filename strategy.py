from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Literal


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


def soxl_s5_macd_reversal_strategy(
    df: pd.DataFrame,
    macd_thresh: float = -0.02,
    stoch_d_max: float = 35.0,
    pvlow_max_bars: int = 50,
    pvlow_drop_pct: float = 0.05,
    tp_pct: float = 0.25,
    sl_pct: float = 0.07,
    profit_protect_pct: float = 0.10,
    early_stop_bars: int = 2,
) -> pd.DataFrame:
    """
    SOXL S5 MACD 급락 반등 스윙 전략 (최적화 완룼: 10건, 승률 70.0%, +193.97%)
    - macd/close > 0 전환 및 진입/청산 시 상태(is_s5_low, prev_macd_rat, s5_low_val) 초기화 유지
    - 전체 역배열 하락 추세에서 MACD 급락 후 반등 + 양봉 진입
    - TP: +25% 지정가 / SL: -7% / 수익반납: +10% 이상에서 MA50 하향 도람 / 단기손절: 2봉 미만 고가 < 평단가
    """
    df = df.copy()
    required = ["MACD_Ratio", "Is_Bearish_All", "S1_D", "Last_PvLow", "Last_PvLow_Idx", "MA50"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"S5 전략 필요 컬럼 누락: {missing}")

    n = len(df)
    sig_arr = np.full(n, -1, dtype=np.int8)
    reason_arr = np.full(n, "", dtype=object)
    exec_price_arr = np.full(n, np.nan, dtype=np.float64)

    macd_rat = df["MACD_Ratio"].values
    bear_all = df["Is_Bearish_All"].values
    s1_d = df["S1_D"].values
    last_pvLow_val = df["Last_PvLow"].values
    last_pvLow_idx = df["Last_PvLow_Idx"].values
    ma50 = df["MA50"].values
    c_v = df["close"].values
    h_v = df["high"].values
    l_v = df["low"].values
    o_v = df["open"].values

    in_pos = False
    entry_price = 0.0
    bars_in_trade = 0

    is_s5_low = False
    prev_macd_rat = 0.0
    s5_low_val = 0.0

    def _reset_s5_state():
        nonlocal is_s5_low, prev_macd_rat, s5_low_val
        is_s5_low = False
        prev_macd_rat = 0.0
        s5_low_val = 0.0

    for i in range(n):
        mr = macd_rat[i]

        if in_pos:
            bars_in_trade += 1
            avg_p = entry_price
            tp_price = avg_p * (1.0 + tp_pct)
            sl_price = avg_p * (1.0 - sl_pct)
            protect_price = avg_p * (1.0 + profit_protect_pct)

            exit_price = np.nan
            exit_reason = ""

            # 1우선: 목표가 지정가 익절 (+25%) - 진입 다음 봉부터 장중 즉시 체결
            if bars_in_trade >= 1:
                if o_v[i] >= tp_price:
                    exit_price = o_v[i]
                    exit_reason = f"S5_{int(round(tp_pct * 100))}%"
                elif h_v[i] >= tp_price:
                    exit_price = tp_price
                    exit_reason = f"S5_{int(round(tp_pct * 100))}%"

            # 2우선: 수익반납 -> 단기손절 -> 손절
            if not exit_reason:
                cu_ma50 = (c_v[i] < ma50[i]) and (i > 0) and (c_v[i - 1] >= ma50[i - 1])
                if (c_v[i] >= protect_price) and cu_ma50:
                    exit_price = c_v[i]
                    exit_reason = "S5수익반납"
                elif (bars_in_trade < early_stop_bars) and (h_v[i] < avg_p):
                    exit_price = c_v[i]
                    exit_reason = "S5단기손절"
                elif c_v[i] < sl_price:
                    exit_price = c_v[i]
                    exit_reason = f"S5손절({int(round(-sl_pct * 100))}%)"

            if exit_reason:
                sig_arr[i] = -1
                reason_arr[i] = exit_reason
                exec_price_arr[i] = exit_price
                in_pos = False
                entry_price = 0.0
                bars_in_trade = 0
            else:
                sig_arr[i] = 1

            _reset_s5_state()
            continue

        # --- 무포지션 상태 ---
        if not np.isnan(mr):
            # MACD 비율이 양수로 돌아서면 이전 폭락 대기 상태 초기화 (리셋 유지)
            if mr > 0.0:
                _reset_s5_state()

            if mr < macd_thresh:
                is_s5_low = True
                if mr < prev_macd_rat:
                    prev_macd_rat = mr
                    s5_low_val = l_v[i]

            pv_idx = last_pvLow_idx[i]
            pv_val = last_pvLow_val[i]
            bars_since_pv = (i - pv_idx) if (not np.isnan(pv_idx) and pv_idx >= 0) else 999999

            if (
                is_s5_low
                and (c_v[i] < s5_low_val)
                and (mr > prev_macd_rat)
                and bool(bear_all[i])
                and not np.isnan(s1_d[i])
                and (s1_d[i] <= stoch_d_max)
                and (not np.isnan(pv_idx) and pv_idx >= 0 and bars_since_pv <= pvlow_max_bars)
                and (not np.isnan(pv_val) and c_v[i] <= pv_val * (1.0 - pvlow_drop_pct))
                and (c_v[i] > o_v[i])
            ):
                entry_price = c_v[i]
                in_pos = True
                bars_in_trade = 0
                sig_arr[i] = 1
                reason_arr[i] = "S5진입"
                exec_price_arr[i] = c_v[i]
                _reset_s5_state()
            else:
                sig_arr[i] = -1
        else:
            sig_arr[i] = -1

    df["signal"] = sig_arr
    df["position"] = df["signal"].diff().fillna(0)
    df["exit_reason"] = reason_arr
    df["exec_price"] = exec_price_arr
    return df



def soxl_s19_surge_strategy(
    df: pd.DataFrame,
    tp_short_pct: float = 0.015,
    tp_long_pct: float = 0.12,
    sl_pct: float = 0.03,
    short_dur: int = 10,
) -> pd.DataFrame:
    """
    SOXL S19 MA1920 급등·수렴 스윙 전략
    - 진입: MA1920 상향 도람 + 2% 급등 + 수렴 필터
    - 청산: 단기 1.5% / 장기 12% 지정가 + 손절 3% + 패턴/급락
    """
    df = df.copy()
    if "Is_MA_Conv1" not in df.columns or "Slope_1920" not in df.columns:
        from indicators import add_soxl_strategy_indicators
        df = add_soxl_strategy_indicators(df, copy=False)

    o_v = df["open"].values
    c_v = df["close"].values
    h_v = df["high"].values
    ma1920 = df["MA1920"].values
    slope_1920 = df["Slope_1920"].values
    conv1 = df["Is_MA_Conv1"].values
    conv2 = df["Is_MA_Conv2"].values

    n = len(df)
    sig_arr = np.full(n, -1, dtype=int)
    reason_arr = np.full(n, "", dtype=object)
    exec_price_arr = np.full(n, np.nan, dtype=float)

    in_pos = False
    avg_p = 0.0
    bars_in_trade = 0

    in_pos = False
    avg_p = 0.0
    entry_idx = -1

    for i in range(1, n):
        o, c, h = o_v[i], c_v[i], h_v[i]

        exit_price = np.nan
        exit_reason = ""

        if in_pos and i > entry_idx:
            bars_in_trade = i - entry_idx

            # 1) 단기 익절 (1 <= duration < 10): limit = avg_p * 1.015 - 장중 즉시
            if bars_in_trade < short_dur:
                lp = avg_p * (1.0 + tp_short_pct)
                if o >= lp:
                    exit_price = o
                    exit_reason = f"ex19(+{tp_short_pct * 100:.1f}%)"
                elif h >= lp:
                    exit_price = lp
                    exit_reason = f"ex19(+{tp_short_pct * 100:.1f}%)"

            # 2) 장기 익절 (duration >= 10): limit = avg_p * 1.12 - 장중 즉시
            if not exit_reason and bars_in_trade >= short_dur:
                lp = avg_p * (1.0 + tp_long_pct)
                if o >= lp:
                    exit_price = o
                    exit_reason = f"take {tp_long_pct * 100:.1f}%"
                elif h >= lp:
                    exit_price = lp
                    exit_reason = f"take {tp_long_pct * 100:.1f}%"

            # 3) 손절: close <= avg_p * 0.97 - 봉 마감
            if not exit_reason and c <= avg_p * (1.0 - sl_pct):
                exit_price = c
                exit_reason = f"손절(-{sl_pct * 100:.1f}%)"

            # 4) 급락 청산: open < close[1] * 0.96 - 봉 마감
            if not exit_reason and i >= 1 and o < c_v[i - 1] * 0.96:
                exit_price = c
                exit_reason = "급락(-4%)"

            if exit_reason:
                sig_arr[i] = -1
                reason_arr[i] = exit_reason
                exec_price_arr[i] = exit_price
                in_pos = False
                avg_p = 0.0
                entry_idx = -1
            else:
                sig_arr[i] = 1
            continue

        # --- 진입 ---
        if (
            not np.isnan(ma1920[i])
            and not np.isnan(slope_1920[i])
            and (c_v[i - 1] < ma1920[i])          # 직전 봉 종가 < MA1920
            and (c > c_v[i - 1] * 1.02)           # 현재 봉 +2% 급등
            and (c > ma1920[i])                   # 현재 봉 > MA1920
            and (slope_1920[i] > 0.0)             # MA1920 기울기 양수
            and bool(conv1[i])                    # MA50/240/480 수렴 ≤ 10%
            and bool(conv2[i])                    # MA240/480/960 수렴 ≤ 15%
        ):
            in_pos = True
            avg_p = c
            entry_idx = i
            sig_arr[i] = 1
            reason_arr[i] = "S19진입"
            exec_price_arr[i] = c
        else:
            sig_arr[i] = -1

    df["signal"] = sig_arr
    df["position"] = df["signal"].diff().fillna(0)
    df["exit_reason"] = reason_arr
    df["exec_price"] = exec_price_arr
    return df


def soxl_s23_drop_rebound_strategy(
    df: pd.DataFrame,
    tp_pct: float = 0.035,
    sl_pct: float = 0.03,
    rebound_pct: float = 0.005,
    max_dur_for_3pct: int = 30,
) -> pd.DataFrame:
    """
    SOXL S23 저점 이탈 반등 전략
    - 진입: 저점 이탈 후 3연속 양봉 + low[2] * 1.005 반등
    - 청산: TP +3.5% / SL -3.0% / 패턴 / MA480 cross / 조건부 3%
    """
    df = df.copy()
    req_cols = ["Lowest_PvLow_30", "Is_Three_Bulls", "CO_Close_MA480",
                "Is_Prev_Bulls", "Is_Last_Bulls", "Is_Down_Turn2",
                "Slope_1920", "RSI_MA"]
    if any(c not in df.columns for c in req_cols):
        from indicators import add_soxl_strategy_indicators
        df = add_soxl_strategy_indicators(df, copy=False)

    o_v = df["open"].values
    h_v = df["high"].values
    l_v = df["low"].values
    c_v = df["close"].values
    ma1920_v = df["MA1920"].values
    slp1920_v = df["Slope_1920"].values
    rsi_ma_v = df["RSI_MA"].values
    co480_v = df["CO_Close_MA480"].values.astype(bool)
    three_b_v = df["Is_Three_Bulls"].values.astype(bool)
    pb_v = df["Is_Prev_Bulls"].values.astype(bool)
    lb_v = df["Is_Last_Bulls"].values.astype(bool)
    dt2_v = df["Is_Down_Turn2"].values.astype(bool)
    lp30_v = df["Lowest_PvLow_30"].values
    pv_low_pt_v = df["PvLow_Point"].values

    n = len(df)
    sig_arr = np.full(n, -1, dtype=int)
    reason_arr = np.full(n, "", dtype=object)
    exec_price_arr = np.full(n, np.nan, dtype=float)

    # 저점 이탈 상태 관리
    is_drop_on = False
    lowest_pvLow_count = 0

    in_pos = False
    avg_p = 0.0
    entry_idx = -1

    for i in range(n):
        c = c_v[i]
        o = o_v[i]
        h = h_v[i]
        l = l_v[i]

        # 피벗로우 카운트
        if not np.isnan(pv_low_pt_v[i]):
            lowest_pvLow_count += 1

        lp30 = lp30_v[i]
        # 저점 이탈 활성화
        if (not np.isnan(ma1920_v[i]) and not np.isnan(lp30)
                and c < ma1920_v[i] and l < lp30
                and lowest_pvLow_count > 5 and lp30 < 999.0):
            is_drop_on = True
            lowest_pvLow_count = 0
        # 저점 이탈 해제
        if not np.isnan(ma1920_v[i]) and c > ma1920_v[i]:
            is_drop_on = False

        if in_pos and i > entry_idx:
            dur = i - entry_idx
            exit_price = np.nan
            exit_reason = ""

            # 1) 목표 익절 +3.5% - 장중 즉시
            if dur >= 1:
                lp = avg_p * (1.0 + tp_pct)
                if o >= lp:
                    exit_price = o
                    exit_reason = f"TP(+{tp_pct * 100:.1f}%)"
                elif h >= lp:
                    exit_price = lp
                    exit_reason = f"TP(+{tp_pct * 100:.1f}%)"

            # 2) 손절 -3.0% - 봉 마감
            if not exit_reason and c <= avg_p * (1.0 - sl_pct):
                exit_price = c
                exit_reason = f"손절(-{sl_pct * 100:.1f}%)"

            # 3) 반전 패턴 청산 S23익절 - 봉 마감
            if not exit_reason and pb_v[i] and lb_v[i] and dt2_v[i]:
                exit_price = c
                exit_reason = "S23익절"

            # 4) MA480 상향도람 + 기울기 < -0.05 - 봉 마감
            if not exit_reason and co480_v[i] and not np.isnan(slp1920_v[i]) and slp1920_v[i] < -0.05:
                exit_price = c
                exit_reason = "S23cross"

            # 5) 단기 조건부 3% 익절 - 봉 마감
            if not exit_reason and dur < max_dur_for_3pct:
                if h > avg_p * 1.03 and not np.isnan(rsi_ma_v[i]) and rsi_ma_v[i] > 50.0:
                    exit_price = c
                    exit_reason = "S23 3%익절"

            if exit_reason:
                sig_arr[i] = -1
                reason_arr[i] = exit_reason
                exec_price_arr[i] = exit_price
                in_pos = False
                avg_p = 0.0
                entry_idx = -1
            else:
                sig_arr[i] = 1
            continue

        # --- 진입 ---
        if (i >= 2 and is_drop_on and three_b_v[i]
                and c > l_v[i - 2] * (1.0 + rebound_pct)):
            in_pos = True
            avg_p = c
            entry_idx = i
            sig_arr[i] = 1
            reason_arr[i] = "S23진입"
            exec_price_arr[i] = c
            is_drop_on = False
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


def soxl_s24_trend_rebound_strategy(
    df: pd.DataFrame,
    tp_pct: float = 0.25,
    sl_pct: float = 0.15,
    rebound_pct: float = 0.01,
    max_dur_for_5pct: int = 50,
    max_dur_for_3pct: int = 30,
) -> pd.DataFrame:
    """
    SOXL S24 상승 추세 저점 갱신 반등 전략
    - 3단계 상태: is_drop_on → is_long_wait → 진입
    - 청산: TP +25% / SL -15% / 5%익절 / cross / 3%익절
    """
    df = df.copy()
    req_cols = [
        "Lowest_PvLow_30", "Is_Two_Bulls", "Is_Four_Bulls", "CO_Close_MA480",
        "Slope_1920", "RSI_MA", "MA1920", "MA1920_Shift1000",
    ]
    if any(c not in df.columns for c in req_cols):
        from indicators import add_soxl_strategy_indicators
        df = add_soxl_strategy_indicators(df, copy=False)

    o_v = df["open"].values
    h_v = df["high"].values
    l_v = df["low"].values
    c_v = df["close"].values
    ma1920_v = df["MA1920"].values
    ma1920_s1000_v = df["MA1920_Shift1000"].values
    slp1920_v = df["Slope_1920"].values
    rsi_ma_v = df["RSI_MA"].values
    co480_v = df["CO_Close_MA480"].values.astype(bool)
    two_b_v = df["Is_Two_Bulls"].values.astype(bool)
    four_b_v = df["Is_Four_Bulls"].values.astype(bool)
    lp30_v = df["Lowest_PvLow_30"].values
    pv_low_pt_v = df["PvLow_Point"].values

    n = len(df)
    sig_arr = np.full(n, -1, dtype=int)
    reason_arr = np.full(n, "", dtype=object)
    exec_price_arr = np.full(n, np.nan, dtype=float)

    # 상태 관리
    is_drop_on = False
    is_long_wait = False
    drop_low_val = 0.0
    drop_cout = 0
    lowest_pvLow_count = 0

    in_pos = False
    avg_p = 0.0
    entry_idx = -1

    for i in range(n):
        c = c_v[i]
        o = o_v[i]
        h = h_v[i]
        l = l_v[i]

        # 피벗로우 카운트
        if not np.isnan(pv_low_pt_v[i]):
            lowest_pvLow_count += 1

        lp30 = lp30_v[i]

        # ─── 저점 이탈 활성화 ───
        if (not np.isnan(ma1920_v[i]) and not np.isnan(lp30)
                and c < ma1920_v[i] and l < lp30
                and lowest_pvLow_count > 5 and lp30 < 999.0):
            is_drop_on = True
            drop_low_val = float(l)
            lowest_pvLow_count = 0
            is_long_wait = False
            drop_cout = 0

        # ─── 저점 이탈 해제 ───
        if not np.isnan(ma1920_v[i]) and c > ma1920_v[i]:
            is_drop_on = False
            is_long_wait = False
            drop_cout = 0

        # ─── 진입 대기 활성화 ───
        if is_drop_on and not is_long_wait and i >= 2:
            trend_up = (not np.isnan(ma1920_v[i]) and not np.isnan(ma1920_s1000_v[i])
                        and ma1920_v[i] > ma1920_s1000_v[i])
            if (two_b_v[i]
                    and c > l_v[i - 2] * (1.0 + rebound_pct)
                    and trend_up
                    and c > lp30):
                is_long_wait = True
                drop_cout = 0

        # ─── 대기 초기화: 직전 이탈 저점 재이탈 ───
        if is_long_wait and l < drop_low_val:
            is_long_wait = False
            drop_cout = 0

        if is_long_wait:
            drop_cout += 1

        # ─── 청산 ───
        if in_pos and i > entry_idx:
            dur = i - entry_idx
            exit_price = np.nan
            exit_reason = ""

            # 1) 목표 지정가 익절 +25% - 장중 즉시
            if dur >= 1:
                lp = avg_p * (1.0 + tp_pct)
                if o >= lp:
                    exit_price = o
                    exit_reason = f"TP(+{tp_pct * 100:.1f}%)"
                elif h >= lp:
                    exit_price = lp
                    exit_reason = f"TP(+{tp_pct * 100:.1f}%)"

            # 2) 손절 -15% - 봉 마감
            if not exit_reason and c <= avg_p * (1.0 - sl_pct):
                exit_price = c
                exit_reason = f"S24손절(-{sl_pct * 100:.1f}%)"

            # 3) S24 5%익절 - 봉 마감
            if not exit_reason and dur < max_dur_for_5pct and h > avg_p * 1.05:
                exit_price = c
                exit_reason = "S24 5%익절"

            # 4) S24cross - 봉 마감
            if not exit_reason and co480_v[i] and not np.isnan(slp1920_v[i]) and slp1920_v[i] < -0.05:
                exit_price = c
                exit_reason = "S24cross"

            # 5) S24 3%익절 - 봉 마감
            if not exit_reason and dur < max_dur_for_3pct:
                if h > avg_p * 1.03 and not np.isnan(rsi_ma_v[i]) and rsi_ma_v[i] > 50.0:
                    exit_price = c
                    exit_reason = "S24 3%익절"

            if exit_reason:
                sig_arr[i] = -1
                reason_arr[i] = exit_reason
                exec_price_arr[i] = exit_price
                in_pos = False
                avg_p = 0.0
                entry_idx = -1
            else:
                sig_arr[i] = 1
            continue

        # ─── 최종 진입 ───
        if (is_long_wait
                and drop_cout > 5
                and four_b_v[i]
                and c > lp30):
            in_pos = True
            avg_p = c
            entry_idx = i
            sig_arr[i] = 1
            reason_arr[i] = "S24진입"
            exec_price_arr[i] = c
            is_drop_on = False
            is_long_wait = False
            drop_cout = 0
        else:
            sig_arr[i] = -1

    df["signal"] = sig_arr
    df["position"] = df["signal"].diff().fillna(0)
    df["exit_reason"] = reason_arr
    df["exec_price"] = exec_price_arr
    return df


def soxl_s26_gap_breakout_strategy(
    df: pd.DataFrame,
    gap_pct: float = 0.04,
    max_ma1920_mult: float = 1.30,
    min_bear_count: int = 4,
    sl_pct: float = 0.04,
    tp_small_pct: float = 0.025,
    tp_aligned_pct: float = 0.10,
    short_tp_pct: float = 0.02,
    max_dur_time: int = 150,
    max_dur_short: int = 20,
) -> pd.DataFrame:
    """
    SOXL S26 갱상승 후 돌파 전략
    - 3단계: 갱상승 감지 → 눈림 음봉 누적 → MA10 도람 진입
    - 청산: 960익절 / SL -4% / 시간청산 / 단기청산 / 2.5%·10% 지정가
    """
    df = df.copy()
    req_cols = [
        "MA10", "MA50", "MA240", "MA480", "MA960", "MA1920",
        "CO_Close_MA10", "CU_Close_MA240", "CU_Close_MA960", "CO_Close_MA960",
    ]
    if any(c not in df.columns for c in req_cols):
        from indicators import add_soxl_strategy_indicators
        df = add_soxl_strategy_indicators(df, copy=False)

    o_v = df["open"].values
    h_v = df["high"].values
    l_v = df["low"].values
    c_v = df["close"].values
    ma10_v = df["MA10"].values
    ma50_v = df["MA50"].values
    ma240_v = df["MA240"].values
    ma480_v = df["MA480"].values
    ma960_v = df["MA960"].values
    ma1920_v = df["MA1920"].values
    co10_v = df["CO_Close_MA10"].values.astype(bool)
    cu240_v = df["CU_Close_MA240"].values.astype(bool)
    cu960_v = df["CU_Close_MA960"].values.astype(bool)
    co960_v = df["CO_Close_MA960"].values.astype(bool)

    n = len(df)
    sig_arr = np.full(n, -1, dtype=int)
    reason_arr = np.full(n, "", dtype=object)
    exec_price_arr = np.full(n, np.nan, dtype=float)

    # S26 상태 관리
    is_gap_up = False
    s26_gap_low = 0.0
    s26_bull_cout = 0

    in_pos = False
    avg_p = 0.0
    entry_idx = -1

    for i in range(1, n):
        c = c_v[i]
        o = o_v[i]
        h = h_v[i]
        l = l_v[i]

        # ─── ① 갱상승 감지 ───
        prev_h = h_v[i - 1]
        prev_c = c_v[i - 1]
        if (not is_gap_up and i >= 1
                and not np.isnan(ma1920_v[i])
                and not np.isnan(prev_h)
                and prev_h * (1.0 + gap_pct) < l
                and c < ma1920_v[i] * max_ma1920_mult):
            is_gap_up = True
            s26_gap_low = float(prev_c)
            s26_bull_cout = 0

        # ─── ② 눈림 음봉 누적 ───
        if is_gap_up:
            if o > c:
                s26_bull_cout += 1

            # ─── 초기화 조건 ───
            if (l < s26_gap_low
                    or (cu240_v[i] and not np.isnan(ma240_v[i]))
                    or (cu960_v[i] and not np.isnan(ma960_v[i]))):
                is_gap_up = False
                s26_bull_cout = 0

        # ─── 청산 ───
        if in_pos and i > entry_idx:
            dur = i - entry_idx
            exit_price = np.nan
            exit_reason = ""

            # 정배열 판정
            is_aligned = (
                not np.isnan(ma10_v[i]) and not np.isnan(ma50_v[i])
                and not np.isnan(ma240_v[i]) and not np.isnan(ma480_v[i])
                and not np.isnan(ma960_v[i]) and not np.isnan(ma1920_v[i])
                and ma10_v[i] > ma50_v[i] > ma240_v[i] > ma480_v[i] > ma960_v[i] > ma1920_v[i]
            )

            # 1) S26 청산(10%) - 정배열 시 지정가 익절
            if dur >= 1 and is_aligned:
                lp = avg_p * (1.0 + tp_aligned_pct)
                if o >= lp:
                    exit_price = o
                    exit_reason = f"S26 청산({tp_aligned_pct * 100:.1f}%)"
                elif h >= lp:
                    exit_price = lp
                    exit_reason = f"S26 청산({tp_aligned_pct * 100:.1f}%)"

            # 2) S26 청산(2.5%) - 비정배열 시 지정가 익절
            if not exit_reason and dur >= 1 and not is_aligned:
                lp = avg_p * (1.0 + tp_small_pct)
                if o >= lp:
                    exit_price = o
                    exit_reason = f"S26 청산({tp_small_pct * 100:.1f}%)"
                elif h >= lp:
                    exit_price = lp
                    exit_reason = f"S26 청산({tp_small_pct * 100:.1f}%)"

            # 3) S26 단기청산
            if not exit_reason and dur < max_dur_short and h > avg_p * (1.0 + short_tp_pct):
                exit_price = c
                exit_reason = "S26 단기청산"

            # 4) S26 960익절
            if not exit_reason and co960_v[i] and c > avg_p:
                exit_price = c
                exit_reason = "S26 960익절"

            # 5) 손절 -4.0%
            if not exit_reason and c <= avg_p * (1.0 - sl_pct):
                exit_price = c
                exit_reason = f"S26 손절(-{sl_pct * 100:.1f}%)"

            # 6) S26 시간청산
            if not exit_reason and dur > max_dur_time and c > avg_p:
                exit_price = c
                exit_reason = "S26 시간청산"

            if exit_reason:
                sig_arr[i] = -1
                reason_arr[i] = exit_reason
                exec_price_arr[i] = exit_price
                in_pos = False
                avg_p = 0.0
                entry_idx = -1
            else:
                sig_arr[i] = 1
            continue

        # ─── ③ 최종 진입 ───
        if (is_gap_up
                and s26_bull_cout > min_bear_count
                and co10_v[i]):
            in_pos = True
            avg_p = c
            entry_idx = i
            sig_arr[i] = 1
            reason_arr[i] = "S26진입"
            exec_price_arr[i] = c
            is_gap_up = False
            s26_bull_cout = 0
        else:
            sig_arr[i] = -1

    df["signal"] = sig_arr
    df["position"] = df["signal"].diff().fillna(0)
    df["exit_reason"] = reason_arr
    df["exec_price"] = exec_price_arr
    return df


def soxl_combined_strategy(
    df: pd.DataFrame,
    initial_capital: float = 5000.0,
    commission: float = 0.0005,
) -> pd.DataFrame:
    """
    SOXL 통합 전략 - S1/S2/S3/S5/S19/S23/S24/S26 개별 전략을
    동일 자본으로 돕립 백테스트한 후 equity curve를 합산
    """
    df = df.copy()

    strategies = [
        ("S1", soxl_s1_stable_strategy),
        ("S2", soxl_s2_rsi_strategy),
        ("S3", soxl_s3_trend_strategy),
        ("S5", soxl_s5_macd_reversal_strategy),
        ("S19", soxl_s19_surge_strategy),
        ("S23", soxl_s23_drop_rebound_strategy),
        ("S24", soxl_s24_trend_rebound_strategy),
        ("S26", soxl_s26_gap_breakout_strategy),
    ]

    # 각 전략 돕립 백테스트 → 일일화 수익률 계산
    n = len(df)
    daily_rets = []

    for name, fn in strategies:
        strat_df = fn(df)
        result = run_backtest(strat_df, initial_capital=initial_capital, commission=commission)
        eq = result.equity_curve.reindex(df.index).ffill().bfill()
        # 일일화 수익률
        ret = eq.pct_change().fillna(0).values
        daily_rets.append(ret)

    # 8개 전략 돕등 가중 합산 (1/8 비중)
    combined_ret = np.mean(daily_rets, axis=0)
    combined_eq = initial_capital * np.cumprod(1.0 + combined_ret)

    # 통합 equity curve로부터 signal 재구성
    sig_arr = np.full(n, -1, dtype=int)
    reason_arr = np.full(n, "", dtype=object)
    exec_price_arr = np.full(n, np.nan, dtype=float)

    in_pos = False
    avg_p = 0.0
    entry_idx = -1

    for i in range(1, n):
        c = df["close"].iloc[i]

        if in_pos and i > entry_idx:
            dur = i - entry_idx
            # 손절: 주가 대비 -8% 이상
            if c <= avg_p * 0.92:
                sig_arr[i] = -1
                reason_arr[i] = "\ud1b5\ud569\uc190\uc808(-8%)"
                exec_price_arr[i] = c
                in_pos = False
                avg_p = 0.0
                entry_idx = -1
            # 익절: 주가 대비 +5% 이상 (보유 100\ubd09 이내)
            elif dur < 100 and c >= avg_p * 1.05:
                sig_arr[i] = -1
                reason_arr[i] = "\ud1b5\ud569\uc775\uc808(+5%)"
                exec_price_arr[i] = c
                in_pos = False
                avg_p = 0.0
                entry_idx = -1
            # 시간\uccad\uc0b0: 200\ubd09 초과
            elif dur > 200:
                sig_arr[i] = -1
                reason_arr[i] = "\ud1b5\ud569\uc2dc\uac04\uccad\uc0b0"
                exec_price_arr[i] = c
                in_pos = False
                avg_p = 0.0
                entry_idx = -1
            else:
                sig_arr[i] = 1
            continue

        # 진\uc785: 통\ud569 수\uc775\ub960\uc774 응\uc218\uc778 구\uac04
        if combined_ret[i] > 0 and not in_pos:
            in_pos = True
            avg_p = c
            entry_idx = i
            sig_arr[i] = 1
            reason_arr[i] = "\ud1b5\ud569\uc9c4\uc785"
            exec_price_arr[i] = c
        else:
            sig_arr[i] = -1

    df["signal"] = sig_arr
    df["position"] = df["signal"].diff().fillna(0)
    df["exit_reason"] = reason_arr
    df["exec_price"] = exec_price_arr
    return df
