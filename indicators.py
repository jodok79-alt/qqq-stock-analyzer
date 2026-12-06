import pandas as pd
import numpy as np


def add_moving_averages(df: pd.DataFrame, periods=None, copy: bool = True) -> pd.DataFrame:
    """가격 데이터프레임에 다양한 기간의 이동평균선(MA)을 추가합니다."""
    if copy:
        df = df.copy()
    if periods is None:
        periods = [10, 20, 50, 200, 240, 480, 960, 1920]
    for p in periods:
        df[f"MA{p}"] = df["close"].rolling(window=p, min_periods=p).mean()
    return df


def add_rsi(df: pd.DataFrame, period: int = 14, copy: bool = True) -> pd.DataFrame:
    """RSI(Relative Strength Index)를 트레이딩뷰(Wilder RMA) 기준으로 계산합니다."""
    if copy:
        df = df.copy()
    delta = df["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = np.where((avg_loss == 0) & (avg_gain > 0), 100.0, rsi)
    rsi = np.where((avg_gain == 0) & (avg_loss > 0), 0.0, rsi)
    df["RSI"] = rsi
    return df


def add_bollinger_bands(df: pd.DataFrame, period: int = 20, std_dev: float = 2.0, copy: bool = True) -> pd.DataFrame:
    """볼린저 밴드(트레이딩뷰 기준 ddof=0)를 계산하여 추가합니다."""
    if copy:
        df = df.copy()
    ma = df["close"].rolling(window=period, min_periods=period).mean()
    std = df["close"].rolling(window=period, min_periods=period).std(ddof=0)
    df["BB_Middle"] = ma
    df["BB_Upper"] = ma + (std * std_dev)
    df["BB_Lower"] = ma - (std * std_dev)
    df["BB_Width"] = df["BB_Upper"] - df["BB_Lower"]
    df["BB_Percent"] = (df["close"] - df["BB_Lower"]) / df["BB_Width"].replace(0, np.nan)
    return df


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9, copy: bool = True) -> pd.DataFrame:
    """MACD(Moving Average Convergence Divergence)를 계산하여 추가합니다."""
    if copy:
        df = df.copy()
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    df["MACD"] = ema_fast - ema_slow
    df["MACD_Signal"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    return df


def add_atr(df: pd.DataFrame, period: int = 14, copy: bool = True) -> pd.DataFrame:
    """ATR(Average True Range, Wilder RMA 기준)을 계산하여 추가합니다."""
    if copy:
        df = df.copy()
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return df


def add_soxl_strategy_indicators(df: pd.DataFrame, copy: bool = True) -> pd.DataFrame:
    """S1(안정형), S2(RSI 과매도), S3(상승 전환) 전략에 필요한 지표를 일괄 추가합니다."""
    if copy:
        df = df.copy()

    c = df["close"]
    h = df["high"]
    l = df["low"]
    o = df["open"]

    for p in [10, 50, 240, 480, 960, 1920]:
        if f"MA{p}" not in df.columns:
            df[f"MA{p}"] = c.rolling(window=p, min_periods=p).mean()

    if "RSI" not in df.columns:
        df = add_rsi(df, period=14, copy=False)

    # S1: Slow Stoch(240, 80, 80)
    low240 = l.rolling(window=240, min_periods=240).min()
    high240 = h.rolling(window=240, min_periods=240).max()
    stoch240 = 100.0 * (c - low240) / (high240 - low240).replace(0, np.nan)
    df["S1_K"] = stoch240.rolling(window=80, min_periods=80).mean()
    df["S1_D"] = df["S1_K"].rolling(window=80, min_periods=80).mean()

    # S2: 최근 10봉 최고가
    df["RSI_High_10"] = h.rolling(window=10, min_periods=10).max()

    # S3: Slow Stoch(480, 50)
    low480 = l.rolling(window=480, min_periods=480).min()
    high480 = h.rolling(window=480, min_periods=480).max()
    stoch480 = 100.0 * (c - low480) / (high480 - low480).replace(0, np.nan)
    df["S2_K"] = stoch480.rolling(window=50, min_periods=50).mean()
    df["S2_K_Rising"] = df["S2_K"] > df["S2_K"].shift(1)

    # 이평선 방향 및 기울기 (반드시 각도 Degree 단위)
    rad2deg = 180.0 / np.pi
    df["MA50_Falling"] = df["MA50"] < df["MA50"].shift(1)
    df["MA480_Falling"] = df["MA480"] < df["MA480"].shift(1)
    df["Slope_960"] = np.arctan((df["MA960"] - df["MA960"].shift(30)) / 30.0) * rad2deg
    df["Slope_1920"] = np.arctan((df["MA1920"] - df["MA1920"].shift(30)) / 30.0) * rad2deg

    # 피벗 저점 ta.pivotlow(low, 20, 20)
    win_min = l.rolling(window=41, min_periods=41).min()
    is_pv_low = l.shift(20) == win_min
    df["PvLow_Point"] = np.where(is_pv_low, l.shift(20), np.nan)
    df["Last_PvLow"] = pd.Series(df["PvLow_Point"], index=df.index).ffill()
    df["MA50_Shift20"] = df["MA50"].shift(20)

    # 2연속 양봉 및 Crossover/Crossunder
    df["Is_Two_Bulls"] = (c > o) & (c.shift(1) > o.shift(1))
    df["CU_Low_MA240"] = (l < df["MA240"]) & (l.shift(1) >= df["MA240"].shift(1))
    df["CU_Close_MA50"] = (c < df["MA50"]) & (c.shift(1) >= df["MA50"].shift(1))
    df["CO_Close_MA10"] = (c > df["MA10"]) & (c.shift(1) <= df["MA10"].shift(1))
    df["CU_Close_MA240"] = (c < df["MA240"]) & (c.shift(1) >= df["MA240"].shift(1))
    df["CU_Close_MA960"] = (c < df["MA960"]) & (c.shift(1) >= df["MA960"].shift(1))
    df["CO_Close_MA960"] = (c > df["MA960"]) & (c.shift(1) <= df["MA960"].shift(1))

    # S5: MACD 비율 및 전체 역배열
    if "MACD" in df.columns:
        df["MACD_Ratio"] = df["MACD"] / c
    else:
        ema_fast = c.ewm(span=12, adjust=False).mean()
        ema_slow = c.ewm(span=26, adjust=False).mean()
        df["MACD_Ratio"] = (ema_fast - ema_slow) / c
    df["Is_Bearish_All"] = (
        (df["MA50"] < df["MA240"])
        & (df["MA240"] < df["MA480"])
        & (df["MA480"] < df["MA960"])
        & (df["MA960"] < df["MA1920"])
    )
    # 피벗 로우 인덱스 추적
    pv_low_idx = []
    last_idx = -1
    for i in range(len(df)):
        if not np.isnan(df["PvLow_Point"].iloc[i]):
            last_idx = i
        pv_low_idx.append(last_idx)
    df["Last_PvLow_Idx"] = pv_low_idx

    # S8: 피벗 로우(30,30), 피벗 하이(30,30), 중장기 역배열
    df["Is_Bearish_240"] = (
        (df["MA240"] < df["MA480"])
        & (df["MA480"] < df["MA960"])
        & (df["MA960"] < df["MA1920"])
    )
    # 피벗 로우(30,30)
    win_min_30 = l.rolling(window=61, min_periods=61).min()
    is_pv_low_30 = l.shift(30) == win_min_30
    df["PvLow_Point_30"] = np.where(is_pv_low_30, l.shift(30), np.nan)
    df["Prev_PvLow_30"] = pd.Series(df["PvLow_Point_30"], index=df.index).ffill()
    # 피벗 하이(30,30)
    win_max_30 = h.rolling(window=61, min_periods=61).max()
    is_pv_high_30 = h.shift(30) == win_max_30
    df["PvHigh_Point_30"] = np.where(is_pv_high_30, h.shift(30), np.nan)
    df["Prev_PvHigh_30"] = pd.Series(df["PvHigh_Point_30"], index=df.index).ffill()
    # 30봉 전 RSI, 60봉 전 MA1920
    df["RSI_Shift30"] = df["RSI"].shift(30)
    df["MA1920_Shift60"] = df["MA1920"].shift(60)

    # S19: MA 수렴 필터
    ma_max1 = pd.concat([df["MA50"], df["MA240"], df["MA480"]], axis=1).max(axis=1)
    ma_min1 = pd.concat([df["MA50"], df["MA240"], df["MA480"]], axis=1).min(axis=1)
    df["Is_MA_Conv1"] = (ma_max1 - ma_min1) / df["MA240"].replace(0, np.nan) <= 0.10

    ma_max2 = pd.concat([df["MA240"], df["MA480"], df["MA960"]], axis=1).max(axis=1)
    ma_min2 = pd.concat([df["MA240"], df["MA480"], df["MA960"]], axis=1).min(axis=1)
    df["Is_MA_Conv2"] = (ma_max2 - ma_min2) / df["MA480"].replace(0, np.nan) <= 0.15

    # S23: MA480 상향 도람, 3연속 양봉, 하락 반전 패턴
    df["CO_Close_MA480"] = (c > df["MA480"]) & (c.shift(1) <= df["MA480"].shift(1))
    df["Is_Three_Bulls"] = (c > o) & (c.shift(1) > o.shift(1)) & (c.shift(2) > o.shift(2))
    df["Is_Prev_Bulls"] = c.shift(2) > o.shift(2)
    df["Is_Last_Bulls"] = c.shift(1) > o.shift(1)
    is_bear = o > c
    is_prev_bear = o.shift(1) > c.shift(1)
    df["Is_Down_Turn2"] = (
        is_bear
        & is_prev_bear
        & (c.shift(1) <= o)
        & (o.shift(1) > c)
        & (o > c * 1.003)
    )

    # S23: 최근 30개 피벗로우 최저점
    pv_low_vals = df["PvLow_Point"].values
    n = len(df)
    lowest_pvlow_30 = np.full(n, np.nan)
    recent = []
    for i in range(n):
        if not np.isnan(pv_low_vals[i]):
            recent.append(float(pv_low_vals[i]))
            if len(recent) > 30:
                recent.pop(0)
        if len(recent) > 0:
            lowest_pvlow_30[i] = min(recent)
    df["Lowest_PvLow_30"] = lowest_pvlow_30

    # S23: RSI_MA (RSI 14봉 이동평균)
    df["RSI_MA"] = df["RSI"].rolling(window=14, min_periods=14).mean()

    # S24: 2연속/구연속 양봉, MA1920 1000봉 전
    df["Is_Two_Bulls"] = (c > o) & (c.shift(1) > o.shift(1))
    df["Is_Four_Bulls"] = (c > o) & (c.shift(1) > o.shift(1)) & (c.shift(2) > o.shift(2)) & (c.shift(3) > o.shift(3))
    df["MA1920_Shift1000"] = df["MA1920"].shift(1000)

    return df


# 하위 호환성 별칭
add_soxl_s1_indicators = add_soxl_strategy_indicators


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """모든 기술적 지표를 한 번에 추가합니다."""
    df = df.copy()
    df = add_moving_averages(df, copy=False)
    df = add_rsi(df, copy=False)
    df = add_bollinger_bands(df, copy=False)
    df = add_macd(df, copy=False)
    df = add_atr(df, copy=False)
    df = add_soxl_strategy_indicators(df, copy=False)
    return df
