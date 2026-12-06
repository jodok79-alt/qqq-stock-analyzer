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
    rsi = 100 - (100 / (1 + rs))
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




def add_soxl_s1_indicators(df: pd.DataFrame, copy: bool = True) -> pd.DataFrame:
    """SOXL Ver0.7 (S1 안정형) 전략에 필요한 슬로우 스토캐스틱(240,80,80) 및 피벗 저점(20,20)을 추가합니다."""
    if copy:
        df = df.copy()
    for p in [50, 240, 480]:
        if f"MA{p}" not in df.columns:
            df[f"MA{p}"] = df["close"].rolling(window=p, min_periods=p).mean()


    low240 = df["low"].rolling(window=240, min_periods=240).min()
    high240 = df["high"].rolling(window=240, min_periods=240).max()
    stoch_raw = 100.0 * (df["close"] - low240) / (high240 - low240).replace(0, np.nan)
    df["S1_K"] = stoch_raw.rolling(window=80, min_periods=80).mean()
    df["S1_D"] = df["S1_K"].rolling(window=80, min_periods=80).mean()


    # ta.pivotlow(low, 20, 20): 현재 봉(i)에서 20봉 전 저점이 좌우 20봉(총 41봉)의 최저점일 때 확정
    win_min = df["low"].rolling(window=41, min_periods=41).min()
    is_pv_low = df["low"].shift(20) == win_min
    pv_low_val = np.where(is_pv_low, df["low"].shift(20), np.nan)
    df["Last_PvLow"] = pd.Series(pv_low_val, index=df.index).ffill()


    df["Is_Two_Bulls"] = (df["close"] > df["open"]) & (df["close"].shift(1) > df["open"].shift(1))
    return df




def add_soxl_s3_indicators(df: pd.DataFrame, copy: bool = True) -> pd.DataFrame:
    """SOXL Ver0.7 (S3 상승 전환) 전략에 필요한 지표를 추가합니다."""
    if copy:
        df = df.copy()
    for p in [50, 240, 480, 960, 1920]:
        if f"MA{p}" not in df.columns:
            df[f"MA{p}"] = df["close"].rolling(window=p, min_periods=p).mean()


    # MA1920, MA960 기울기 (30봉 선형 회귀 근사)
    ma1920 = df["MA1920"]
    ma960 = df["MA960"]
    df["Slope_1920"] = (ma1920 - ma1920.shift(30)) / 30.0
    df["Slope_960"] = (ma960 - ma960.shift(30)) / 30.0


    # MA480, MA50 하락 여부
    df["MA480_Falling"] = df["MA480"] < df["MA480"].shift(1)
    df["MA50_Falling"] = df["MA50"] < df["MA50"].shift(1)


    # S3_K: ta.sma(ta.stoch(480), 50)
    low480 = df["low"].rolling(window=480, min_periods=480).min()
    high480 = df["high"].rolling(window=480, min_periods=480).max()
    stoch480 = 100.0 * (df["close"] - low480) / (high480 - low480).replace(0, np.nan)
    df["S3_K"] = stoch480.rolling(window=50, min_periods=50).mean()


    df["Is_Two_Bulls"] = (df["close"] > df["open"]) & (df["close"].shift(1) > df["open"].shift(1))
    return df




def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """모든 기술적 지표를 한 번에 추가합니다."""
    df = df.copy()
    df = add_moving_averages(df, copy=False)
    df = add_rsi(df, copy=False)
    df = add_bollinger_bands(df, copy=False)
    df = add_macd(df, copy=False)
    df = add_atr(df, copy=False)
    df = add_soxl_s1_indicators(df, copy=False)
    df = add_soxl_s3_indicators(df, copy=False)
    return df
