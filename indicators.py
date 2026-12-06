import pandas as pd
import numpy as np


def add_moving_averages(df: pd.DataFrame, periods=[20, 50, 200, 240, 480]) -> pd.DataFrame:
    """가격 데이터프레임에 다양한 기간의 이동평균선(MA)을 추가합니다."""
    df = df.copy()
    for p in periods:
        df[f"MA{p}"] = df["close"].rolling(window=p, min_periods=1).mean()
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """RSI(Relative Strength Index, 상대강도지수)를 계산하여 추가합니다."""
    df = df.copy()
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))
    return df


def add_bollinger_bands(df: pd.DataFrame, period: int = 20, std_dev: float = 2.0) -> pd.DataFrame:
    """볼린저 밴드(Bollinger Bands)를 계산하여 추가합니다."""
    df = df.copy()
    ma = df["close"].rolling(window=period, min_periods=1).mean()
    std = df["close"].rolling(window=period, min_periods=1).std()
    df["BB_Middle"] = ma
    df["BB_Upper"] = ma + (std * std_dev)
    df["BB_Lower"] = ma - (std * std_dev)
    df["BB_Width"] = df["BB_Upper"] - df["BB_Lower"]
    df["BB_Percent"] = (df["close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"])
    return df


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD(Moving Average Convergence Divergence)를 계산하여 추가합니다."""
    df = df.copy()
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    df["MACD"] = ema_fast - ema_slow
    df["MACD_Signal"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    return df


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """ATR(Average True Range)를 계산하여 추가합니다."""
    df = df.copy()
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(window=period, min_periods=1).mean()
    return df


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """모든 기술적 지표를 한 번에 추가합니다."""
    df = add_moving_averages(df)
    df = add_rsi(df)
    df = add_bollinger_bands(df)
    df = add_macd(df)
    df = add_atr(df)
    return df
