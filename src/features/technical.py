"""
Feature Engineering para índices sintéticos.

Genera indicadores técnicos y features derivados para modelos ML.
Incluye detección de spikes (fundamental para Boom/Crash).
"""
import numpy as np
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import FEATURE_PARAMS


def add_returns(df: pd.DataFrame, lags: list = None) -> pd.DataFrame:
    """
    Agrega retornos logarítmicos y retornos con lag.

    Los retornos logarítmicos son más estables numéricamente que los porcentuales
    y se distribuyen de forma más simétrica.
    """
    lags = lags or FEATURE_PARAMS["returns_lags"]

    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df["pct_return"] = df["close"].pct_change()

    for lag in lags:
        df[f"return_lag_{lag}"] = df["log_return"].shift(lag)
        df[f"cumret_{lag}"] = df["log_return"].rolling(lag).sum()

    return df


def add_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega métricas de volatilidad."""
    # Volatilidad realizada (rolling std de retornos)
    for window in [10, 20, 50]:
        df[f"volatility_{window}"] = df["log_return"].rolling(window).std()

    # ATR (Average True Range)
    period = FEATURE_PARAMS["atr_period"]
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr"] = true_range.rolling(period).mean()
    df["atr_pct"] = df["atr"] / df["close"]  # ATR normalizado

    # Rango de la vela normalizado
    df["candle_range"] = (df["high"] - df["low"]) / df["close"]
    df["candle_body"] = (df["close"] - df["open"]).abs() / df["close"]

    return df


def add_trend_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Indicadores de tendencia: EMAs, MACD."""
    # EMAs
    for period in FEATURE_PARAMS["ema_periods"]:
        df[f"ema_{period}"] = df["close"].ewm(span=period, adjust=False).mean()
        df[f"ema_{period}_dist"] = (df["close"] - df[f"ema_{period}"]) / df[f"ema_{period}"]

    # MACD
    fast = FEATURE_PARAMS["macd_fast"]
    slow = FEATURE_PARAMS["macd_slow"]
    signal = FEATURE_PARAMS["macd_signal"]

    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Pendiente de EMA (proxy de momentum)
    df["ema_9_slope"] = df["ema_9"].diff(3) / 3

    return df


def add_momentum_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Indicadores de momentum: RSI, Stochastic."""
    # RSI
    period = FEATURE_PARAMS["rsi_period"]
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    # RSI zonas
    df["rsi_overbought"] = (df["rsi"] > 70).astype(int)
    df["rsi_oversold"] = (df["rsi"] < 30).astype(int)

    # Stochastic %K
    low_14 = df["low"].rolling(14).min()
    high_14 = df["high"].rolling(14).max()
    df["stoch_k"] = 100 * (df["close"] - low_14) / (high_14 - low_14).replace(0, np.nan)
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()

    return df


def add_bollinger_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Bollinger Bands y posición del precio relativa."""
    period = FEATURE_PARAMS["bb_period"]
    std = FEATURE_PARAMS["bb_std"]

    sma = df["close"].rolling(period).mean()
    std_dev = df["close"].rolling(period).std()

    df["bb_upper"] = sma + (std * std_dev)
    df["bb_lower"] = sma - (std * std_dev)
    df["bb_mid"] = sma
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]

    # Posición relativa (0 = banda inferior, 1 = banda superior)
    df["bb_position"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"]).replace(0, np.nan)

    return df


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features basados en volumen (tick_volume en sintéticos)."""
    if "volume" not in df.columns:
        return df

    period = FEATURE_PARAMS["volume_ma_period"]
    df["volume_ma"] = df["volume"].rolling(period).mean()
    df["volume_ratio"] = df["volume"] / df["volume_ma"].replace(0, np.nan)
    df["volume_change"] = df["volume"].pct_change()

    # OBV simplificado
    df["obv"] = (np.sign(df["close"].diff()) * df["volume"]).cumsum()

    return df


def add_spike_labels(
    df: pd.DataFrame,
    threshold_std: float = 2.5,
    direction: str = "both"
) -> pd.DataFrame:
    """
    Etiqueta velas como spike (para clasificación supervisada).

    En Boom: spikes son movimientos alcistas extremos
    En Crash: spikes son movimientos bajistas extremos

    Args:
        threshold_std: Múltiplo de desviación estándar para considerar spike
        direction: "up" (Boom), "down" (Crash), "both"

    Returns:
        DataFrame con columna 'is_spike' (0/1)
    """
    if "log_return" not in df.columns:
        df["log_return"] = np.log(df["close"] / df["close"].shift(1))

    mean_ret = df["log_return"].mean()
    std_ret = df["log_return"].std()

    if direction == "up":
        # Boom: spike cuando el retorno supera threshold por arriba
        df["is_spike"] = (df["log_return"] > mean_ret + threshold_std * std_ret).astype(int)
    elif direction == "down":
        # Crash: spike cuando el retorno cae por debajo del threshold
        df["is_spike"] = (df["log_return"] < mean_ret - threshold_std * std_ret).astype(int)
    else:
        # Ambos extremos
        df["is_spike"] = (
            (df["log_return"].abs() > mean_ret + threshold_std * std_ret)
        ).astype(int)

    # Métricas del spike
    spike_count = df["is_spike"].sum()
    spike_pct = spike_count / len(df) * 100
    print(f"[INFO] Spikes detectados: {spike_count} ({spike_pct:.2f}% del total)")

    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features temporales (hora del día, día de la semana)."""
    if not pd.api.types.is_datetime64_any_dtype(df["time"]):
        df["time"] = pd.to_datetime(df["time"])

    df["hour"] = df["time"].dt.hour
    df["minute"] = df["time"].dt.minute
    df["day_of_week"] = df["time"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    return df


def build_features(
    df: pd.DataFrame,
    spike_direction: str = "up",
    spike_threshold: float = 2.5
) -> pd.DataFrame:
    """
    Pipeline completo de feature engineering.

    Args:
        df: DataFrame con columnas OHLCV (time, open, high, low, close, volume)
        spike_direction: "up" para Boom, "down" para Crash
        spike_threshold: Umbral en desviaciones estándar para spikes

    Returns:
        DataFrame con todos los features calculados y sin NaN
    """
    print(f"[INFO] Construyendo features... ({len(df)} filas)")

    df = df.copy()
    df = add_returns(df)
    df = add_volatility(df)
    df = add_trend_indicators(df)
    df = add_momentum_indicators(df)
    df = add_bollinger_bands(df)
    df = add_volume_features(df)
    df = add_time_features(df)
    df = add_spike_labels(df, threshold_std=spike_threshold, direction=spike_direction)

    # Eliminar filas con NaN (por los rolling windows)
    initial_len = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = initial_len - len(df)
    print(f"[INFO] Features construidos: {len(df.columns)} columnas | {dropped} filas eliminadas (NaN)")

    return df


def get_feature_columns(df: pd.DataFrame, exclude_cols: list = None) -> list:
    """
    Retorna la lista de columnas que son features (no target, no metadata).

    Excluye automáticamente: time, open, high, low, close, volume, is_spike, y
    los indicadores raw (bb_upper, bb_lower, etc.) que solo sirven de referencia.
    """
    exclude = set(exclude_cols or [])
    exclude.update([
        "time", "open", "high", "low", "close", "volume", "spread",
        "is_spike",  # target
        "bb_upper", "bb_lower", "bb_mid",  # solo referencia visual
        "ema_9", "ema_21", "ema_50", "ema_200",  # usamos las distancias
        "volume_ma", "obv",  # raw volumes
    ])

    return [c for c in df.columns if c not in exclude]
