"""
Funciones auxiliares del proyecto.
"""
import pandas as pd
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import DATA_RAW, DATA_PROCESSED


def load_raw_data(symbol_key: str, timeframe: str = "M1") -> pd.DataFrame:
    """
    Carga datos crudos desde CSV.

    Args:
        symbol_key: Clave del símbolo (e.g., "Boom_1000_Index")
        timeframe: Timeframe (M1, M5, H1, etc.)

    Returns:
        DataFrame con columnas OHLCV
    """
    # Buscar el archivo
    pattern = f"*{symbol_key}*{timeframe}*"
    files = list(DATA_RAW.glob(pattern))

    if not files:
        # Intentar con nombre normalizado
        normalized = symbol_key.replace(" ", "_")
        pattern = f"*{normalized}*{timeframe}*"
        files = list(DATA_RAW.glob(pattern))

    if not files:
        print(f"[ERROR] No se encontró archivo para {symbol_key} {timeframe}")
        print(f"  Archivos disponibles: {list(DATA_RAW.glob('*.csv'))}")
        return pd.DataFrame()

    filepath = files[0]
    df = pd.read_csv(filepath, parse_dates=["time"])
    print(f"[OK] Cargado: {filepath.name} ({len(df)} filas)")
    return df


def detect_spike_direction(symbol: str) -> str:
    """Detecta si un símbolo es Boom (up) o Crash (down)."""
    symbol_lower = symbol.lower()
    if "boom" in symbol_lower:
        return "up"
    elif "crash" in symbol_lower:
        return "down"
    return "both"


def print_data_summary(df: pd.DataFrame, title: str = ""):
    """Imprime un resumen del DataFrame."""
    if title:
        print(f"\n{'='*50}")
        print(f"  {title}")
        print(f"{'='*50}")

    print(f"  Filas:    {len(df):,}")
    print(f"  Columnas: {df.shape[1]}")

    if "time" in df.columns:
        print(f"  Rango:    {df['time'].iloc[0]} → {df['time'].iloc[-1]}")

    if "close" in df.columns:
        print(f"  Close:    min={df['close'].min():.2f} | max={df['close'].max():.2f}")

    if "is_spike" in df.columns:
        n_spikes = df["is_spike"].sum()
        print(f"  Spikes:   {n_spikes} ({n_spikes/len(df)*100:.2f}%)")

    print(f"  NaN:      {df.isna().sum().sum()}")


def generate_synthetic_sample(
    n_rows: int = 50_000,
    symbol_type: str = "boom",
    spike_probability: float = 0.001
) -> pd.DataFrame:
    """
    Genera datos sintéticos que simulan el comportamiento de Boom/Crash.
    Útil para desarrollo y testing sin conexión a MT5.

    Args:
        n_rows: Número de filas a generar
        symbol_type: "boom" o "crash"
        spike_probability: Probabilidad de spike por vela

    Returns:
        DataFrame con columnas OHLCV simuladas
    """
    np.random.seed(42)

    # Precio base con random walk
    base_price = 5000.0
    returns = np.random.normal(0, 0.0003, n_rows)  # Movimientos pequeños normales

    # Inyectar spikes
    spike_mask = np.random.random(n_rows) < spike_probability
    if symbol_type == "boom":
        returns[spike_mask] = np.random.uniform(0.005, 0.02, spike_mask.sum())  # Spikes alcistas
    else:
        returns[spike_mask] = np.random.uniform(-0.02, -0.005, spike_mask.sum())  # Spikes bajistas

    # Construir precios
    prices = base_price * np.exp(np.cumsum(returns))

    # Generar OHLCV
    noise = np.random.uniform(0.0001, 0.001, n_rows)
    highs = prices * (1 + noise)
    lows = prices * (1 - noise)
    opens = np.roll(prices, 1)
    opens[0] = base_price

    # Timestamps (M1)
    times = pd.date_range(start="2024-01-01", periods=n_rows, freq="min")

    df = pd.DataFrame({
        "time": times,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": prices,
        "volume": np.random.randint(10, 500, n_rows),
    })

    print(f"[OK] Datos sintéticos generados: {n_rows} filas ({symbol_type})")
    print(f"     Spikes inyectados: {spike_mask.sum()}")

    return df
