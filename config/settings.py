"""
Configuración central del proyecto.
Credenciales MT5, símbolos de trading, y parámetros globales.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Rutas del proyecto ───────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# Crear directorios si no existen
for d in [DATA_RAW, DATA_PROCESSED, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── MetaTrader 5 ────────────────────────────────────────────────────
MT5_LOGIN = int(os.getenv("MT5_LOGIN", "0"))
MT5_PASSWORD = os.getenv("MT5_PASSWORD", "")
MT5_SERVER = os.getenv("MT5_SERVER", "Deriv-Demo")
MT5_PATH = os.getenv("MT5_PATH", r"C:\Program Files\MetaTrader 5\terminal64.exe")

# ─── Deriv API (para datos tick-level en el futuro) ───────────────────
DERIV_APP_ID = os.getenv("DERIV_APP_ID", "")
DERIV_API_TOKEN = os.getenv("DERIV_API_TOKEN", "")

# ─── Símbolos de índices sintéticos ──────────────────────────────────
# Nombres exactos en MT5 (verificar con mt5.symbols_get())
SYMBOLS = {
    "boom_1000": "Boom 1000 Index",
    "boom_600":  "Boom 600 Index",
    "boom_300":  "Boom 300 Index",
    "crash_600": "Crash 600 Index",
    "crash_300": "Crash 300 Index",
}

# Todos los símbolos como lista
ALL_SYMBOLS = list(SYMBOLS.values())

# ─── Timeframes para descarga ────────────────────────────────────────
# Mapeo de nombres legibles a constantes MT5
# Se importan dinámicamente porque MetaTrader5 solo está en Windows
TIMEFRAMES = {
    "M1":  1,       # mt5.TIMEFRAME_M1
    "M5":  5,       # mt5.TIMEFRAME_M5
    "M15": 15,      # mt5.TIMEFRAME_M15
    "M30": 30,      # mt5.TIMEFRAME_M30
    "H1":  16385,   # mt5.TIMEFRAME_H1
    "H4":  16388,   # mt5.TIMEFRAME_H4
    "D1":  16408,   # mt5.TIMEFRAME_D1
}

# Timeframes por defecto para descarga masiva
DEFAULT_TIMEFRAMES = ["M1", "M5", "H1"]

# ─── Parámetros de Feature Engineering ────────────────────────────────
FEATURE_PARAMS = {
    "rsi_period": 14,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "bb_period": 20,
    "bb_std": 2,
    "atr_period": 14,
    "ema_periods": [9, 21, 50, 200],
    "returns_lags": [1, 2, 3, 5, 10, 20],
    "volume_ma_period": 20,
}

# ─── Parámetros de Modelado ──────────────────────────────────────────
MODEL_PARAMS = {
    "test_size": 0.2,           # 20% para test
    "walk_forward_splits": 5,   # Walk-forward cross-validation
    "spike_threshold_std": 2.5, # Umbral para clasificar spikes (desv. estándar)
    "sequence_length": 60,      # Ventana de secuencia para LSTM
    "random_state": 42,
}

# ─── Cantidad de velas a descargar ───────────────────────────────────
DOWNLOAD_BARS = {
    "M1":  100_000,   # ~69 días
    "M5":  50_000,    # ~173 días
    "M15": 30_000,    # ~312 días
    "M30": 20_000,    # ~416 días
    "H1":  10_000,    # ~416 días
    "H4":  5_000,     # ~833 días
    "D1":  3_000,     # ~8.2 años
}
