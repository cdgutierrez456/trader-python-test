#!/usr/bin/env python3
"""
Script 01: Descarga de datos históricos.

Modos:
  1. MT5 (Windows): Conecta a MetaTrader 5 y descarga directamente
  2. Deriv API (Linux/WSL): Usa WebSocket API de Deriv
  3. Sintético (cualquier OS): Genera datos simulados para desarrollo

Uso:
  python scripts/01_download_data.py --mode synthetic
  python scripts/01_download_data.py --mode mt5
  python scripts/01_download_data.py --mode deriv --symbol boom_1000
"""
import argparse
import asyncio
import sys
from pathlib import Path

# Agregar el proyecto al path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ALL_SYMBOLS, DEFAULT_TIMEFRAMES, DATA_RAW
from src.utils.helpers import generate_synthetic_sample


def download_mt5():
    """Descarga datos desde MetaTrader 5."""
    from src.data_collection.mt5_connector import MT5Connector

    conn = MT5Connector()
    if not conn.connect():
        print("[ERROR] No se pudo conectar a MT5")
        print("  Verifica:")
        print("  1. MetaTrader 5 está abierto y logueado")
        print("  2. Las credenciales en .env son correctas")
        print("  3. Estás en Windows (MT5 no corre en Linux)")
        return

    try:
        results = conn.download_all(
            symbols=ALL_SYMBOLS,
            timeframes=DEFAULT_TIMEFRAMES,
            save=True
        )
        print(f"\n[RESUMEN] {len(results)} datasets descargados")
        for key, df in results.items():
            print(f"  {key}: {len(df):,} filas")
    finally:
        conn.disconnect()


async def download_deriv(symbol: str = "boom_1000", granularity: int = 60, count: int = 5000):
    """Descarga datos desde Deriv WebSocket API."""
    from src.data_collection.deriv_api import download_deriv_candles
    await download_deriv_candles(symbol, granularity, count, save=True)


def generate_synthetic():
    """Genera datos sintéticos para desarrollo."""
    configs = [
        ("Boom_1000_Index", "boom", 0.001),
        ("Boom_600_Index", "boom", 0.0017),
        ("Boom_300_Index", "boom", 0.0033),
        ("Crash_600_Index", "crash", 0.0017),
        ("Crash_300_Index", "crash", 0.0033),
    ]

    for name, stype, prob in configs:
        df = generate_synthetic_sample(
            n_rows=50_000,
            symbol_type=stype,
            spike_probability=prob
        )
        for tf in ["M1", "M5"]:
            filepath = DATA_RAW / f"{name}__{tf}.csv"
            if tf == "M5":
                # Resamplear a M5
                df_resampled = df.set_index("time").resample("5min").agg({
                    "open": "first", "high": "max", "low": "min",
                    "close": "last", "volume": "sum"
                }).dropna().reset_index()
                df_resampled.to_csv(filepath, index=False)
                print(f"  → {filepath.name}: {len(df_resampled)} filas")
            else:
                df.to_csv(filepath, index=False)
                print(f"  → {filepath.name}: {len(df)} filas")


def main():
    parser = argparse.ArgumentParser(description="Descarga datos históricos de índices sintéticos")
    parser.add_argument(
        "--mode", choices=["mt5", "deriv", "synthetic"],
        default="synthetic",
        help="Fuente de datos: mt5, deriv, o synthetic (default: synthetic)"
    )
    parser.add_argument("--symbol", default="boom_1000", help="Símbolo para Deriv API")
    parser.add_argument("--granularity", type=int, default=60, help="Granularidad en segundos (Deriv)")
    parser.add_argument("--count", type=int, default=5000, help="Número de velas (Deriv)")

    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  DESCARGA DE DATOS — Modo: {args.mode.upper()}")
    print(f"{'='*60}\n")

    if args.mode == "mt5":
        download_mt5()
    elif args.mode == "deriv":
        asyncio.run(download_deriv(args.symbol, args.granularity, args.count))
    else:
        generate_synthetic()

    print(f"\n[OK] Archivos en: {DATA_RAW}")
    print(f"     Archivos: {list(DATA_RAW.glob('*.csv'))}")


if __name__ == "__main__":
    main()
