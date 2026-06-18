#!/usr/bin/env python3
"""
Script 03: Pipeline de Feature Engineering.

Toma los CSVs crudos y genera datasets listos para ML
con todos los indicadores técnicos y labels.

Uso:
  python scripts/03_build_features.py
  python scripts/03_build_features.py --symbol Boom_1000_Index --timeframe M1 --threshold 2.5
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DATA_RAW, DATA_PROCESSED, MODEL_PARAMS
from src.features.technical import build_features, get_feature_columns
from src.utils.helpers import load_raw_data, detect_spike_direction, print_data_summary


def process_symbol(
    symbol_key: str,
    timeframe: str = "M1",
    spike_threshold: float = 2.5,
    save: bool = True
) -> pd.DataFrame:
    """
    Procesa un símbolo: carga datos, construye features, guarda resultado.

    Returns:
        DataFrame con features listo para ML
    """
    # Cargar datos crudos
    df = load_raw_data(symbol_key, timeframe)
    if df.empty:
        return pd.DataFrame()

    # Detectar dirección del spike
    direction = detect_spike_direction(symbol_key)
    print(f"  Dirección de spike: {direction}")

    # Construir features
    df_features = build_features(
        df,
        spike_direction=direction,
        spike_threshold=spike_threshold
    )

    print_data_summary(df_features, f"Features: {symbol_key} ({timeframe})")

    # Guardar
    if save and not df_features.empty:
        filepath = DATA_PROCESSED / f"{symbol_key}__{timeframe}__features.parquet"
        df_features.to_parquet(filepath, index=False)
        print(f"  → Guardado: {filepath.name}")

        # También guardar CSV para inspección
        csv_path = DATA_PROCESSED / f"{symbol_key}__{timeframe}__features.csv"
        df_features.head(1000).to_csv(csv_path, index=False)
        print(f"  → Preview CSV: {csv_path.name} (primeras 1000 filas)")

    # Mostrar features disponibles
    feature_cols = get_feature_columns(df_features)
    print(f"\n  Features para ML ({len(feature_cols)}):")
    for i, col in enumerate(feature_cols):
        print(f"    {i+1:2d}. {col}")

    return df_features


def process_all(spike_threshold: float = 2.5):
    """Procesa todos los CSVs disponibles."""
    csv_files = list(DATA_RAW.glob("*.csv"))
    if not csv_files:
        print("[ERROR] No hay CSVs en data/raw/")
        print("  Ejecuta primero: python scripts/01_download_data.py")
        return

    print(f"[INFO] Procesando {len(csv_files)} archivos...\n")

    results = {}
    for f in sorted(csv_files):
        parts = f.stem.split("__")
        if len(parts) >= 2:
            symbol_key = parts[0]
            timeframe = parts[1]
            print(f"\n{'─'*50}")
            df = process_symbol(symbol_key, timeframe, spike_threshold)
            if not df.empty:
                results[f.stem] = df

    print(f"\n{'='*50}")
    print(f"[RESUMEN] {len(results)} datasets procesados")
    for key, df in results.items():
        n_spikes = df["is_spike"].sum()
        print(f"  {key}: {len(df):,} filas | {n_spikes} spikes ({n_spikes/len(df)*100:.2f}%)")


def main():
    parser = argparse.ArgumentParser(description="Pipeline de Feature Engineering")
    parser.add_argument("--symbol", default=None, help="Símbolo específico (None = todos)")
    parser.add_argument("--timeframe", default="M1", help="Timeframe")
    parser.add_argument("--threshold", type=float, default=2.5, help="Umbral de spike en σ")

    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  FEATURE ENGINEERING — Umbral: {args.threshold}σ")
    print(f"{'='*60}\n")

    if args.symbol:
        process_symbol(args.symbol, args.timeframe, args.threshold)
    else:
        process_all(args.threshold)


if __name__ == "__main__":
    main()
