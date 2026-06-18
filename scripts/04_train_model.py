#!/usr/bin/env python3
"""
Script 04: Entrenamiento y evaluación de modelos.

Entrena modelos baseline y realiza walk-forward validation.

Uso:
  python scripts/04_train_model.py
  python scripts/04_train_model.py --symbol Boom_1000_Index --model xgboost
  python scripts/04_train_model.py --compare  # Compara todos los modelos
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DATA_PROCESSED, MODELS_DIR
from src.features.technical import get_feature_columns
from src.models.baseline import SpikePredictor, walk_forward_validation
from src.utils.helpers import print_data_summary


def load_feature_data(symbol_key: str, timeframe: str = "M1") -> pd.DataFrame:
    """Carga datos con features desde parquet."""
    pattern = f"*{symbol_key}*{timeframe}*features.parquet"
    files = list(DATA_PROCESSED.glob(pattern))

    if not files:
        # Intentar CSV
        pattern_csv = f"*{symbol_key}*{timeframe}*features.csv"
        files = list(DATA_PROCESSED.glob(pattern_csv))

    if not files:
        print(f"[ERROR] No hay features para {symbol_key} {timeframe}")
        print("  Ejecuta primero: python scripts/03_build_features.py")
        return pd.DataFrame()

    filepath = files[0]
    if filepath.suffix == ".parquet":
        df = pd.read_parquet(filepath)
    else:
        df = pd.read_csv(filepath, parse_dates=["time"])

    print(f"[OK] Cargado: {filepath.name} ({len(df)} filas)")
    return df


def train_single_model(
    symbol_key: str = "Boom_1000_Index",
    timeframe: str = "M1",
    model_type: str = "random_forest",
    do_walk_forward: bool = True
):
    """Entrena un modelo individual con walk-forward validation."""
    df = load_feature_data(symbol_key, timeframe)
    if df.empty:
        return

    feature_cols = get_feature_columns(df)
    target_col = "is_spike"

    print(f"\n[INFO] Features: {len(feature_cols)} | Target: {target_col}")
    print(f"[INFO] Distribución del target:")
    print(f"  0 (no spike): {(df[target_col] == 0).sum():,}")
    print(f"  1 (spike):    {(df[target_col] == 1).sum():,}")

    if do_walk_forward:
        # Walk-forward validation
        results = walk_forward_validation(
            df, feature_cols, target_col,
            model_type=model_type,
            n_splits=5
        )

        # Plot resultados
        plot_walk_forward_results(results, f"{symbol_key} ({model_type})")
    else:
        # Split simple temporal (80/20)
        split_idx = int(len(df) * 0.8)
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        predictor = SpikePredictor(model_type=model_type)
        metrics = predictor.train(
            train_df[feature_cols], train_df[target_col],
            test_df[feature_cols], test_df[target_col]
        )

        print(f"\n{'='*50}")
        print(f"  RESULTADOS — {model_type}")
        print(f"{'='*50}")
        for key, val in metrics.items():
            print(f"  {key}: {val:.4f}")

        # Feature importance
        imp = predictor.feature_importance(top_n=15)
        if not imp.empty:
            print(f"\n  Top Features:")
            for _, row in imp.iterrows():
                bar = "█" * int(row["importance"] * 50)
                print(f"    {row['feature']:25s} {row['importance']:.4f} {bar}")

        # Guardar modelo
        predictor.save(f"{symbol_key}__{timeframe}__{model_type}")

    return results if do_walk_forward else metrics


def compare_models(symbol_key: str = "Boom_1000_Index", timeframe: str = "M1"):
    """Compara múltiples modelos en el mismo dataset."""
    df = load_feature_data(symbol_key, timeframe)
    if df.empty:
        return

    feature_cols = get_feature_columns(df)
    target_col = "is_spike"

    model_types = ["logistic", "random_forest"]
    try:
        from xgboost import XGBClassifier
        model_types.append("xgboost")
    except ImportError:
        pass

    all_results = {}
    for model_type in model_types:
        print(f"\n{'='*60}")
        print(f"  MODELO: {model_type.upper()}")
        print(f"{'='*60}")

        results = walk_forward_validation(
            df, feature_cols, target_col,
            model_type=model_type,
            n_splits=5
        )
        all_results[model_type] = results["averages"]

    # Tabla comparativa
    print(f"\n{'='*60}")
    print(f"  COMPARACIÓN DE MODELOS — {symbol_key}")
    print(f"{'='*60}")
    comparison = pd.DataFrame(all_results).T
    print(comparison.to_string())

    # Plot comparación
    fig, ax = plt.subplots(figsize=(10, 5))
    metrics_to_plot = ["avg_precision", "avg_recall", "avg_f1"]
    x = np.arange(len(model_types))
    width = 0.25

    for i, metric in enumerate(metrics_to_plot):
        if metric in comparison.columns:
            values = [all_results[m].get(metric, 0) for m in model_types]
            ax.bar(x + i * width, values, width, label=metric.replace("avg_", "").capitalize())

    ax.set_xlabel("Modelo")
    ax.set_ylabel("Score")
    ax.set_title(f"Comparación de Modelos — {symbol_key}")
    ax.set_xticks(x + width)
    ax.set_xticklabels([m.replace("_", " ").title() for m in model_types])
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = DATA_PROCESSED / "plots" / f"{symbol_key}__model_comparison.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

    return all_results


def plot_walk_forward_results(results: dict, title: str):
    """Visualiza los resultados de walk-forward validation."""
    df = results["results_df"]

    fig, ax = plt.subplots(figsize=(10, 5))
    splits = df["split"]
    ax.plot(splits, df["val_precision"], "o-", label="Precision", color="#2196F3")
    ax.plot(splits, df["val_recall"], "s-", label="Recall", color="#4CAF50")
    ax.plot(splits, df["val_f1"], "^-", label="F1", color="#FF5722")

    if "val_auc_roc" in df.columns:
        ax.plot(splits, df["val_auc_roc"], "D-", label="AUC-ROC", color="#9C27B0")

    ax.set_xlabel("Split")
    ax.set_ylabel("Score")
    ax.set_title(f"Walk-Forward Validation — {title}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(splits)
    plt.tight_layout()

    save_path = DATA_PROCESSED / "plots" / f"{title.replace(' ', '_')}_wf_results.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Entrenamiento de modelos")
    parser.add_argument("--symbol", default="Boom_1000_Index", help="Símbolo")
    parser.add_argument("--timeframe", default="M1", help="Timeframe")
    parser.add_argument("--model", default="random_forest",
                       choices=["logistic", "random_forest", "xgboost"])
    parser.add_argument("--compare", action="store_true", help="Comparar todos los modelos")
    parser.add_argument("--no-wf", action="store_true", help="Sin walk-forward (split simple)")

    args = parser.parse_args()

    if args.compare:
        compare_models(args.symbol, args.timeframe)
    else:
        train_single_model(args.symbol, args.timeframe, args.model, not args.no_wf)


if __name__ == "__main__":
    main()
