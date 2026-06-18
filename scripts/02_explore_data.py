#!/usr/bin/env python3
"""
Script 02: Análisis Exploratorio de Datos (EDA).

Genera visualizaciones clave para entender el comportamiento
de los índices sintéticos antes de modelar.

Uso:
  python scripts/02_explore_data.py
  python scripts/02_explore_data.py --symbol Boom_1000_Index --timeframe M1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DATA_RAW, DATA_PROCESSED
from src.utils.helpers import load_raw_data, print_data_summary, detect_spike_direction


def plot_price_series(df: pd.DataFrame, title: str, save_path: Path = None):
    """Gráfico de precios con volumen."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[3, 1], sharex=True)

    # Precio
    axes[0].plot(df["time"], df["close"], linewidth=0.5, color="#2196F3")
    axes[0].set_ylabel("Close Price")
    axes[0].set_title(f"{title} — Serie de Precios")
    axes[0].grid(True, alpha=0.3)

    # Volumen
    if "volume" in df.columns:
        axes[1].bar(df["time"], df["volume"], width=0.001, color="#90CAF9", alpha=0.7)
        axes[1].set_ylabel("Volume")

    axes[1].set_xlabel("Time")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_returns_distribution(df: pd.DataFrame, title: str, save_path: Path = None):
    """Distribución de retornos logarítmicos vs distribución normal."""
    returns = np.log(df["close"] / df["close"].shift(1)).dropna()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histograma
    axes[0].hist(returns, bins=200, density=True, alpha=0.7, color="#4CAF50", edgecolor="none")

    # Overlay normal
    x = np.linspace(returns.min(), returns.max(), 200)
    from scipy.stats import norm
    axes[0].plot(x, norm.pdf(x, returns.mean(), returns.std()), "r-", linewidth=2, label="Normal")
    axes[0].set_title(f"{title} — Distribución de Retornos")
    axes[0].set_xlabel("Log Return")
    axes[0].legend()
    axes[0].set_xlim(-0.02, 0.02)

    # QQ Plot manual
    sorted_returns = np.sort(returns)
    theoretical = norm.ppf(np.linspace(0.001, 0.999, len(sorted_returns)))
    axes[1].scatter(theoretical, sorted_returns, s=1, alpha=0.3, color="#FF5722")
    axes[1].plot(
        [theoretical.min(), theoretical.max()],
        [theoretical.min() * returns.std(), theoretical.max() * returns.std()],
        "k--", linewidth=1
    )
    axes[1].set_title("QQ Plot (vs Normal)")
    axes[1].set_xlabel("Quantiles Teóricos")
    axes[1].set_ylabel("Quantiles Observados")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

    # Estadísticas
    print(f"\n  Estadísticas de Retornos ({title}):")
    print(f"    Media:     {returns.mean():.6f}")
    print(f"    Std:       {returns.std():.6f}")
    print(f"    Skewness:  {returns.skew():.4f}")
    print(f"    Kurtosis:  {returns.kurtosis():.4f}")
    print(f"    Min:       {returns.min():.6f}")
    print(f"    Max:       {returns.max():.6f}")


def plot_spike_analysis(df: pd.DataFrame, title: str, direction: str = "up", save_path: Path = None):
    """Análisis visual de spikes."""
    returns = np.log(df["close"] / df["close"].shift(1)).dropna()
    mean_r = returns.mean()
    std_r = returns.std()

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # Retornos con umbrales
    axes[0].plot(df["time"].iloc[1:], returns.values, linewidth=0.3, alpha=0.5, color="gray")

    for mult, color, label in [(2, "orange", "2σ"), (2.5, "red", "2.5σ"), (3, "darkred", "3σ")]:
        if direction == "up":
            threshold = mean_r + mult * std_r
            axes[0].axhline(y=threshold, color=color, linestyle="--", alpha=0.7, label=f"{label}: {threshold:.5f}")
        else:
            threshold = mean_r - mult * std_r
            axes[0].axhline(y=threshold, color=color, linestyle="--", alpha=0.7, label=f"{label}: {threshold:.5f}")

    axes[0].set_title(f"{title} — Retornos con Umbrales de Spike")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Conteo de spikes por umbral
    thresholds = np.arange(1.5, 4.5, 0.25)
    spike_counts = []
    for t in thresholds:
        if direction == "up":
            count = (returns > mean_r + t * std_r).sum()
        else:
            count = (returns < mean_r - t * std_r).sum()
        spike_counts.append(count)

    axes[1].bar(thresholds, spike_counts, width=0.2, color="#E91E63", alpha=0.8)
    axes[1].set_xlabel("Umbral (múltiplos de σ)")
    axes[1].set_ylabel("Cantidad de Spikes")
    axes[1].set_title("Spikes por Umbral")

    for i, (t, c) in enumerate(zip(thresholds, spike_counts)):
        axes[1].text(t, c + max(spike_counts)*0.02, str(c), ha="center", fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_autocorrelation(df: pd.DataFrame, title: str, max_lags: int = 50, save_path: Path = None):
    """Autocorrelación de retornos y retornos al cuadrado."""
    returns = np.log(df["close"] / df["close"].shift(1)).dropna()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ACF retornos
    acf_vals = [returns.autocorr(lag=i) for i in range(1, max_lags + 1)]
    axes[0].bar(range(1, max_lags + 1), acf_vals, color="#2196F3", alpha=0.7)
    axes[0].axhline(y=1.96/np.sqrt(len(returns)), color="r", linestyle="--", alpha=0.5)
    axes[0].axhline(y=-1.96/np.sqrt(len(returns)), color="r", linestyle="--", alpha=0.5)
    axes[0].set_title(f"ACF Retornos")
    axes[0].set_xlabel("Lag")

    # ACF retornos^2 (detecta clustering de volatilidad)
    returns_sq = returns ** 2
    acf_sq = [returns_sq.autocorr(lag=i) for i in range(1, max_lags + 1)]
    axes[1].bar(range(1, max_lags + 1), acf_sq, color="#FF9800", alpha=0.7)
    axes[1].axhline(y=1.96/np.sqrt(len(returns)), color="r", linestyle="--", alpha=0.5)
    axes[1].axhline(y=-1.96/np.sqrt(len(returns)), color="r", linestyle="--", alpha=0.5)
    axes[1].set_title(f"ACF Retornos² (Volatilidad)")
    axes[1].set_xlabel("Lag")

    fig.suptitle(f"{title} — Autocorrelación", fontsize=13)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def run_eda(symbol_key: str = "Boom_1000_Index", timeframe: str = "M1"):
    """Ejecuta el EDA completo para un símbolo."""
    df = load_raw_data(symbol_key, timeframe)
    if df.empty:
        print("[ERROR] No hay datos para analizar")
        return

    title = f"{symbol_key} ({timeframe})"
    direction = detect_spike_direction(symbol_key)

    print_data_summary(df, title)

    # Crear directorio para plots
    plots_dir = DATA_PROCESSED / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{symbol_key}__{timeframe}"

    plot_price_series(df, title, plots_dir / f"{prefix}_price.png")
    plot_returns_distribution(df, title, plots_dir / f"{prefix}_returns.png")
    plot_spike_analysis(df, title, direction, plots_dir / f"{prefix}_spikes.png")
    plot_autocorrelation(df, title, save_path=plots_dir / f"{prefix}_acf.png")

    print(f"\n[OK] Plots guardados en: {plots_dir}")


def main():
    parser = argparse.ArgumentParser(description="Análisis Exploratorio de Datos")
    parser.add_argument("--symbol", default="Boom_1000_Index", help="Clave del símbolo")
    parser.add_argument("--timeframe", default="M1", help="Timeframe")
    parser.add_argument("--all", action="store_true", help="Analizar todos los símbolos disponibles")

    args = parser.parse_args()

    if args.all:
        csv_files = list(DATA_RAW.glob("*.csv"))
        for f in csv_files:
            parts = f.stem.split("__")
            if len(parts) == 2:
                run_eda(parts[0], parts[1])
    else:
        run_eda(args.symbol, args.timeframe)


if __name__ == "__main__":
    main()
