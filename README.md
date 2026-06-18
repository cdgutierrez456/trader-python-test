# Synth Trading AI — Índices Sintéticos (Deriv / MetaTrader 5)

Sistema de trading algorítmico con modelos predictivos de IA para índices sintéticos
de Deriv: **Boom 1000/600/300** y **Crash 600/300**.

## Arquitectura del Proyecto

```
synth-trading-ai/
├── config/
│   └── settings.py              # Credenciales MT5, símbolos, timeframes
├── src/
│   ├── data_collection/
│   │   ├── mt5_connector.py     # Conexión y descarga de datos desde MT5
│   │   └── deriv_api.py         # (futuro) WebSocket API de Deriv
│   ├── features/
│   │   └── technical.py         # Feature engineering: indicadores técnicos
│   ├── models/
│   │   ├── baseline.py          # Modelos base (LogReg, RandomForest, XGBoost)
│   │   └── lstm_model.py        # (futuro) LSTM / Transformer
│   ├── strategies/
│   │   └── signal_engine.py     # Generación de señales de compra/venta
│   └── utils/
│       └── helpers.py           # Funciones auxiliares
├── scripts/
│   ├── 01_download_data.py      # Descarga masiva de datos históricos
│   ├── 02_explore_data.py       # EDA: Análisis exploratorio
│   ├── 03_build_features.py     # Pipeline de feature engineering
│   └── 04_train_model.py        # Entrenamiento y evaluación
├── notebooks/                   # Jupyter notebooks para exploración
├── data/
│   ├── raw/                     # CSVs crudos de MT5
│   └── processed/               # Datasets con features listos para ML
├── models/                      # Modelos entrenados (.pkl, .h5)
├── requirements.txt
└── README.md
```

## Roadmap — 4 Fases

### Fase 1: Datos (semana 1-2)
- [x] Conectar a MetaTrader 5 vía Python
- [x] Descargar datos históricos (OHLCV) multi-timeframe
- [x] Almacenar en CSV/Parquet para análisis offline
- [ ] (Opcional) Conectar a Deriv WebSocket API para datos en tiempo real

### Fase 2: Exploración y Features (semana 2-3)
- [x] EDA: distribución de retornos, volatilidad, patrones de spikes
- [x] Feature engineering: RSI, MACD, Bollinger, ATR, retornos logarítmicos
- [x] Análisis de correlación entre features
- [ ] Detección de spikes (Boom/Crash) con estadísticos

### Fase 3: Modelado (semana 3-5)
- [x] Baseline: clasificación binaria (spike sí/no)
- [ ] XGBoost con walk-forward validation
- [ ] LSTM con secuencias temporales
- [ ] Ensemble de modelos
- [ ] Backtesting con métricas (Sharpe, drawdown, win rate)

### Fase 4: Ejecución (semana 5+)
- [ ] Señales en tiempo real vía MT5
- [ ] Paper trading (cuenta demo)
- [ ] Dashboard de monitoreo
- [ ] Alertas Telegram/Discord

## Requisitos

```bash
# Windows (MT5 solo corre en Windows)
pip install MetaTrader5 pandas numpy scikit-learn xgboost ta matplotlib seaborn joblib

# Linux/WSL (sin MT5 nativo, usar datos exportados o Deriv API)
pip install pandas numpy scikit-learn xgboost ta matplotlib seaborn joblib
```

## Inicio Rápido

```bash
# 1. Configurar credenciales en config/settings.py
# 2. Descargar datos
python scripts/01_download_data.py

# 3. Explorar datos
python scripts/02_explore_data.py

# 4. Construir features
python scripts/03_build_features.py

# 5. Entrenar modelo
python scripts/04_train_model.py
```

## Notas sobre Índices Sintéticos

- **Boom 1000/600/300**: Se espera un spike alcista cada ~1000/600/300 ticks
- **Crash 600/300**: Se espera un spike bajista cada ~600/300 ticks
- Los spikes NO son determinísticos, son probabilísticos
- La distribución de retornos es fuertemente no-gaussiana (fat tails)
- Los datos de MT5 vienen en timeframes estándar (M1, M5, H1, etc.)
- Para capturar ticks individuales se necesita la Deriv WebSocket API

