"""
Conector MetaTrader 5 — Descarga de datos históricos OHLCV.

Requiere:
- Windows (MT5 no corre nativamente en Linux)
- MetaTrader 5 instalado con cuenta Deriv activa
- pip install MetaTrader5

Para Linux/WSL: usa los CSVs exportados o la Deriv WebSocket API.
"""
import sys
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

# Importar MT5 solo si estamos en Windows
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False
    print("[WARN] MetaTrader5 no disponible. Usa CSVs exportados o Deriv API.")

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import (
    MT5_LOGIN, MT5_PASSWORD, MT5_SERVER, MT5_PATH,
    SYMBOLS, TIMEFRAMES, DOWNLOAD_BARS, DATA_RAW
)


class MT5Connector:
    """Gestiona la conexión a MetaTrader 5 y descarga de datos."""

    def __init__(self):
        self.connected = False

    def connect(self) -> bool:
        """Inicializa y conecta a MetaTrader 5."""
        if not MT5_AVAILABLE:
            print("[ERROR] MetaTrader5 no está instalado.")
            return False

        if not mt5.initialize(path=MT5_PATH):
            print(f"[ERROR] mt5.initialize() falló: {mt5.last_error()}")
            return False

        authorized = mt5.login(
            login=MT5_LOGIN,
            password=MT5_PASSWORD,
            server=MT5_SERVER
        )

        if not authorized:
            print(f"[ERROR] Login fallido: {mt5.last_error()}")
            mt5.shutdown()
            return False

        account = mt5.account_info()
        print(f"[OK] Conectado a {account.server}")
        print(f"     Cuenta: {account.login} | Balance: {account.balance} {account.currency}")
        self.connected = True
        return True

    def disconnect(self):
        """Cierra conexión con MT5."""
        if MT5_AVAILABLE and self.connected:
            mt5.shutdown()
            self.connected = False
            print("[OK] Desconectado de MT5")

    def list_symbols(self, filter_text: str = "") -> list:
        """Lista símbolos disponibles en el broker."""
        if not self.connected:
            return []

        symbols = mt5.symbols_get()
        if filter_text:
            symbols = [s for s in symbols if filter_text.lower() in s.name.lower()]

        return [{"name": s.name, "description": s.description} for s in symbols]

    def get_rates(
        self,
        symbol: str,
        timeframe: str = "M1",
        bars: int = 10_000,
        date_from: datetime = None
    ) -> pd.DataFrame:
        """
        Descarga velas históricas de MT5.

        Args:
            symbol: Nombre exacto del símbolo (e.g., "Boom 1000 Index")
            timeframe: Clave del timeframe (M1, M5, H1, etc.)
            bars: Número de velas a descargar
            date_from: Fecha desde la cual descargar (None = desde ahora hacia atrás)

        Returns:
            DataFrame con columnas: time, open, high, low, close, tick_volume, spread
        """
        if not self.connected:
            print("[ERROR] No conectado a MT5")
            return pd.DataFrame()

        tf = TIMEFRAMES.get(timeframe)
        if tf is None:
            print(f"[ERROR] Timeframe '{timeframe}' no reconocido. Opciones: {list(TIMEFRAMES.keys())}")
            return pd.DataFrame()

        # Verificar que el símbolo existe
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            print(f"[ERROR] Símbolo '{symbol}' no encontrado. Usa list_symbols() para ver disponibles.")
            return pd.DataFrame()

        # Habilitar el símbolo si no está visible
        if not symbol_info.visible:
            mt5.symbol_select(symbol, True)

        # Descargar datos
        if date_from:
            rates = mt5.copy_rates_from(symbol, tf, date_from, bars)
        else:
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, bars)

        if rates is None or len(rates) == 0:
            print(f"[ERROR] No se obtuvieron datos para {symbol} {timeframe}: {mt5.last_error()}")
            return pd.DataFrame()

        # Convertir a DataFrame
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df.rename(columns={"tick_volume": "volume"})

        print(f"[OK] {symbol} {timeframe}: {len(df)} velas | {df['time'].iloc[0]} → {df['time'].iloc[-1]}")
        return df

    def get_ticks(
        self,
        symbol: str,
        date_from: datetime = None,
        count: int = 100_000
    ) -> pd.DataFrame:
        """
        Descarga datos tick-level (más granular que velas).

        Args:
            symbol: Nombre del símbolo
            date_from: Fecha de inicio
            count: Número de ticks

        Returns:
            DataFrame con bid, ask, last, volume, time_msc
        """
        if not self.connected:
            return pd.DataFrame()

        if date_from is None:
            date_from = datetime.now() - timedelta(hours=1)

        ticks = mt5.copy_ticks_from(symbol, date_from, count, mt5.COPY_TICKS_ALL)

        if ticks is None or len(ticks) == 0:
            print(f"[ERROR] No ticks para {symbol}: {mt5.last_error()}")
            return pd.DataFrame()

        df = pd.DataFrame(ticks)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df["time_msc"] = pd.to_datetime(df["time_msc"], unit="ms")

        print(f"[OK] Ticks {symbol}: {len(df)} | {df['time'].iloc[0]} → {df['time'].iloc[-1]}")
        return df

    def download_all(
        self,
        symbols: list = None,
        timeframes: list = None,
        save: bool = True
    ) -> dict:
        """
        Descarga masiva de datos para múltiples símbolos y timeframes.

        Returns:
            Dict con claves "symbol__timeframe" y valores DataFrame
        """
        symbols = symbols or list(SYMBOLS.values())
        timeframes = timeframes or ["M1", "M5", "H1"]
        results = {}

        for symbol in symbols:
            for tf in timeframes:
                bars = DOWNLOAD_BARS.get(tf, 10_000)
                key = f"{symbol.replace(' ', '_')}__{tf}"

                df = self.get_rates(symbol, tf, bars)

                if not df.empty:
                    results[key] = df
                    if save:
                        filepath = DATA_RAW / f"{key}.csv"
                        df.to_csv(filepath, index=False)
                        print(f"     → Guardado: {filepath.name}")

        return results


def download_offline_csv(symbol: str, timeframe: str, output_dir: str = None):
    """
    Helper para descargar un CSV individual.
    Uso: python -m src.data_collection.mt5_connector
    """
    connector = MT5Connector()
    if connector.connect():
        try:
            bars = DOWNLOAD_BARS.get(timeframe, 10_000)
            df = connector.get_rates(symbol, timeframe, bars)
            if not df.empty:
                out = Path(output_dir) if output_dir else DATA_RAW
                filename = f"{symbol.replace(' ', '_')}__{timeframe}.csv"
                df.to_csv(out / filename, index=False)
                print(f"[OK] Guardado: {filename} ({len(df)} filas)")
        finally:
            connector.disconnect()


if __name__ == "__main__":
    # Ejemplo de uso rápido
    conn = MT5Connector()
    if conn.connect():
        try:
            # Listar símbolos de Boom/Crash
            print("\n=== Símbolos Disponibles (Boom/Crash) ===")
            for s in conn.list_symbols("Boom"):
                print(f"  {s['name']}: {s['description']}")
            for s in conn.list_symbols("Crash"):
                print(f"  {s['name']}: {s['description']}")

            # Descarga masiva
            print("\n=== Descarga Masiva ===")
            conn.download_all()
        finally:
            conn.disconnect()
