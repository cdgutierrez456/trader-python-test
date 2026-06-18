"""
Conector Deriv WebSocket API — Datos tick-level en tiempo real.

Este módulo permite obtener datos de ticks directamente de Deriv
sin necesidad de MetaTrader 5, ideal para Linux/WSL.

Requiere:
- Cuenta Deriv con API token
- pip install websockets

Documentación: https://api.deriv.com/
"""
import json
import asyncio
import pandas as pd
from datetime import datetime
from pathlib import Path

try:
    import websockets
    WS_AVAILABLE = True
except ImportError:
    WS_AVAILABLE = False

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import DERIV_APP_ID, DERIV_API_TOKEN, DATA_RAW


# Mapeo de nombres legibles a IDs de Deriv
DERIV_SYMBOL_MAP = {
    "boom_1000": "BOOM1000",
    "boom_600":  "BOOM600",
    "boom_300":  "BOOM300",
    "crash_600": "CRASH600",
    "crash_300": "CRASH300",
    # Volatility indices (extras)
    "vol_10":    "R_10",
    "vol_25":    "R_25",
    "vol_50":    "R_50",
    "vol_75":    "R_75",
    "vol_100":   "R_100",
}

DERIV_WS_URL = f"wss://ws.derivws.com/websockets/v3?app_id={DERIV_APP_ID}"


class DerivAPI:
    """Interactúa con la API WebSocket de Deriv para datos tick-level."""

    def __init__(self):
        self.ws = None
        self.ticks_buffer = []

    async def connect(self):
        """Abre conexión WebSocket con Deriv."""
        if not WS_AVAILABLE:
            print("[ERROR] websockets no instalado: pip install websockets")
            return False

        if not DERIV_APP_ID:
            print("[ERROR] DERIV_APP_ID no configurado en .env")
            return False

        self.ws = await websockets.connect(DERIV_WS_URL)
        print("[OK] Conectado a Deriv WebSocket API")

        # Autenticar si hay token
        if DERIV_API_TOKEN:
            await self.ws.send(json.dumps({
                "authorize": DERIV_API_TOKEN
            }))
            resp = await self.ws.recv()
            auth = json.loads(resp)
            if "error" in auth:
                print(f"[ERROR] Auth: {auth['error']['message']}")
                return False
            print(f"[OK] Autenticado: {auth.get('authorize', {}).get('email', 'N/A')}")

        return True

    async def get_candles(
        self,
        symbol: str,
        granularity: int = 60,
        count: int = 5000,
        start: int = None,
        end: int = None
    ) -> pd.DataFrame:
        """
        Obtiene velas históricas (OHLC) de Deriv.

        Args:
            symbol: Clave del símbolo (e.g., "boom_1000")
            granularity: Segundos por vela (60=M1, 300=M5, 3600=H1, 86400=D1)
            count: Número de velas
            start: Unix timestamp inicio (opcional)
            end: Unix timestamp fin (opcional)

        Returns:
            DataFrame con time, open, high, low, close
        """
        deriv_symbol = DERIV_SYMBOL_MAP.get(symbol, symbol)

        request = {
            "ticks_history": deriv_symbol,
            "adjust_start_time": 1,
            "count": count,
            "end": end or "latest",
            "granularity": granularity,
            "style": "candles",
        }
        if start:
            request["start"] = start

        await self.ws.send(json.dumps(request))
        resp = await self.ws.recv()
        data = json.loads(resp)

        if "error" in data:
            print(f"[ERROR] {data['error']['message']}")
            return pd.DataFrame()

        candles = data.get("candles", [])
        if not candles:
            print(f"[WARN] Sin datos para {deriv_symbol}")
            return pd.DataFrame()

        df = pd.DataFrame(candles)
        df["time"] = pd.to_datetime(df["epoch"], unit="s")
        df = df.rename(columns={"open": "open", "high": "high", "low": "low", "close": "close"})
        df = df[["time", "open", "high", "low", "close"]].copy()

        # Convertir a float
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col].astype(float)

        print(f"[OK] {deriv_symbol} ({granularity}s): {len(df)} velas")
        return df

    async def stream_ticks(self, symbol: str, callback=None, max_ticks: int = None):
        """
        Suscripción a ticks en tiempo real (streaming).

        Args:
            symbol: Clave del símbolo
            callback: Función que recibe cada tick dict
            max_ticks: Máximo de ticks antes de detener (None = infinito)
        """
        deriv_symbol = DERIV_SYMBOL_MAP.get(symbol, symbol)

        await self.ws.send(json.dumps({
            "ticks": deriv_symbol,
            "subscribe": 1
        }))

        count = 0
        async for message in self.ws:
            data = json.loads(message)
            if "tick" in data:
                tick = data["tick"]
                tick_data = {
                    "time": datetime.fromtimestamp(tick["epoch"]),
                    "symbol": tick["symbol"],
                    "quote": float(tick["quote"]),
                    "ask": float(tick.get("ask", tick["quote"])),
                    "bid": float(tick.get("bid", tick["quote"])),
                }
                self.ticks_buffer.append(tick_data)

                if callback:
                    callback(tick_data)

                count += 1
                if max_ticks and count >= max_ticks:
                    break

        return pd.DataFrame(self.ticks_buffer)

    async def disconnect(self):
        """Cierra la conexión WebSocket."""
        if self.ws:
            await self.ws.close()
            print("[OK] Desconectado de Deriv API")

    def get_ticks_df(self) -> pd.DataFrame:
        """Retorna los ticks acumulados como DataFrame."""
        return pd.DataFrame(self.ticks_buffer)

    def clear_buffer(self):
        """Limpia el buffer de ticks."""
        self.ticks_buffer = []


async def download_deriv_candles(
    symbol: str = "boom_1000",
    granularity: int = 60,
    count: int = 5000,
    save: bool = True
):
    """Helper para descarga rápida desde línea de comandos."""
    api = DerivAPI()
    connected = await api.connect()
    if not connected:
        return pd.DataFrame()

    try:
        df = await api.get_candles(symbol, granularity, count)
        if save and not df.empty:
            tf_map = {60: "M1", 300: "M5", 900: "M15", 3600: "H1", 86400: "D1"}
            tf_name = tf_map.get(granularity, f"{granularity}s")
            filename = f"deriv_{symbol}__{tf_name}.csv"
            df.to_csv(DATA_RAW / filename, index=False)
            print(f"[OK] Guardado: {filename}")
        return df
    finally:
        await api.disconnect()


if __name__ == "__main__":
    # Uso: python -m src.data_collection.deriv_api
    asyncio.run(download_deriv_candles("boom_1000", 60, 5000))
