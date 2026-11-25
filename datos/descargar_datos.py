"""
Paso 1 · Descarga de datos del clima y la calidad del aire de Popayán.

Fuente: Open-Meteo (https://open-meteo.com), gratis y sin API key.
  - Clima histórico: reanálisis ERA5 de Copernicus (hora a hora, desde 1940).
  - Calidad del aire: modelo CAMS de Copernicus (hora a hora, desde 2022 aprox.).
Ojo: son datos de MODELOS (reanálisis), no de una estación física en Popayán.
Eso hay que decirlo en el informe.

Uso (en la terminal de VS Code, dentro de esta carpeta):
    python descargar_datos.py
Crea:  clima_popayan.csv  y  aire_popayan.csv
Solo usa librerías que vienen con Python + pandas.
"""
import json
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

LAT, LON = 2.4448, -76.6147          # Popayán, Cauca
ZONA = "America/Bogota"
CARPETA = Path(__file__).parent

# El archivo histórico tiene unos 5 días de retraso, por eso pedimos hasta hace 7 días
FIN = (date.today() - timedelta(days=7)).isoformat()

CLIMA = {
    "url": "https://archive-api.open-meteo.com/v1/archive",
    "inicio": "2018-01-01",
    "variables": ["temperature_2m", "relative_humidity_2m", "precipitation",
                  "cloud_cover", "wind_speed_10m", "surface_pressure"],
    "salida": "clima_popayan.csv",
}
AIRE = {
    "url": "https://air-quality-api.open-meteo.com/v1/air-quality",
    "inicio": "2022-08-01",
    "variables": ["pm2_5", "pm10"],
    "salida": "aire_popayan.csv",
}


def descargar(cfg):
    url = (f"{cfg['url']}?latitude={LAT}&longitude={LON}"
           f"&start_date={cfg['inicio']}&end_date={FIN}"
           f"&hourly={','.join(cfg['variables'])}&timezone={ZONA.replace('/', '%2F')}")
    print("Descargando:", url)
    with urllib.request.urlopen(url, timeout=120) as r:
        datos = json.load(r)
    df = pd.DataFrame(datos["hourly"])          # la API devuelve listas: time, temperature_2m, ...
    df["time"] = pd.to_datetime(df["time"])
    df = df.rename(columns={"time": "fecha_hora"})
    df.to_csv(CARPETA / cfg["salida"], index=False)
    print(f"  -> {cfg['salida']}: {len(df)} filas, de {df.fecha_hora.min()} a {df.fecha_hora.max()}")
    print("  Valores faltantes por columna:")
    print(df.isna().sum().to_string())
    return df


if __name__ == "__main__":
    descargar(CLIMA)
    descargar(AIRE)
