"""
Paso 6 · App en Streamlit: pronóstico de la temperatura de Popayán.

Usa los modelos finales del notebook 05_mejoras:
  - Próxima hora: promedio de 3 redes recurrentes entrenadas con semillas distintas.
  - Próximas 24 horas: ensamble de la red de 24 salidas + regresión lineal de 24 salidas.

Correr desde la carpeta PROYECTO FINAL:
    streamlit run app/app.py
"""
import json
import sys
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "notebooks"))      # para usar las MISMAS funciones del entrenamiento
import utilidades as u                         # noqa: E402
from redes import RecurrenteMulti              # noqa: E402

st.set_page_config(page_title="Clima Popayán · Redes recurrentes", page_icon="🌦️", layout="wide")


# ---------- Carga (una sola vez gracias a la caché de Streamlit) ----------
@st.cache_resource
def cargar_modelos():
    def red(archivo):
        """Devuelve la lista de redes guardadas en el archivo (una o varias) y el tipo de celda."""
        g = torch.load(RAIZ / "modelos" / archivo, map_location="cpu")
        redes = []
        for estado in g.get("estados", [g.get("estado")]):
            m = RecurrenteMulti(len(u.VARIABLES), g["celda"], g["oculto"], salidas=g["salidas"])
            m.load_state_dict(estado); m.eval()
            redes.append(m)
        return redes, g["celda"]
    esc = joblib.load(RAIZ / "modelos" / "escaladores.joblib")
    lineales = joblib.load(RAIZ / "modelos" / "lineales.joblib")
    return {"red_1h": red("red_1h.pt"), "red_24h": red("red_24h.pt"), "lineales": lineales,
            "esc_X": esc["X"], "esc_y": esc["y"]}


@st.cache_data
def cargar_datos():
    return u.cargar_clima(RAIZ / "datos" / "clima_popayan.csv")


def pronosticar(ventana_df):
    """ventana_df: las últimas u.VENTANA horas con las columnas de u.VARIABLES (sin escalar).
    Devuelve (próxima hora en °C, vector de las próximas 24 horas en °C)."""
    M = cargar_modelos()
    X = M["esc_X"].transform(ventana_df[u.VARIABLES]).astype(np.float32)[np.newaxis]   # (1, horas, 8)
    plano = X.reshape(1, -1)
    with torch.no_grad():
        p1 = np.mean([m(torch.from_numpy(X)).numpy().ravel() for m in M["red_1h"][0]], axis=0)   # promedio de 3 redes
        red_24h = M["red_24h"][0][0](torch.from_numpy(X)).numpy().ravel()
    p24 = (red_24h + M["lineales"]["lineal_24h"].predict(plano).ravel()) / 2   # ensamble red + lineal
    a_grados = lambda v: v * M["esc_y"].scale_[0] + M["esc_y"].mean_[0]
    return float(a_grados(p1)[0]), a_grados(p24)


def datos_en_vivo():
    """Últimos días reales desde la API de pronóstico de Open-Meteo."""
    url = ("https://api.open-meteo.com/v1/forecast?latitude=2.4448&longitude=-76.6147"
           f"&hourly={','.join(u.VARIABLES_CLIMA)}&past_days=3&forecast_days=1&timezone=America%2FBogota")
    with urllib.request.urlopen(url, timeout=30) as r:
        df = pd.DataFrame(json.load(r)["hourly"])
    df["fecha_hora"] = pd.to_datetime(df["time"])
    df = df.drop(columns="time").set_index("fecha_hora")
    ahora = pd.Timestamp.now(tz="America/Bogota").tz_localize(None).floor("h")
    return u.agregar_hora_ciclica(df.loc[:ahora].dropna())


def grafica_pronostico(ventana, p24, real=None):
    inicio = ventana.index[-1]
    horas = pd.date_range(inicio + pd.Timedelta(hours=1), periods=u.HORIZONTES, freq="h")
    g = pd.DataFrame({f"Últimas {u.VENTANA} h": ventana[u.OBJETIVO]})
    g = g.reindex(g.index.union(horas))
    g.loc[horas, "Pronóstico 24 h"] = p24
    g.loc[inicio, "Pronóstico 24 h"] = ventana[u.OBJETIVO].iloc[-1]   # une las dos curvas
    if real is not None:
        g.loc[horas, "Real"] = real
    st.line_chart(g, y_label="°C")


# ---------- Interfaz ----------
modelos = cargar_modelos()
st.title("🌦️ Pronóstico de la temperatura de Popayán")
st.caption(f"Próxima hora: promedio de 3 redes {modelos['red_1h'][1]}. Próximas 24 horas: red {modelos['red_24h'][1]} "
           "+ regresión lineal. Redes en PyTorch entrenadas 50 épocas con datos horarios 2018-2023 "
           "(reanálisis ERA5, Open-Meteo). "
           f"Mira las últimas {u.VENTANA} horas y pronostica la próxima hora y el día siguiente.")

pestana_hist, pestana_vivo, pestana_modelos = st.tabs(["📅 Probar con datos históricos", "📡 Pronóstico en vivo",
                                                        "📊 Comparación de modelos"])

with pestana_hist:
    clima = cargar_datos()
    _, _, prueba = u.partir(clima)
    st.write("Escoge un momento del periodo de **prueba** (2025-2026): datos que el modelo nunca vio al entrenar.")
    c1, c2 = st.columns(2)
    fecha = c1.date_input("Fecha", value=pd.Timestamp("2025-07-15").date(),
                          min_value=(prueba.index.min() + pd.Timedelta(days=2)).date(),
                          max_value=(prueba.index.max() - pd.Timedelta(days=2)).date())
    hora = c2.slider("Hora", 0, 23, 12)
    momento = pd.Timestamp(fecha) + pd.Timedelta(hours=hora)

    ventana = clima.loc[:momento].iloc[-u.VENTANA:]
    p1, p24 = pronosticar(ventana)
    siguientes = clima[u.OBJETIVO].loc[momento + pd.Timedelta(hours=1):].iloc[:u.HORIZONTES].values
    real = siguientes[0]
    ingenuo = ventana[u.OBJETIVO].iloc[-1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Pronóstico próxima hora ({momento + pd.Timedelta(hours=1):%H:%M})", f"{p1:.1f} °C",
              f"{p1 - real:+.2f} °C vs. real", delta_color="off")
    m2.metric("Temperatura real", f"{real:.1f} °C")
    m3.metric("Ingenuo (igual a la hora anterior)", f"{ingenuo:.1f} °C", f"{ingenuo - real:+.2f} °C vs. real",
              delta_color="off")
    m4.metric("Error medio del pronóstico de 24 h", f"{np.abs(p24 - siguientes).mean():.2f} °C")
    grafica_pronostico(ventana, p24, siguientes)

with pestana_vivo:
    st.write("Descarga las últimas horas reales de Popayán desde Open-Meteo y pronostica el día siguiente.")
    if st.button("Obtener pronóstico ahora"):
        try:
            vivo = datos_en_vivo()
            ventana = vivo.iloc[-u.VENTANA:]
            ultima = ventana.index[-1]
            p1, p24 = pronosticar(ventana)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(f"Ahora ({ultima:%H:%M})", f"{ventana[u.OBJETIVO].iloc[-1]:.1f} °C")
            c2.metric(f"En 1 hora ({ultima + pd.Timedelta(hours=1):%H:%M})", f"{p1:.1f} °C")
            c3.metric("Máxima próximas 24 h", f"{p24.max():.1f} °C")
            c4.metric("Mínima próximas 24 h", f"{p24.min():.1f} °C")
            grafica_pronostico(ventana, p24)
        except Exception as e:
            st.error(f"No se pudieron descargar los datos en vivo (¿hay internet?): {e}")

with pestana_modelos:
    st.subheader("Próxima hora")
    st.write("Error en el conjunto de prueba (2025-2026). Menor MAE es mejor.")
    t1 = pd.read_csv(RAIZ / "modelos" / "resultados_1h.csv", index_col=0)
    t4 = pd.read_csv(RAIZ / "modelos" / "resultados.csv", index_col=0)[["MAE (°C)"]]
    tabla = pd.concat([t4, t1[~t1.index.isin(["Ingenuo", "Regresión lineal"])]]).sort_values("MAE (°C)")
    st.dataframe(tabla.round(3))
    st.bar_chart(tabla["MAE (°C)"], horizontal=True, x_label="MAE (°C)")
    st.subheader("Próximas 24 horas")
    st.dataframe(pd.read_csv(RAIZ / "modelos" / "resultados_24h.csv", index_col=0))
