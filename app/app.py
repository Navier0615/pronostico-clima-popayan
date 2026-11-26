"""
Paso 6 · App en Streamlit: pronóstico de la temperatura de Popayán.

Usa los modelos finales:
  - Próxima hora: la LSTM del notebook 04_modelos (modelos/lstm.pt).
  - Próximas 24 horas: la LSTM de 24 salidas del notebook 05_pronostico_24h (modelos/lstm_24h.pt).

Diseño:
  - Los colores, las fuentes y los modos claro/oscuro están en .streamlit/config.toml.
  - estilos.css (en esta carpeta) da forma a la portada, las tarjetas y la franja de horas.
  - Las gráficas son de Altair con el tema de Streamlit, así cambian solas entre claro y oscuro.

Correr desde la carpeta PROYECTO FINAL:
    streamlit run app/app.py
"""
import base64
import json
import sys
import urllib.request
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "notebooks"))      # para usar las MISMAS funciones del entrenamiento
import utilidades as u                         # noqa: E402
from redes import LSTM, RecurrenteMulti        # noqa: E402

st.set_page_config(page_title="Clima Popayán · Pronóstico con redes recurrentes", page_icon="🌦️",
                   layout="wide", initial_sidebar_state="collapsed")

# Colores de las series (tonos medios que se leen bien en fondo claro y oscuro)
AZUL, TEJA, GRIS = "#3E82BF", "#D06A3A", "#8C97A3"
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]


# ---------- Carga (una sola vez gracias a la caché de Streamlit) ----------
@st.cache_resource
def cargar_modelos():
    # Próxima hora: la LSTM del paso 4
    g1 = torch.load(RAIZ / "modelos" / "lstm.pt", map_location="cpu")
    lstm_1h = LSTM(len(u.VARIABLES), g1["oculto"])
    lstm_1h.load_state_dict(g1["estado"]); lstm_1h.eval()
    # Próximas 24 horas: la LSTM de 24 salidas del paso 5
    # (si todavía no se ha corrido el notebook 05, se usa la regresión lineal de 24 salidas)
    lstm_24h, lineal_24h = None, None
    if (RAIZ / "modelos" / "lstm_24h.pt").exists():
        g24 = torch.load(RAIZ / "modelos" / "lstm_24h.pt", map_location="cpu")
        lstm_24h = RecurrenteMulti(len(u.VARIABLES), "LSTM", g24["oculto"], salidas=g24["salidas"])
        lstm_24h.load_state_dict(g24["estado"]); lstm_24h.eval()
    else:
        lineal_24h = joblib.load(RAIZ / "modelos" / "lineales.joblib")["lineal_24h"]
    esc = joblib.load(RAIZ / "modelos" / "escaladores.joblib")
    return {"lstm_1h": lstm_1h, "lstm_24h": lstm_24h, "lineal_24h": lineal_24h,
            "esc_X": esc["X"], "esc_y": esc["y"]}


@st.cache_data
def cargar_datos():
    return u.cargar_clima(RAIZ / "datos" / "clima_popayan.csv")


def pronosticar(ventana_df):
    """ventana_df: las últimas u.VENTANA horas con las columnas de u.VARIABLES (sin escalar).
    Devuelve (próxima hora en °C, vector de las próximas 24 horas en °C)."""
    M = cargar_modelos()
    X = M["esc_X"].transform(ventana_df[u.VARIABLES]).astype(np.float32)[np.newaxis]   # (1, horas, 8)
    with torch.no_grad():
        p1 = M["lstm_1h"](torch.from_numpy(X)).numpy().ravel()      # LSTM: próxima hora
        if M["lstm_24h"] is not None:
            p24 = M["lstm_24h"](torch.from_numpy(X)).numpy().ravel()    # LSTM de 24 salidas: próximas 24 horas
        else:
            p24 = M["lineal_24h"].predict(X.reshape(1, -1)).ravel()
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


# ---------- Piezas visuales ----------
def num(v, d=1):
    """Número con coma decimal, como se escribe en Colombia."""
    return f"{v:.{d}f}".replace(".", ",")


def fecha_larga(t):
    return f"{t.day} de {MESES[t.month - 1]} de {t.year}, {t:%H:%M}"


ICONOS = {
    "sol": '<circle cx="24" cy="24" r="9" fill="#F2B33D"/><g stroke="#F2B33D" stroke-width="3" stroke-linecap="round">'
           '<path d="M24 4v6M24 38v6M4 24h6M38 24h6M9.9 9.9l4.2 4.2M33.9 33.9l4.2 4.2M9.9 38.1l4.2-4.2M33.9 14.1l4.2-4.2"/></g>',
    "luna": '<path d="M30 6a16 16 0 1 0 12 26A14 14 0 0 1 30 6z" fill="#C9D3E0"/>',
    "parcial": '<circle cx="18" cy="17" r="7" fill="#F2B33D"/><g stroke="#F2B33D" stroke-width="2.5" stroke-linecap="round">'
               '<path d="M18 3v4M5 17H1M8 7l2.6 2.6M28 7l-2.6 2.6"/></g>'
               '<path d="M14 40h22a8 8 0 0 0 0-16 11 11 0 0 0-21 3 6.5 6.5 0 0 0-1 13z" fill="#B7C2CE"/>',
    "nube": '<path d="M12 38h24a9 9 0 0 0 0-18 12 12 0 0 0-23 3 7.5 7.5 0 0 0-1 15z" fill="#AEB9C6"/>',
    "lluvia": '<path d="M12 30h24a9 9 0 0 0 0-18 12 12 0 0 0-23 3 7.5 7.5 0 0 0-1 15z" fill="#9AA7B6"/>'
              '<g stroke="#4D93D9" stroke-width="3" stroke-linecap="round"><path d="M16 36l-2 6M25 36l-2 6M34 36l-2 6"/></g>',
}


def svg_img(svg, clase="", ancho=None, alto=None):
    """Streamlit limpia las etiquetas <svg> por seguridad; como imagen (data URI) sí se muestran."""
    datos = base64.b64encode(svg.encode("utf-8")).decode()
    tam = (f' width="{ancho}"' if ancho else "") + (f' height="{alto}"' if alto else "")
    return f'<img class="{clase}" src="data:image/svg+xml;base64,{datos}"{tam} alt="">'


def icono(nombre, tam=44):
    return svg_img(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48">{ICONOS[nombre]}</svg>',
                   "icono", tam, tam)


def condicion(fila, hora):
    """Escoge el ícono con los datos REALES de la última hora (lluvia y nubosidad)."""
    de_dia = 6 <= hora < 18
    if fila["precipitation"] >= 0.3:
        return "lluvia", "Lluvia"
    if fila["cloud_cover"] >= 75:
        return "nube", "Nublado"
    if fila["cloud_cover"] >= 30:
        return "parcial", "Parcialmente nublado"
    return ("sol", "Despejado") if de_dia else ("luna", "Noche despejada")


def tarjeta(etiqueta, valor, nota="", tono="", ico=None, destacada=False):
    ico_html = f'<div class="tarjeta-icono">{icono(ico)}</div>' if ico else ""
    clase = "tarjeta destacada" if destacada else "tarjeta"
    nota_html = f'<div class="tarjeta-nota {tono}">{nota}</div>' if nota else ""
    return (f'<div class="{clase}">{ico_html}<div class="tarjeta-etiqueta">{etiqueta}</div>'
            f'<div class="tarjeta-valor">{valor}</div>{nota_html}</div>')


def fila_tarjetas(tarjetas):
    st.html(f'<div class="rejilla">{"".join(tarjetas)}</div>')


def franja_horas(inicio, p24):
    """Franja horizontal tipo app del clima con las 24 horas pronosticadas."""
    i_max, i_min = int(np.argmax(p24)), int(np.argmin(p24))
    celdas = []
    for i, t in enumerate(p24):
        h = inicio + pd.Timedelta(hours=i + 1)
        marca = " max" if i == i_max else (" min" if i == i_min else "")
        ico = "sol" if 6 <= h.hour < 18 else "luna"
        celdas.append(f'<div class="hora{marca}"><span class="hora-h">{h:%H}h</span>{icono(ico, 22)}'
                      f'<span class="hora-t">{num(t)}°</span></div>')
    st.html('<div class="franja-titulo">Pronóstico hora a hora · '
            '<span class="lbl-max">máx.</span> <span class="lbl-min">mín.</span></div>'
            f'<div class="franja">{"".join(celdas)}</div>')


def grafica_pronostico(ventana, p24, real=None):
    inicio = ventana.index[-1]
    horas = pd.date_range(inicio + pd.Timedelta(hours=1), periods=u.HORIZONTES, freq="h")
    hist = f"Últimas {u.VENTANA} h"
    partes = [pd.DataFrame({"hora": ventana.index, "temp": ventana[u.OBJETIVO].values, "serie": hist}),
              pd.DataFrame({"hora": [inicio, *horas],                      # une las dos curvas
                            "temp": [ventana[u.OBJETIVO].iloc[-1], *p24], "serie": "Pronóstico"})]
    if real is not None:
        partes.append(pd.DataFrame({"hora": horas, "temp": real, "serie": "Real"}))
    datos = pd.concat(partes)
    dominio = [hist, "Pronóstico"] + (["Real"] if real is not None else [])
    colores = [AZUL, TEJA, GRIS][:len(dominio)]

    base = alt.Chart(datos).encode(
        x=alt.X("hora:T", title=None, axis=alt.Axis(format="%H:%M", labelAngle=0, tickCount=8)),
        y=alt.Y("temp:Q", title="°C", scale=alt.Scale(zero=False, padding=12)),
        color=alt.Color("serie:N", title=None, scale=alt.Scale(domain=dominio, range=colores),
                        legend=alt.Legend(orient="top", direction="horizontal")),
        strokeDash=alt.StrokeDash("serie:N", scale=alt.Scale(domain=dominio, range=[[1, 0], [1, 0], [5, 4]][:len(dominio)]),
                                  legend=None),
    )
    lineas = base.mark_line(strokeWidth=2.6, interpolate="monotone")
    area = (alt.Chart(datos[datos.serie == "Pronóstico"]).mark_area(opacity=0.12, color=TEJA, interpolate="monotone")
            .encode(x="hora:T", y=alt.Y("temp:Q", scale=alt.Scale(zero=False)), y2=alt.datum(datos.temp.min() - 0.5)))
    puntos = base.mark_circle(size=55, opacity=0).encode(
        tooltip=[alt.Tooltip("serie:N", title="Serie"), alt.Tooltip("hora:T", title="Hora", format="%d/%m %H:%M"),
                 alt.Tooltip("temp:Q", title="°C", format=".1f")])
    ahora = alt.Chart(pd.DataFrame({"hora": [inicio]})).mark_rule(strokeDash=[3, 3], color=GRIS).encode(x="hora:T")
    etiqueta = (alt.Chart(pd.DataFrame({"hora": [inicio], "txt": ["ahora"]}))
                .mark_text(align="left", dx=5, dy=-6, color=GRIS, fontSize=12)
                .encode(x="hora:T", y=alt.value(0), text="txt:N"))
    graf = (area + lineas + puntos + ahora + etiqueta).properties(height=340)
    st.altair_chart(graf.interactive(bind_y=False), width="stretch")


# Silueta de la ciudad para la portada: montañas, casas con tejado, torre del reloj y cúpula
CIUDAD = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 170" preserveAspectRatio="xMidYMax slice" >
    <path d="M0 120 L120 70 L220 105 L340 40 L470 100 L560 62 L690 110 L820 50 L950 98 L1060 66 L1200 104 V170 H0Z"
          fill="#ffffff" opacity=".16"/>
    <rect x="0" y="128" width="1200" height="42" fill="#ffffff" opacity=".22"/>
    <g fill="#ffffff" opacity=".92">
      <path d="M40 128 V104 L90 86 L140 104 V128Z"/><path d="M150 128 V98 L215 78 L280 98 V128Z"/>
      <rect x="300" y="60" width="40" height="70"/><path d="M296 60 L320 36 L344 60Z"/>
      <circle cx="320" cy="78" r="9" fill="#2E6596" opacity=".55"/>
      <path d="M360 128 V100 L420 82 L480 100 V128Z"/>
      <path d="M520 128 V92 H640 V128Z"/><path d="M548 92 a32 32 0 0 1 64 0Z"/><rect x="576" y="44" width="8" height="18"/>
      <rect x="660" y="66" width="30" height="64"/><path d="M656 66 L675 46 L694 66Z"/>
      <path d="M710 128 V102 L770 84 L830 102 V128Z"/><path d="M850 128 V96 L905 80 L960 96 V128Z"/>
      <rect x="985" y="74" width="28" height="56"/><path d="M981 74 L999 54 L1017 74Z"/>
      <path d="M1030 128 V104 L1090 88 L1150 104 V128Z"/><path d="M1150 128 V110 L1200 98 V128Z"/>
    </g>
    <g fill="#2E6596" opacity=".35">
      <rect x="70" y="110" width="8" height="12"/><rect x="100" y="110" width="8" height="12"/>
      <rect x="185" y="106" width="9" height="14"/><rect x="236" y="106" width="9" height="14"/>
      <rect x="395" y="108" width="8" height="12"/><rect x="435" y="108" width="8" height="12"/>
      <rect x="570" y="104" width="20" height="24" rx="10"/><rect x="745" y="108" width="8" height="12"/>
      <rect x="790" y="108" width="8" height="12"/><rect x="880" y="104" width="9" height="14"/>
      <rect x="925" y="104" width="9" height="14"/><rect x="1075" y="110" width="8" height="12"/>
    </g>
  </svg>"""

# ---------- Estilos y portada ----------
st.html(f"<style>{(Path(__file__).parent / 'estilos.css').read_text(encoding='utf-8')}</style>")

modelos = cargar_modelos()
st.html(f"""
<section class="portada">
  <div class="portada-texto">
    <div class="portada-chip">📍 Popayán, Cauca · 1.760 m s. n. m.</div>
    <h1>El clima de la Ciudad Blanca, hora a hora</h1>
    <p>Pronóstico de temperatura con redes neuronales recurrentes. El modelo mira las últimas
       {u.VENTANA} horas y anticipa la próxima hora y el día siguiente.</p>
    <div class="portada-datos">
      <span><b>0,47 °C</b> error medio a 1 hora</span>
      <span><b>0,92 °C</b> error medio a 24 horas</span>
      <span><b>8 años</b> de datos horarios</span>
    </div>
  </div>
  {svg_img(CIUDAD, "portada-ciudad")}
</section>
""")

pestana_hist, pestana_vivo, pestana_modelos, pestana_como = st.tabs([
    ":material/history: Probar con datos históricos", ":material/sensors: Pronóstico en vivo",
    ":material/leaderboard: Comparación de modelos", ":material/schema: Cómo funciona"])

with pestana_hist:
    clima = cargar_datos()
    _, _, prueba = u.partir(clima)
    st.markdown("Escoge un momento del periodo de **prueba** (2025-2026): datos que los modelos "
                "**nunca vieron** al entrenar. Así se ve qué tan bien pronostican de verdad.")
    with st.container(border=True):
        c1, c2 = st.columns([1, 2])
        fecha = c1.date_input("Fecha", value=pd.Timestamp("2025-07-15").date(), format="DD/MM/YYYY",
                              min_value=(prueba.index.min() + pd.Timedelta(days=2)).date(),
                              max_value=(prueba.index.max() - pd.Timedelta(days=2)).date())
        hora = c2.slider("Hora", 0, 23, 12, format="%d:00")
    momento = pd.Timestamp(fecha) + pd.Timedelta(hours=hora)

    ventana = clima.loc[:momento].iloc[-u.VENTANA:]
    p1, p24 = pronosticar(ventana)
    siguientes = clima[u.OBJETIVO].loc[momento + pd.Timedelta(hours=1):].iloc[:u.HORIZONTES].values
    real = siguientes[0]
    ingenuo = ventana[u.OBJETIVO].iloc[-1]
    ico, texto_cond = condicion(ventana.iloc[-1], hora)
    sig = momento + pd.Timedelta(hours=1)

    st.markdown(f"#### {fecha_larga(momento)}")
    fila_tarjetas([
        tarjeta(f"Ahora · {texto_cond}", f"{num(ingenuo)} °C",
                f"Humedad {ventana['relative_humidity_2m'].iloc[-1]:.0f} % · "
                f"viento {num(ventana['wind_speed_10m'].iloc[-1], 0)} km/h", ico=ico),
        tarjeta(f"Pronóstico {sig:%H:%M}", f"{num(p1)} °C",
                f"Error {num(abs(p1 - real), 2)} °C", "bien" if abs(p1 - real) < abs(ingenuo - real) else "",
                destacada=True),
        tarjeta(f"Real {sig:%H:%M}", f"{num(real)} °C", "Lo que pasó de verdad"),
        tarjeta("Ingenuo", f"{num(ingenuo)} °C", f"Error {num(abs(ingenuo - real), 2)} °C · repite la hora actual"),
        tarjeta("Error medio a 24 h", f"{num(np.abs(p24 - siguientes).mean(), 2)} °C",
                f"Máx. {num(p24.max())}° · mín. {num(p24.min())}°"),
    ])
    with st.container(border=True):
        grafica_pronostico(ventana, p24, siguientes)
    franja_horas(momento, p24)

with pestana_vivo:
    st.markdown("Descarga las últimas horas reales de Popayán desde **Open-Meteo** y pronostica el día siguiente.")
    if st.button("Obtener pronóstico ahora", type="primary", icon=":material/cloud_download:"):
        try:
            with st.spinner("Descargando datos de Open-Meteo…"):
                vivo = datos_en_vivo()
            ventana = vivo.iloc[-u.VENTANA:]
            ultima = ventana.index[-1]
            p1, p24 = pronosticar(ventana)
            ico, texto_cond = condicion(ventana.iloc[-1], ultima.hour)
            st.markdown(f"#### {fecha_larga(ultima)}")
            fila_tarjetas([
                tarjeta(f"Ahora · {texto_cond}", f"{num(ventana[u.OBJETIVO].iloc[-1])} °C",
                        f"Humedad {ventana['relative_humidity_2m'].iloc[-1]:.0f} % · "
                        f"viento {num(ventana['wind_speed_10m'].iloc[-1], 0)} km/h", ico=ico),
                tarjeta(f"En 1 hora · {ultima + pd.Timedelta(hours=1):%H:%M}", f"{num(p1)} °C",
                        "Red LSTM", destacada=True),
                tarjeta("Máxima próximas 24 h", f"{num(p24.max())} °C",
                        f"A las {ultima + pd.Timedelta(hours=int(np.argmax(p24)) + 1):%H:%M}"),
                tarjeta("Mínima próximas 24 h", f"{num(p24.min())} °C",
                        f"A las {ultima + pd.Timedelta(hours=int(np.argmin(p24)) + 1):%H:%M}"),
            ])
            with st.container(border=True):
                grafica_pronostico(ventana, p24)
            franja_horas(ultima, p24)
        except Exception as e:
            st.error(f"No se pudieron descargar los datos en vivo (¿hay internet?): {e}")
    else:
        st.html(f'<div class="vacio">{icono("parcial", 64)}<p>Presiona el botón para traer el clima de las '
                f'últimas {u.VENTANA} horas y ver el pronóstico.</p></div>')

with pestana_modelos:
    t4 = pd.read_csv(RAIZ / "modelos" / "resultados.csv", index_col=0)[["MAE (°C)"]]
    tabla = t4.sort_values("MAE (°C)")
    t24 = pd.read_csv(RAIZ / "modelos" / "resultados_24h.csv", index_col=0)

    fila_tarjetas([
        tarjeta("Mejor modelo a 1 hora", f"{num(tabla['MAE (°C)'].iloc[0], 2)} °C", tabla.index[0], destacada=True),
        tarjeta("Línea base ingenua", f"{num(t4.loc['0. Ingenuo', 'MAE (°C)'], 2)} °C", "Repite la hora actual"),
        tarjeta("Mejora sobre el ingenuo",
                f"{(1 - tabla['MAE (°C)'].iloc[0] / t4.loc['0. Ingenuo', 'MAE (°C)']) * 100:.0f} %",
                "Menos error", "bien"),
        tarjeta("Mejor modelo a 24 horas", f"{num(t24['Promedio 24 h'].min(), 2)} °C", t24['Promedio 24 h'].idxmin()),
    ])

    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        st.markdown("##### Próxima hora · error medio (MAE)")
        st.caption("Conjunto de prueba 2025-2026. Barra más corta = mejor.")
        barras = tabla.reset_index(names="Modelo")
        barras["mejor"] = barras["MAE (°C)"] == barras["MAE (°C)"].min()
        b = alt.Chart(barras).encode(
            y=alt.Y("Modelo:N", sort="x", title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("MAE (°C):Q", title="MAE (°C)"))
        graf = (b.mark_bar(cornerRadiusEnd=6, height=18).encode(
                    color=alt.condition("datum.mejor", alt.value(TEJA), alt.value(AZUL)),
                    tooltip=["Modelo", alt.Tooltip("MAE (°C):Q", format=".3f")])
                + b.mark_text(align="left", dx=5, fontSize=12, color=GRIS).encode(text=alt.Text("MAE (°C):Q", format=".3f")))
        st.altair_chart(graf.properties(height=300), width="stretch")
    with c2, st.container(border=True):
        st.markdown("##### Próximas 24 horas · error según qué tan lejos")
        st.caption("Mientras más lejos el pronóstico, más difícil. Más abajo = mejor.")
        largo = (t24.drop(columns="Promedio 24 h").reset_index(names="Modelo")
                 .melt(id_vars="Modelo", var_name="Horizonte", value_name="MAE (°C)"))
        largo["h"] = largo["Horizonte"].str.extract(r"(\d+)", expand=False).astype(int)
        graf = alt.Chart(largo).mark_line(point=True, strokeWidth=2.4).encode(
            x=alt.X("h:Q", title="Horas hacia adelante", scale=alt.Scale(domain=[0, 25]),
                    axis=alt.Axis(values=[1, 6, 12, 24])),
            y=alt.Y("MAE (°C):Q", title="MAE (°C)", scale=alt.Scale(zero=False)),
            color=alt.Color("Modelo:N", title=None, legend=alt.Legend(orient="bottom", columns=2, labelLimit=260)),
            tooltip=["Modelo", "Horizonte", alt.Tooltip("MAE (°C):Q", format=".3f")])
        st.altair_chart(graf.properties(height=300), width="stretch")

    with st.expander("Ver las tablas completas"):
        st.markdown("**Paso 4 · Cinco modelos a 1 hora**")
        st.dataframe(pd.read_csv(RAIZ / "modelos" / "resultados.csv", index_col=0), width="stretch")
        st.markdown("**Paso 5 · Pronóstico de 24 horas (MAE en °C)**")
        st.dataframe(t24, width="stretch")

with pestana_como:
    pasos = [
        ("1", "Datos", "Clima hora a hora de Popayán desde 2018 (reanálisis ERA5 de Open-Meteo): "
                       "temperatura, humedad, viento, presión, lluvia y nubosidad."),
        ("2", "Ventanas de 24 h", "Cada ejemplo son las últimas 24 horas (8 variables, con la hora en seno y "
                                  "coseno). La respuesta es la temperatura que viene."),
        ("3", "Redes recurrentes", "RNN y LSTM en PyTorch, entrenadas 50 épocas con 2018-2023 y "
                                   "ajustadas con 2024. Se guardan los pesos de la mejor época."),
        ("4", "Pronóstico", "Próxima hora: la LSTM (gana a los otros modelos del paso 4). Próximas 24 horas: "
                            "una LSTM con 24 neuronas de salida, una por cada hora siguiente."),
    ]
    st.html('<div class="pasos">' + "".join(
        f'<div class="paso"><div class="paso-num">{n}</div><h4>{t}</h4><p>{d}</p></div>' for n, t, d in pasos)
        + "</div>")
    st.markdown("**¿Cómo se mide?** Las redes se entrenan minimizando el **MSE** (error cuadrático medio), "
                "como en clase. Para leerlo en grados se reporta también el **MAE**: en promedio, cuántos grados se "
                "equivoca el pronóstico, y el **RMSE**, que es la raíz del MSE. Se calcula con 2025-2026, datos que los modelos no vieron al entrenar.")
    st.markdown("**Limitación:** los datos vienen de un modelo de reanálisis con resolución de varios "
                "kilómetros, no de una estación meteorológica en la ciudad.")

st.html("""<footer class="pie">Proyecto final · Inteligencia Artificial · Ingeniería Informática, Unimayor
  <br>Datos: <a href="https://open-meteo.com" target="_blank">Open-Meteo</a> (ERA5 de Copernicus) ·
  Cambia entre modo claro y oscuro en ⋮ → Settings</footer>""")
