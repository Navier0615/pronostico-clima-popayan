"""
Funciones de preparación que comparten los notebooks y la app de Streamlit.
Tenerlas en un solo archivo garantiza que el modelo reciba los datos
EXACTAMENTE igual en el entrenamiento y en la app (lección de la guía de despliegue).
"""
import numpy as np
import pandas as pd

# Variables que entran al modelo (decididas en el EDA)
VARIABLES_CLIMA = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
                   "surface_pressure", "precipitation", "cloud_cover"]
VARIABLES_HORA = ["hora_sin", "hora_cos"]
VARIABLES = VARIABLES_CLIMA + VARIABLES_HORA
OBJETIVO = "temperature_2m"

VENTANA = 24     # horas que el modelo mira hacia atrás: un ciclo diario completo (pico de autocorrelación a las 24 h)
PASO_ENTRENAMIENTO = 2   # para entrenar las redes usamos una de cada 2 ventanas (las vecinas son casi iguales)
HORIZONTE = 1    # cuántas horas adelante predecimos

# Partición cronológica (nunca aleatoria en series de tiempo)
FIN_ENTRENAMIENTO = "2023-12-31 23:00"
FIN_VALIDACION = "2024-12-31 23:00"


def cargar_clima(ruta):
    df = pd.read_csv(ruta, parse_dates=["fecha_hora"]).set_index("fecha_hora")
    return agregar_hora_ciclica(df)


def agregar_hora_ciclica(df):
    """La hora 23 y la hora 0 están pegadas, pero como números (23 y 0) parecen lejanas.
    Con seno y coseno la hora queda en un círculo y el modelo entiende que el día se repite."""
    df = df.copy()
    angulo = 2 * np.pi * df.index.hour / 24
    df["hora_sin"] = np.sin(angulo)
    df["hora_cos"] = np.cos(angulo)
    return df


def partir(df):
    entrenamiento = df.loc[:FIN_ENTRENAMIENTO]
    validacion = df.loc[FIN_ENTRENAMIENTO:FIN_VALIDACION].iloc[1:]
    prueba = df.loc[FIN_VALIDACION:].iloc[1:]
    return entrenamiento, validacion, prueba


def crear_ventanas(datos_escalados, objetivo_escalado, ventana=VENTANA, horizonte=HORIZONTE):
    """Convierte la tabla en ejemplos (X, y) para aprendizaje supervisado.
    X[i] = las `ventana` horas que terminan en la hora t   -> forma (ventana, variables)
    y[i] = la temperatura en la hora t + horizonte
    Es lo mismo que en la clase de RNN: 50 pasos -> el paso 51."""
    datos = np.asarray(datos_escalados, dtype=np.float32)
    obj = np.asarray(objetivo_escalado, dtype=np.float32)
    n = len(datos) - ventana - horizonte + 1
    X = np.lib.stride_tricks.sliding_window_view(datos, ventana, axis=0)[:n]  # (n, variables, ventana)
    X = X.transpose(0, 2, 1).copy()                                           # (n, ventana, variables)
    y = obj[ventana + horizonte - 1: ventana + horizonte - 1 + n]
    return X, y


HORIZONTES = 24  # para el modelo de varias salidas: pronostica las próximas 24 horas de una vez


def crear_ventanas_multi(datos_escalados, objetivo_escalado, ventana=VENTANA, horizontes=HORIZONTES):
    """Igual que crear_ventanas, pero y[i] es un VECTOR con las temperaturas de las
    horas t+1, t+2, ..., t+horizontes. Un solo modelo pronostica todo el día siguiente."""
    datos = np.asarray(datos_escalados, dtype=np.float32)
    obj = np.asarray(objetivo_escalado, dtype=np.float32)
    n = len(datos) - ventana - horizontes + 1
    X = np.lib.stride_tricks.sliding_window_view(datos, ventana, axis=0)[:n].transpose(0, 2, 1).copy()
    Y = np.lib.stride_tricks.sliding_window_view(obj[ventana:], horizontes)[:n].copy()
    return X, Y
