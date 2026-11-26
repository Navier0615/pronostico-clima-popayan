# Pronóstico del clima de Popayán con redes recurrentes

Proyecto final individual de Inteligencia Artificial, Unimayor.

## La pregunta
¿Podemos predecir la temperatura de Popayán en las próximas horas a partir de lo que ha pasado
en las horas anteriores? ¿Una LSTM lo hace mejor que modelos más simples?

Es un problema de **regresión sobre una serie de tiempo**: el valor a predecir es un número continuo
(grados °C) y depende del orden en el tiempo. Es el mismo tipo de problema de la clase de RNN
(50 pasos de entrada → 1 valor de salida, *many to one*), pero con datos reales.

## Herramienta: VS Code con notebooks
- Los datos son pequeños (unas 70.000 filas) y la LSTM es liviana: la CPU alcanza, no hace falta la GPU de Colab.
- La app de Streamlit corre en el propio computador, sin pasos extra.
- Los notebooks (.ipynb) se abren en VS Code igual que en Colab, y el código queda organizado en carpetas.

## Plan (CRISP-DM)
| Paso | Qué se hace | Tema del semestre |
|---|---|---|
| 1. Datos | Descargar el clima horario de Popayán (Open-Meteo) | Comprensión de datos |
| 2. EDA | Gráficas, ciclo diario, estacionalidad, correlaciones, faltantes | Corte 1 (pandas, seaborn) |
| 3. Preparación | Ventanas de tiempo, partición cronológica, normalización | Corte 3 |
| 4. Modelos | Línea base ingenua → regresión lineal → random forest → RNN → LSTM | Cortes 1, 2 y 3 |
| 5. Pronóstico de 24 horas | LSTM con 24 salidas comparada con la regresión lineal y el ingenuo estacional | Corte 3 |
| 6. Despliegue | App en Streamlit que muestra el pronóstico | Guía Keras → Streamlit |

## Resultado final (conjunto de prueba 2025-2026)
- **Próxima hora:** LSTM, error medio (MAE) de **0,47 °C**, RMSE 0,65 °C y R² 0,96 (el ingenuo se equivoca 0,82 °C).
- **Próximas 24 horas:** LSTM de 24 salidas, error medio de **0,92 °C** (el ingenuo estacional, 1,04 °C).
- Las redes se entrenan **50 épocas** minimizando el MSE (como en clase) y se quedan con los pesos de la época con menor error de validación.
- El MAE (error promedio en °C) y el RMSE (raíz del MSE) se reportan porque se leen directamente en grados.

## Herramientas
| Herramienta | Para qué |
|---|---|
| pandas, matplotlib, seaborn | Cargar, limpiar y graficar los datos |
| scikit-learn | Regresión lineal, random forest, métricas (MSE, MAE, R²) |
| PyTorch | RNN y LSTM (igual que en la clase del tercer corte) |
| Streamlit | La aplicación web |

## Los datos
Fuente: [Open-Meteo](https://open-meteo.com), gratis y sin registro.
- **Clima**: reanálisis ERA5 de Copernicus, hora a hora desde 2018 (temperatura, humedad, lluvia,
  nubosidad, viento, presión).
- **Calidad del aire** (opcional): modelo CAMS de Copernicus, PM2.5 y PM10 desde 2022.

**Limitación:** son datos de **modelos de reanálisis** con resolución de varios kilómetros,
no mediciones de una estación en Popayán.

## Cómo correrlo
```
pip install pandas scikit-learn matplotlib seaborn torch streamlit
cd datos
python descargar_datos.py
```
Luego ejecutar en orden los notebooks `02_eda`, `03_preparacion`, `04_modelos` (~2 min) y `05_pronostico_24h` (~3 min en CPU), y lanzar la app
desde la carpeta PROYECTO FINAL:
```
streamlit run app/app.py
```

## Estructura
```
pronostico-clima-popayan/
├── datos/          Paso 1: descargar_datos.py y los CSV descargados
├── notebooks/      Pasos 2 a 5 (el número del notebook es el número del paso)
│   ├── 02_eda.ipynb, 03_preparacion.ipynb, 04_modelos.ipynb, 05_pronostico_24h.ipynb
│   ├── utilidades.py   carga de datos, partición y ventanas de tiempo
│   └── redes.py        clases RNN/LSTM y función de entrenamiento
├── modelos/        escaladores, redes LSTM guardadas (.pt), regresión lineal y tablas de resultados
├── app/            Paso 6: app.py (Streamlit) y estilos.css (diseño de tarjetas y portada)
├── .streamlit/     config.toml: colores, fuentes y modos claro/oscuro de la app
├── requirements.txt  librerías para Streamlit Cloud
└── .gitignore        archivos que no se suben a GitHub
```

## Despliegue en Streamlit Community Cloud
Streamlit Community Cloud toma el código desde un repositorio de GitHub, instala lo que dice
`requirements.txt` y ejecuta la app. Cada vez que se sube un cambio a GitHub, la app se actualiza sola.

1. **Crear el repositorio** en https://github.com/new: nombre `pronostico-clima-popayan`, público,
   sin README ni .gitignore (ya los tenemos).
2. **Subir el proyecto** desde la terminal de VS Code, dentro de la carpeta PROYECTO FINAL:
   ```
   git init
   git add .
   git commit -m "Proyecto final: pronóstico del clima de Popayán"
   git branch -M main
   git remote add origin https://github.com/USUARIO/pronostico-clima-popayan.git
   git push -u origin main
   ```
3. **Desplegar** en https://share.streamlit.io: entrar con GitHub → *Create app* → *Deploy a public app from GitHub*
   → repositorio `pronostico-clima-popayan`, rama `main`, archivo principal `app/app.py`
   → en *Advanced settings* escoger Python 3.12 → *Deploy*.

Archivos que hacen posible el despliegue:
- `requirements.txt`: librerías de la app (PyTorch solo CPU, porque los servidores de Streamlit no tienen GPU).
- `.gitignore`: archivos temporales que no se suben.
- `modelos/`: los modelos ya entrenados; en la nube **no se entrena nada**, solo se cargan y se usan.
