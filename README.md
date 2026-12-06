# Dashboard de Riesgo de Incumplimiento de Tarjeta de Crédito (Grupo 5)

Aplicación interactiva desarrollada en Python con **Streamlit** y **Plotly** para comunicar los resultados del proyecto CRISP-DM de la Solemne III (Introducción a la Ciencia de Datos, USS).

## Datos y modelo
- **Fuente:** UCI Machine Learning Repository — *Default of Credit Card Clients* (DOI: `10.24432/C55S3H`).
- **Muestra de trabajo:** 80% estratificado con `semilla = 5` (24.000 registros; 23.975 tras eliminar duplicados).
- **Modelo publicado:** Random Forest (`max_depth=14`, `min_samples_leaf=10`, `class_weight='balanced'`).

## Ejecución local
1. Clonar o descargar este repositorio en una carpeta local.
2. Abrir una terminal (CMD, PowerShell o Anaconda Prompt) dentro de esa carpeta e instalar las dependencias (Python 3.10 o superior):

    pip install -r requirements.txt

3. Ejecutar la aplicación:

    streamlit run app.py

4. Abrir en el navegador la URL local que muestre la terminal (habitualmente `http://localhost:8501`).

## Archivos incluidos
- `app.py`: código principal del dashboard.
- `modelo_credito.joblib`: modelo Random Forest entrenado.
- `datos_prueba.csv`: conjunto de prueba reservado (7.193 registros) con probabilidades predichas.
- `resumen_modelo.json`: métricas y columnas exactas exportadas desde el cuaderno.
- `requirements.txt`: librerías necesarias.