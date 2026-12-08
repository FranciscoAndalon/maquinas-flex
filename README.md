# Mantenimiento Predictivo y Clasificación de Tickets — Flex

Análisis exploratorio, clasificación automática de dispositivos a partir de descripciones técnicas y pronóstico semanal de paros correctivos para la planta de moldeo de plásticos de Flex (Guadalajara).

## Estructura del repositorio

```text
.
├── Documentacion Final Flex.pdf     # Reporte técnico final del proyecto
├── Flex presentacion final.pdf      # Presentación ejecutiva de resultados
├── EDA_flex.ipynb                   # Análisis exploratorio de datos (EDA)
├── ResumenDowntimeCurrent.xlsx      # Dataset principal de eventos de paro
├── modelo_fallas.py                 # Modelo semanal de predicción de fallas y paros graves
├── pronostico_semanal.csv           # Salida del pronóstico semanal de riesgo por equipo
├── MapeoColumnas/
│   ├── Clasificacion de Tickets 2021.xlsm  # Dataset complementario de tickets
│   ├── datos.py                            # Carga selectiva y normalización de texto/etiquetas
│   ├── modelos.py                          # Definición de modelos de clasificación de texto
│   ├── experimento.py                      # Comparativa de los 4 modelos (split estratificado 80/20)
│   ├── predicciones.py                     # Entrenamiento final (TF-IDF + SVM) y exportación a Excel
│   └── predicciones_tickets.xlsx           # Salida con categorías predichas por ticket
├── requirements.txt                 # Dependencias del proyecto
└── .gitignore
```

## Requisitos e instalación

Python 3.10+ recomendado. Crea y activa un entorno virtual e instala las dependencias:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> Si deseas correr también `minilm_svm` y `fasttext` en `MapeoColumnas/experimento.py` o el reporte automático de `EDA_flex.ipynb`, instala las dependencias opcionales listadas en `requirements.txt`.

## Uso

### 1. Pronóstico semanal de fallas (`modelo_fallas.py`)
Entrena el modelo base de regresión logística con validación temporal sobre `ResumenDowntimeCurrent.xlsx`, imprime las métricas de prueba y actualiza `pronostico_semanal.csv`:

```bash
python modelo_fallas.py
```

### 2. Mapeo de descripción de cierre a dispositivo (`MapeoColumnas/`)
Ejecuta los scripts desde la carpeta `MapeoColumnas/`:

```bash
cd MapeoColumnas

# Comparar los 4 modelos de texto (TF-IDF+SVM, TF-IDF+LogReg, fastText, MiniLM+SVM)
python experimento.py

# Generar el archivo predicciones_tickets.xlsx con el mejor modelo (TF-IDF + SVM)
python predicciones.py
```

### 3. Análisis exploratorio (`EDA_flex.ipynb`)
Abre `EDA_flex.ipynb` desde la raíz del repositorio con Jupyter o VS Code para explorar las gráficas de frecuencia, severidad, estacionalidad y correlación entre tickets y downtime.

## Resumen de resultados

- **Mapeo de columnas (129 categorías, prueba estratificada 80/20):** `TF-IDF + SVM` obtuvo la mayor exactitud (`0.550`, `2.0 s`), clasificando `3,377` tickets que tenían descripción pero no dispositivo asignado.
- **Pronóstico semanal de fallas (prueba temporal abr–ago 2026):** la regresión logística superó al histórico en `Average Precision` (`0.498` vs. `0.430`) con `93.8 %` de sensibilidad y `40.3 %` de precisión; para paros graves ($\ge 6$ h, solo `24` casos en prueba), la escasez de eventos limita el desempeño predictivo.

## Equipo

- Miguel Ángel Rivas Torres
- José Yael Varela García
- Alejandra González Burnes
- Francisco Raziel Andalón Aguayo
