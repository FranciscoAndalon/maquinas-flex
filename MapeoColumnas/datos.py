import re
import unicodedata
import pandas as pd

COLUMNA_TICKET = 0
COLUMNA_DESCRIPCION = 16
COLUMNA_DISPOSITIVO = 27
MINIMO_EJEMPLOS = 5


def quitar_acentos(texto):
    return "".join(
        caracter
        for caracter in unicodedata.normalize("NFKD", texto)
        if not unicodedata.combining(caracter)
    )


def normalizar_texto(texto):
    # Minusculas
    texto_minusculas = quitar_acentos(str(texto).lower())

    # Sin signos
    texto_sin_signos = re.sub(r"[^a-z0-9 ]+", " ", texto_minusculas)

    return re.sub(r"\s+", " ", texto_sin_signos).strip()


def cargar_datos(ruta_excel):
    columnas = sorted([COLUMNA_TICKET, COLUMNA_DESCRIPCION, COLUMNA_DISPOSITIVO])
    tabla = pd.read_excel(ruta_excel, sheet_name="Data", usecols=columnas)
    tabla = tabla.iloc[:, [
        columnas.index(COLUMNA_TICKET),
        columnas.index(COLUMNA_DESCRIPCION),
        columnas.index(COLUMNA_DISPOSITIVO),
    ]]

    descripciones = tabla.iloc[:, 1]
    dispositivos = tabla.iloc[:, 2]

    return tabla, descripciones, dispositivos


def preparar_datos(descripciones, dispositivos):
    tiene_descripcion_y_dispositivo = (
        descripciones.notna() & dispositivos.notna()
    )

    descripciones = descripciones[tiene_descripcion_y_dispositivo]
    dispositivos = dispositivos[tiene_descripcion_y_dispositivo].map(
        normalizar_texto
    )

    # Se descartan categorias con pocos ejemplos
    conteo_categorias = dispositivos.value_counts()

    categorias_validas = conteo_categorias[
        conteo_categorias >= MINIMO_EJEMPLOS
    ].index

    descripciones = descripciones[
        dispositivos.isin(categorias_validas)
    ]

    dispositivos = dispositivos[
        dispositivos.isin(categorias_validas)
    ]

    return descripciones.reset_index(drop=True), dispositivos.reset_index(drop=True)
