
import pandas as pd

from datos import cargar_datos, preparar_datos, COLUMNA_DESCRIPCION, COLUMNA_DISPOSITIVO
from experimentos import ARCHIVO_ENTRADA
from modelos import MODELOS_DISPONIBLES

# Archivo de salida
ARCHIVO_SALIDA = "predicciones_tickets.xlsx"

# Mejor modelo segun la comparacion de experimentos.py
MODELO_ELEGIDO = "tfidf_svm"

# Etiqueta para los tickets que no tienen descripcion y no se pueden clasificar
ETIQUETA_SIN_DESCRIPCION = "Sin descripcion"


def main():
    tabla, descripciones, dispositivos = cargar_datos(ARCHIVO_ENTRADA)

    # Se entrena con todos los tickets que tienen descripcion y dispositivo
    descripciones_entrenamiento, dispositivos_entrenamiento = preparar_datos(descripciones, dispositivos)
    modelo = MODELOS_DISPONIBLES[MODELO_ELEGIDO]()
    modelo.fit(descripciones_entrenamiento, dispositivos_entrenamiento)

    # Se clasifican todos los tickets con descripcion, tengan o no dispositivo
    tiene_descripcion = descripciones.notna()
    categorias_predichas = pd.Series(ETIQUETA_SIN_DESCRIPCION, index=tabla.index, dtype=object)
    categorias_predichas.loc[tiene_descripcion] = list(modelo.predict(descripciones[tiene_descripcion]))

    # Numero de ticket, descripcion y dispositivo original, mas la categoria predicha
    resultado = tabla.iloc[:, [0, COLUMNA_DESCRIPCION, COLUMNA_DISPOSITIVO]].copy()
    resultado["categoria_predicha"] = categorias_predichas

    resultado.to_excel(ARCHIVO_SALIDA, index=False)

    print(f"Modelo: {MODELO_ELEGIDO}")
    print(f"Entrenado con {len(descripciones_entrenamiento)} tickets | clasificados {tiene_descripcion.sum()} | sin descripcion {(~tiene_descripcion).sum()}")
    print(f"Guardado: {ARCHIVO_SALIDA}")


if __name__ == "__main__":
    main()
