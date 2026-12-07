import time
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from datos import cargar_datos, preparar_datos, MINIMO_EJEMPLOS
from modelos import MODELOS_DISPONIBLES

# Archivo de entrada
ARCHIVO_ENTRADA = "Clasificacion de Tickets 2021.xlsm"

# Modelos a comparar en esta iteracion (comentar los que no se quieran correr)
MODELOS_A_PROBAR = [
    "tfidf_svm",
    "tfidf_regresion_logistica",
    "minilm_svm",
    "fasttext",
]

PROPORCION_PRUEBA = 0.2
SEMILLA = 42


def main():
    _, descripciones, dispositivos = cargar_datos(ARCHIVO_ENTRADA)
    descripciones, dispositivos = preparar_datos(descripciones, dispositivos)

    # Misma particion para todos los modelos, asi los accuracy son comparables
    (descripciones_entrenamiento, descripciones_prueba,
     dispositivos_entrenamiento, dispositivos_prueba) = train_test_split(
        descripciones,
        dispositivos,
        test_size=PROPORCION_PRUEBA,
        random_state=SEMILLA,
        stratify=dispositivos
    )

    print(f"Categorias: {dispositivos.nunique()}\n")

    resultados = []

    for nombre_modelo in MODELOS_A_PROBAR:
        modelo = MODELOS_DISPONIBLES[nombre_modelo]()

        inicio = time.time()
        try:
            modelo.fit(descripciones_entrenamiento, dispositivos_entrenamiento)
            predicciones_modelo = modelo.predict(descripciones_prueba)
        except ImportError as error:
            print(f"{nombre_modelo}: omitido, falta instalar una libreria ({error})")
            continue
        segundos = time.time() - inicio

        accuracy = accuracy_score(dispositivos_prueba, predicciones_modelo)
        print(f"{nombre_modelo}: accuracy {accuracy:.3f} ({segundos:.1f} s)")
        resultados.append((nombre_modelo, accuracy, segundos))

    print("\nComparacion (de mejor a peor):")
    for nombre_modelo, accuracy, segundos in sorted(resultados, key=lambda resultado: resultado[1], reverse=True):
        print(f"  {nombre_modelo:<28} accuracy {accuracy:.3f}  ({segundos:.1f} s)")


if __name__ == "__main__":
    main()
