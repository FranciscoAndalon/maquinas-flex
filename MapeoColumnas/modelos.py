import os
import tempfile

from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

from datos import normalizar_texto


# Todos los modelos tienen fit(descripciones, dispositivos) y predict(descripciones),
# asi experimentos.py los evalua con el mismo codigo.

def crear_vectorizador_tfidf():
    # Palabras y pares de palabras + caracteres (ayuda con faltas de ortografia)
    return make_union(
        TfidfVectorizer(
            preprocessor=normalizar_texto,
            ngram_range=(1, 2),
            sublinear_tf=True
        ),
        TfidfVectorizer(
            preprocessor=normalizar_texto,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=2
        )
    )


def crear_tfidf_svm():
    return make_pipeline(
        crear_vectorizador_tfidf(),
        LinearSVC(C=0.5)
    )


def crear_tfidf_regresion_logistica():
    return make_pipeline(
        crear_vectorizador_tfidf(),
        LogisticRegression(C=20, max_iter=2000)
    )


class EmbeddingsMiniLM(BaseEstimator, TransformerMixin):
    # Convierte cada descripcion en un vector con un modelo preentrenado
    def __init__(self, nombre_modelo="paraphrase-multilingual-MiniLM-L12-v2"):
        self.nombre_modelo = nombre_modelo

    def fit(self, descripciones, dispositivos=None):
        from sentence_transformers import SentenceTransformer

        self.modelo_embeddings_ = SentenceTransformer(self.nombre_modelo)
        return self

    def transform(self, descripciones):
        return self.modelo_embeddings_.encode([str(descripcion) for descripcion in descripciones])


def crear_minilm_svm():
    return make_pipeline(
        EmbeddingsMiniLM(),
        LinearSVC(C=0.5)
    )


class ClasificadorFastText(BaseEstimator, ClassifierMixin):
    def __init__(self, epocas=25, tasa_aprendizaje=0.5, dimensiones=100):
        self.epocas = epocas
        self.tasa_aprendizaje = tasa_aprendizaje
        self.dimensiones = dimensiones

    def fit(self, descripciones, dispositivos):
        import fasttext

        # fastText entrena desde un archivo con lineas "__label__categoria texto"
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as archivo_temporal:
            for descripcion, dispositivo in zip(descripciones, dispositivos):
                etiqueta = normalizar_texto(dispositivo).replace(" ", "_")
                archivo_temporal.write(f"__label__{etiqueta} {normalizar_texto(descripcion)}\n")
            ruta_temporal = archivo_temporal.name

        self.modelo_fasttext_ = fasttext.train_supervised(
            ruta_temporal,
            epoch=self.epocas,
            lr=self.tasa_aprendizaje,
            dim=self.dimensiones,
            wordNgrams=2,
            thread=1,  # un hilo: resultados reproducibles
            verbose=0
        )
        os.remove(ruta_temporal)
        return self

    def predict(self, descripciones):
        etiquetas_predichas, _ = self.modelo_fasttext_.predict(
            [normalizar_texto(descripcion) for descripcion in descripciones]
        )
        return [
            etiquetas[0].replace("__label__", "").replace("_", " ") if etiquetas else ""
            for etiquetas in etiquetas_predichas
        ]


def crear_fasttext():
    return ClasificadorFastText()


# Nombre que se usa en experimentos.py -> funcion que crea el modelo
MODELOS_DISPONIBLES = {
    "tfidf_svm": crear_tfidf_svm,
    "tfidf_regresion_logistica": crear_tfidf_regresion_logistica,
    "minilm_svm": crear_minilm_svm,
    "fasttext": crear_fasttext,
}
