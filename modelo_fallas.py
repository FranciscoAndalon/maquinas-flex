"""Ejecutar con python modelo_fallas.py. Requiere pandas, openpyxl y scikit-learn."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent
SEMANA = pd.Timedelta(days=7)
SEIS_HORAS = pd.Timedelta(hours=6)
VARIABLES = ["fallas_7d", "fallas_28d", "fallas_84d", "graves_84d", "dias_sin_falla"]


def cargar_registros():
    datos = pd.read_excel(RAIZ / "ResumenDowntimeCurrent.xlsx", sheet_name="2024",
                          usecols=["Equipo", "Opened", "Update", "Reason", "Corrective"])
    datos = datos.dropna(subset=["Equipo", "Opened"]).copy()
    datos["Equipo"] = datos["Equipo"].str.strip()
    correctivo = datos.Reason.eq("MANTENIMIENTO - MANTTO. CORRECTIVO")
    excluido = datos.Corrective.fillna("").str.strip().str.upper().eq("NOT CORRECTIVE")
    eventos = datos.loc[correctivo & ~excluido].copy()
    if eventos.Update.isna().any() or (eventos.Update < eventos.Opened).any():
        raise ValueError("Revisar duraciones ausentes o negativas antes de etiquetar gravedad.")
    eventos["grave"] = eventos.Update - eventos.Opened >= SEIS_HORAS
    # Un mismo inicio por equipo cuenta una vez. Se conserva la mayor duración.
    eventos = eventos.sort_values("Update").drop_duplicates(["Equipo", "Opened"], keep="last")
    return datos, eventos


def crear_semanas(datos, eventos):
    primera_aparicion = datos.groupby("Equipo").Opened.min()
    # Se asume cobertura hasta el final del último día registrado.
    fin = datos.Opened.max().normalize() + pd.Timedelta(days=1)
    ultimo_lunes = fin - pd.Timedelta(days=fin.weekday())
    cortes = pd.date_range(datos.Opened.min().normalize() + 4 * SEMANA,
                           ultimo_lunes, freq="W-MON")
    filas = []
    for lunes in cortes:
        equipos = primera_aparicion[primera_aparicion < lunes].index
        semana = pd.DataFrame(index=equipos)
        pasado = eventos[(eventos.Opened < lunes) & (eventos.Update < lunes)]
        trimestre = pasado[pasado.Opened >= lunes - 12 * SEMANA]
        for dias in (7, 28, 84):
            recientes = trimestre[trimestre.Opened >= lunes - pd.Timedelta(days=dias)]
            semana[f"fallas_{dias}d"] = recientes.groupby("Equipo").size()
        graves = trimestre[trimestre.grave]
        semana["graves_84d"] = graves.groupby("Equipo").size()
        dias = (lunes - pasado.groupby("Equipo").Opened.max()).dt.total_seconds() / 86400
        semana["dias_sin_falla"] = dias.reindex(equipos).fillna(84).clip(upper=84)
        semana = semana.fillna(0)
        if lunes + SEMANA <= fin:
            futuros = eventos[eventos.Opened.between(lunes, lunes + SEMANA, inclusive="left")]
            semana["falla"] = equipos.isin(futuros.Equipo).astype(int)
            semana["grave"] = equipos.isin(futuros.loc[futuros.grave, "Equipo"]).astype(int)
        filas.append(semana.assign(lunes=lunes).reset_index())
    return pd.concat(filas, ignore_index=True)


def ajustar(tabla, objetivo):
    modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    return modelo.fit(tabla[VARIABLES], tabla[objetivo])


def umbral_f1(y, riesgo):
    precision, sensibilidad, umbrales = precision_recall_curve(y, riesgo)
    f1 = 2 * precision[:-1] * sensibilidad[:-1] / np.maximum(precision[:-1] + sensibilidad[:-1], 1e-12)
    return umbrales[np.argmax(f1)]


def main():
    datos, eventos = cargar_registros()
    panel = crear_semanas(datos, eventos)
    historico = panel.dropna(subset=["falla"])
    semanas = historico.lunes.unique()
    validacion, prueba = semanas[int(.60 * len(semanas))], semanas[int(.80 * len(semanas))]
    # Dejar madurar las etiquetas de seis horas en ambos límites temporales.
    entrenar = historico[historico.lunes + SEMANA + SEIS_HORAS <= validacion]
    validar = historico[(historico.lunes >= validacion) &
                        (historico.lunes + SEMANA + SEIS_HORAS <= prueba)]
    probar = historico[historico.lunes >= prueba]
    futuro = panel[panel.lunes == panel.lunes.max()].copy()
    for nombre, parte in [("entrenamiento", entrenar), ("validación", validar), ("prueba", probar)]:
        print(nombre, parte.lunes.min().date(), parte.lunes.max().date(), len(parte))
    print("Paros únicos, graves:", len(eventos), eventos.grave.sum())
    print("Objetivo, método, umbral, exactitud, precisión, sensibilidad, F1, AP, VN/FP/FN/VP")
    for objetivo in ("falla", "grave"):
        modelo = ajustar(entrenar, objetivo)
        frecuencia = entrenar.groupby("Equipo")[objetivo].mean()
        for metodo in ("histórico", "logística"):
            if metodo == "histórico":
                # Para equipos nuevos se usa la frecuencia media de entrenamiento.
                riesgos = [p.Equipo.map(frecuencia).fillna(entrenar[objetivo].mean())
                           for p in (validar, probar, futuro)]
            else:
                riesgos = [modelo.predict_proba(p[VARIABLES])[:, 1] for p in (validar, probar, futuro)]
            umbral = umbral_f1(validar[objetivo], riesgos[0])
            y = probar[objetivo]
            alerta = riesgos[1] >= umbral
            medidas = [accuracy_score(y, alerta), precision_score(y, alerta, zero_division=0),
                       recall_score(y, alerta), f1_score(y, alerta), average_precision_score(y, riesgos[1])]
            print(objetivo, metodo, round(umbral, 4), np.round(medidas, 3),
                  confusion_matrix(y, alerta).ravel())
            if metodo == "logística":
                futuro["riesgo_" + objetivo] = riesgos[2]
                futuro["alerta_" + objetivo] = riesgos[2] >= umbral
    columnas = ["Equipo", "lunes", "riesgo_falla", "alerta_falla", "riesgo_grave", "alerta_grave"]
    futuro[columnas].sort_values("riesgo_grave", ascending=False).to_csv(
        RAIZ / "pronostico_semanal.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
