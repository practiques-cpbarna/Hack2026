"""
Módulo listo para conectar el modelo personalizado a la app ("Demà, millor").

Expone 2 operaciones rápidas (<5 ms cada una) pensadas para backend (FastAPI/Flask/Streamlit):
  1. `actualizar_paciente(paciente_id, historial_dias)` -> personaliza SOLO los pesos de ese
     paciente (sin reentrenar los 400 pacientes del modelo base) usando el prior poblacional.
  2. `predecir_manana(paciente_id, historial_reciente, prevision_manana, perfil_paciente)` ->
     devuelve el JSON con riesgo de pseudobrote, margen, fatiga prevista, motivos y alerta clínica.

También permite exportar/importar los pesos personalizados de un paciente en JSON (~2 KB)
para guardarlos en cualquier base de datos (SQLite, Supabase, Firebase, etc.).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

try:
    from src.modelo_mejorado import CONFORT_MAX, CONFORT_MIN, ModeloJerarquico, VARIABLES
except ImportError:
    from modelo_mejorado import CONFORT_MAX, CONFORT_MIN, ModeloJerarquico, VARIABLES

RAIZ = Path(__file__).resolve().parent.parent
MODELO_DEFAULT = RAIZ / "resultados" / "modelo_base.joblib"


def _construir_features_paciente(
    df_dias: pd.DataFrame,
    perfil_paciente: Optional[dict] = None,
    prevision_manana: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Convierte el historial diario de UN paciente en la tabla de variables del modelo,
    de forma estrictamente causal (cero fugas).
    Si `prevision_manana` se pasa, construye la fila lista para predecir el día siguiente
    al último registro de `df_dias`.
    """
    perfil = perfil_paciente or {}
    d = df_dias.copy()
    if "fecha" in d.columns:
        d["fecha"] = pd.to_datetime(d["fecha"])
        d = d.sort_values("fecha").reset_index(drop=True)

    # Si queremos predecir mañana a partir del último día, añadimos una fila sintética
    # con la previsión meteorológica de mañana para que shift(-1) funcione igual que en entreno.
    if prevision_manana is not None:
        fila_m = {col: np.nan for col in d.columns}
        fila_m.update(prevision_manana)
        if "fecha" in d.columns and "fecha" not in prevision_manana:
            fila_m["fecha"] = d["fecha"].iloc[-1] + pd.Timedelta(days=1)
        d = pd.concat([d, pd.DataFrame([fila_m])], ignore_index=True)

    # Asegurar columnas mínimas con valores por defecto razonables
    defaults = {
        "paciente": perfil.get("paciente", "USER_DEMO"),
        "tmax": 20.0,
        "sensacion_max": 20.0,
        "tmax_prevista": 20.0,
        "sensacion_prevista": 20.0,
        "tmax_media21": 20.0,
        "humedad": 65.0,
        "presion": 1014.0,
        "horas_luz": 12.0,
        "laborable": 1.0,
        "consejo_dado": 0.0,
        "calidad_sueno": np.nan,
        "horas_sueno": np.nan,
        "estres": np.nan,
        "fiebre": np.nan,
        "fatiga": np.nan,
        "pseudobrote": np.nan,
        "nivel_pseudobrote": np.nan,
        "calor_vivido": np.nan,
        "carga_actividad": np.nan,
        "pulso_reposo": np.nan,
        "hidratacion": np.nan,
        "alcohol": 0.0,
        "cafeina_tarde": 0.0,
        "cena_tardia": 0.0,
        "comida_saltada": 0.0,
        "consejo_seguido": np.nan,
        "respuesta": "completa",
    }
    for col, val in defaults.items():
        if col not in d.columns:
            d[col] = val

    def manana(col):
        return d[col].shift(-1)

    def ayer(col):
        return d[col].shift(1)

    def media_previa(col, fallback):
        s = d[col].expanding().mean().shift(1)
        return s.fillna(fallback)

    f = pd.DataFrame({"paciente": d["paciente"]})
    if "fecha" in d.columns:
        f["fecha"] = d["fecha"]

    # Mañana (t+1): previsión
    sens_m = manana("sensacion_prevista").fillna(manana("tmax_prevista")).fillna(20.0)
    tmax_m = manana("tmax_prevista").fillna(20.0)
    media21_m = manana("tmax_media21").fillna(tmax_m)
    f["calor"] = np.maximum(0.0, sens_m - CONFORT_MAX) / 6.0
    f["calor_extremo"] = np.maximum(0.0, sens_m - 29.0) / 5.0
    f["frio"] = np.maximum(0.0, CONFORT_MIN - tmax_m) / 6.0
    f["subida"] = np.maximum(0.0, tmax_m - d["tmax"].fillna(tmax_m)) / 5.0
    f["bajada"] = np.maximum(0.0, d["tmax"].fillna(tmax_m) - tmax_m) / 5.0
    f["sobre_habitual"] = np.maximum(0.0, tmax_m - media21_m) / 5.0
    f["bajo_habitual"] = np.maximum(0.0, media21_m - tmax_m) / 5.0
    f["humedad"] = (manana("humedad").fillna(65.0) - 65.0) / 15.0
    f["laborable"] = manana("laborable").fillna(1.0)
    f["consejo_dado_manana"] = manana("consejo_dado").fillna(0.0)

    # Entorno hasta hoy
    f["cambio_presion_hoy"] = np.maximum(0.0, -(d["presion"] - ayer("presion"))) / 5.0
    f["horas_luz_baja"] = np.maximum(0.0, 11.5 - d["horas_luz"].fillna(12.0)) / 2.5
    f["calor_hoy_meteo"] = np.maximum(0.0, d["sensacion_max"].fillna(20.0) - CONFORT_MAX) / 6.0

    # Hoy (<= t)
    sueno_raw = -(d["calidad_sueno"] - media_previa("calidad_sueno", 6.5)) / 2.0
    f["sueno_malo"] = sueno_raw.ffill(limit=1)
    f["sueno_3dias"] = sueno_raw.rolling(3, min_periods=1).mean()
    f["horas_sueno_def"] = np.maximum(0.0, 7.5 - d["horas_sueno"]) / 2.0

    f["estres"] = d["estres"].ffill(limit=2) - 1.0
    f["estres_3dias"] = d["estres"].rolling(3, min_periods=1).mean() - 1.0

    f["fiebre"] = d["fiebre"].ffill(limit=1)
    f["fiebre_ayer"] = ayer("fiebre")

    fat_med = media_previa("fatiga", 5.5)
    fat_dev_raw = (d["fatiga"] - fat_med) / 2.0
    f["fatiga_hoy"] = fat_dev_raw.fillna(fat_dev_raw.shift(1) * 0.65).fillna(fat_dev_raw.shift(2) * 0.40)
    f["fatiga_3dias"] = fat_dev_raw.rolling(3, min_periods=1).mean()
    f["fatiga_media_personal"] = (fat_med - 5.5) / 2.0

    f["pseudobrote_hoy"] = d["pseudobrote"].fillna(ayer("pseudobrote") * 0.4)
    f["nivel_pseudo_hoy"] = d["nivel_pseudobrote"].fillna(d["pseudobrote"] * 1.3)
    f["pseudo_7dias"] = d["pseudobrote"].rolling(7, min_periods=1).mean()

    f["calor_vivido"] = d["calor_vivido"].ffill(limit=1)

    media28 = d["carga_actividad"].rolling(28, min_periods=7).mean().shift(1)
    media28 = media28.fillna(media_previa("carga_actividad", 50.0)).clip(lower=1.0)
    media7 = d["carga_actividad"].rolling(7, min_periods=3).mean()
    exceso_raw = np.maximum(0.0, d["carga_actividad"] / media28 - 1.35)
    f["exceso"] = exceso_raw
    f["exceso_ayer"] = exceso_raw.shift(1)
    f["inactividad"] = np.maximum(0.0, 0.6 - media7 / media28)

    f["pulso_alto"] = (d["pulso_reposo"] - media_previa("pulso_reposo", 68.0)) / 4.0
    f["hidratacion_baja"] = (d["hidratacion"] == 0).where(d["hidratacion"].notna()).astype(float)
    hab = (
        d["alcohol"].fillna(0)
        + d["cafeina_tarde"].fillna(0)
        + d["cena_tardia"].fillna(0)
        + d["comida_saltada"].fillna(0)
    )
    f["habitos_riesgo"] = hab.where(d["respuesta"] == "completa")
    f["consejo_seguido"] = d["consejo_seguido"]

    f["resp_rapida"] = (d["respuesta"] == "rapida").astype(float)
    f["resp_ninguna"] = (d["respuesta"] == "ninguna").astype(float)

    f["calor_x_exceso"] = f["calor"] * f["exceso"].fillna(0.0)
    f["calor_x_hidratacion"] = f["calor"] * f["hidratacion_baja"].fillna(0.0)
    f["calor_x_sueno"] = f["calor"] * np.maximum(0.0, f["sueno_malo"].fillna(0.0))

    disc = str(perfil.get("discapacidad", "leve")).lower()
    f["disc_moderada"] = 1.0 if disc == "moderada" else 0.0
    f["disc_grave"] = 1.0 if disc == "grave" else 0.0
    f["edad_norm"] = (float(perfil.get("edad", 42.0)) - 42.0) / 12.0

    f[VARIABLES] = f[VARIABLES].fillna(0.0)

    # Objetivos para personalización online (solo sobre filas históricas)
    f["obs_alguno"] = manana("pseudobrote")
    f["obs_moderado_grave"] = (manana("nivel_pseudobrote") >= 2).where(manana("nivel_pseudobrote").notna()).astype(float)
    f["obs_fatiga"] = manana("fatiga")

    # Quitar la última fila (es la fila sintética de mañana)
    return f.iloc[:-1].reset_index(drop=True) if prevision_manana is not None else f.iloc[:-1].reset_index(drop=True)


class ModeloApp:
    """Wrapper de producción para la app con personalización online en <5 ms."""

    def __init__(self, bundle_path: str | Path = MODELO_DEFAULT):
        bundle = joblib.load(bundle_path)
        self.modelo_p: ModeloJerarquico = bundle["modelo_pseudobrote"]
        self.modelo_mg: ModeloJerarquico = bundle["modelo_moderado_grave"]
        self.modelo_f: ModeloJerarquico = bundle["modelo_fatiga"]

    def actualizar_paciente(
        self,
        paciente_id: str,
        historial_dias: List[dict] | pd.DataFrame,
        perfil_paciente: Optional[dict] = None,
    ) -> dict:
        """
        Reajusta SOLO los pesos personalizados de `paciente_id` a partir de su historial
        (sin tocar el modelo poblacional). Tarda <5 ms.
        Devuelve los pesos serializables en JSON para guardarlos en BD.
        """
        t0 = time.perf_counter()
        df = pd.DataFrame(historial_dias) if not isinstance(historial_dias, pd.DataFrame) else historial_dias
        perfil = dict(perfil_paciente or {}, paciente=paciente_id)
        f = _construir_features_paciente(df, perfil_paciente=perfil, prevision_manana=None)

        bp, cov_p = self.modelo_p.adaptar_paciente(f, "obs_alguno")
        bmg, cov_mg = self.modelo_mg.adaptar_paciente(f, "obs_moderado_grave")
        bf, cov_f = self.modelo_f.adaptar_paciente(f, "obs_fatiga")

        self.modelo_p.registrar_paciente(paciente_id, bp, cov_p)
        self.modelo_mg.registrar_paciente(paciente_id, bmg, cov_mg)
        self.modelo_f.registrar_paciente(paciente_id, bf, cov_f)

        return {
            "paciente_id": paciente_id,
            "dias_usados": int(f["obs_alguno"].notna().sum()),
            "tiempo_ms": round((time.perf_counter() - t0) * 1000, 2),
            "pesos_json": {
                "bp": bp.round(5).tolist(),
                "cov_p": cov_p.round(6).tolist(),
                "bmg": bmg.round(5).tolist(),
                "cov_mg": cov_mg.round(6).tolist(),
                "bf": bf.round(5).tolist(),
                "cov_f": cov_f.round(6).tolist(),
            },
        }

    def cargar_pesos_paciente(self, paciente_id: str, pesos_json: dict) -> None:
        """Restaura los pesos personalizados de un paciente guardados en BD/JSON."""
        self.modelo_p.registrar_paciente(paciente_id, np.array(pesos_json["bp"]), np.array(pesos_json["cov_p"]))
        self.modelo_mg.registrar_paciente(paciente_id, np.array(pesos_json["bmg"]), np.array(pesos_json["cov_mg"]))
        self.modelo_f.registrar_paciente(paciente_id, np.array(pesos_json["bf"]), np.array(pesos_json["cov_f"]))

    def predecir_manana(
        self,
        paciente_id: str,
        historial_reciente: List[dict] | pd.DataFrame,
        prevision_manana: dict,
        perfil_paciente: Optional[dict] = None,
    ) -> dict:
        """Predice riesgo de pseudobrote, fatiga y motivos para mañana en <5 ms."""
        t0 = time.perf_counter()
        df = pd.DataFrame(historial_reciente) if not isinstance(historial_reciente, pd.DataFrame) else historial_reciente
        perfil = dict(perfil_paciente or {}, paciente=paciente_id)
        f = _construir_features_paciente(df, perfil_paciente=perfil, prevision_manana=prevision_manana)
        fila_df = f.iloc[[-1]].copy()
        fila = fila_df.iloc[0]

        prob, pmin, pmax = self.modelo_p.predecir(fila_df)
        prob_mg, _, _ = self.modelo_mg.predecir(fila_df)
        # Coherencia probabilística: P(moderado/grave) <= P(cualquier pseudobrote)
        prob_mg = np.minimum(prob_mg, prob)
        fat, fmin, fmax = self.modelo_f.predecir(fila_df)

        riesgo_pct = int(round(float(prob[0]) * 100))
        fatiga_val = round(float(np.clip(fat[0], 0.0, 10.0)), 1)

        if riesgo_pct >= 35 or fatiga_val >= 7.0:
            nivel = "ALT"
        elif riesgo_pct >= 18 or fatiga_val >= 5.5:
            nivel = "MODERAT"
        else:
            nivel = "BAIX"

        # Regla de seguridad clínica (diapositiva 4): empeoramiento intenso >24h -> posible brote real
        ult_2 = df.tail(2)
        alerta_brote_real = False
        if len(ult_2) >= 2 and "pseudobrote" in ult_2.columns:
            if (ult_2["pseudobrote"].fillna(0) >= 1).all():
                alerta_brote_real = True

        return {
            "paciente": paciente_id,
            "personalizado": paciente_id in self.modelo_p.pacientes,
            "nivel_riesgo": nivel,
            "riesgo_pseudobrote": riesgo_pct,
            "margen_pseudobrote": [int(round(float(pmin[0]) * 100)), int(round(float(pmax[0]) * 100))],
            "riesgo_moderado_grave": int(round(float(prob_mg[0]) * 100)),
            "fatiga_prevista": fatiga_val,
            "margen_fatiga": [round(float(np.clip(fmin[0], 0.0, 10.0)), 1), round(float(np.clip(fmax[0], 0.0, 10.0)), 1)],
            "motivos": self.modelo_p.motivos(fila, cuantos=3),
            "alerta_posible_brote_real": alerta_brote_real,
            "tiempo_ms": round((time.perf_counter() - t0) * 1000, 2),
        }


if __name__ == "__main__":
    app = ModeloApp()
    # Demo: simular un usuario NUEVO que registra 30 días, personalizamos en <5ms y predecimos mañana
    diario = pd.read_csv(RAIZ / "data" / "generado" / "diario.csv.gz")
    pac = pd.read_csv(RAIZ / "data" / "generado" / "pacientes.csv")
    nuevo_id = pac[pac["nuevo"] == 1]["paciente"].iloc[0]
    perfil = pac[pac["paciente"] == nuevo_id].iloc[0].to_dict()
    hist_30 = diario[diario["paciente"] == nuevo_id].head(30)

    print(f"=== 1. Personalización ONLINE de usuario nuevo {nuevo_id} con 30 días ===")
    upd = app.actualizar_paciente(nuevo_id, hist_30, perfil_paciente=perfil)
    print(f"Actualizado en {upd['tiempo_ms']} ms ({upd['dias_usados']} días observados)")

    print("\n=== 2. Predicción para un día de ola de calor mañana ===")
    pred = app.predecir_manana(
        paciente_id=nuevo_id,
        historial_reciente=hist_30.tail(7),
        prevision_manana={
            "tmax_prevista": 34.5,
            "sensacion_prevista": 36.0,
            "tmax_media21": 27.0,
            "humedad": 72.0,
            "laborable": 1,
            "consejo_dado": 1,
        },
        perfil_paciente=perfil,
    )
    print(json.dumps(pred, indent=2, ensure_ascii=False))
