"""Genera el dataset sintético de pacientes con EM cruzado con meteorología real.

Cada paciente tiene sensibilidades ocultas (al calor, al frío, al sueño, al estrés y al
esfuerzo). Día a día se simulan su sueño, estrés, actividad, fiebre y hábitos, y de ahí
salen el nivel de pseudobrote y la fatiga. El generador es a propósito más complicado que
el modelo que se entrenará después: tiene combinaciones de factores, efectos con retraso,
un factor oculto, errores al contestar y días sin respuesta.

Salida en data/generado/:
  pacientes.csv           lo que la app sabría de cada persona
  diario.csv.gz           lo que la app habría recogido cada día
  verdad_pacientes.csv    sensibilidades y umbrales ocultos (solo para comprobar)
  verdad_diaria.csv.gz    riesgo real y valores sin huecos (solo para comprobar)

Uso:  python src/generar_datos.py [--pacientes 400] [--semilla 2026]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from descargar_meteo import CARPETA as CARPETA_METEO
from descargar_meteo import CIUDADES

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "data" / "generado"

INICIO_ESTUDIO = "2024-12-01"
FIN_ESTUDIO = "2026-11-30"
CORTE_PRUEBA = "2025-12-01"  # primer año para entrenar, segundo para comprobar

# Zona de confort para separar calor y frío (°C)
CONFORT_MIN, CONFORT_MAX = 18.0, 24.0

# Frecuencia objetivo: proporción de días con algún pseudobrote
OBJETIVO_PSEUDOBROTE = 0.09

# Perfiles: peso en la población y sensibilidad media a cada factor.
# El calor afecta con claridad a los tres primeros perfiles (alrededor del 70 %),
# dentro del 60-80 % que cita la literatura para el fenómeno de Uhthoff.
#                    peso  calor  frio  sueno estres esfuerzo
PERFILES = {
    "calor":        (0.45, 1.60, 0.10, 0.35, 0.30, 0.50),
    "sueno_estres": (0.25, 0.40, 0.10, 1.00, 0.90, 0.30),
    "esfuerzo":     (0.15, 0.70, 0.15, 0.40, 0.30, 1.30),
    "frio":         (0.15, 0.15, 0.80, 0.50, 0.50, 0.40),
}
FACTORES = ["calor", "frio", "sueno", "estres", "esfuerzo"]


def sigmoide(x):
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------------------
# Meteorología
# --------------------------------------------------------------------------------------

def cargar_meteo() -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    """Devuelve las fechas del estudio y, por variable, una matriz ciudad x día."""
    columnas: dict[str, list[np.ndarray]] = {}
    fechas = None
    for ciudad in CIUDADES:
        m = pd.read_csv(CARPETA_METEO / f"{ciudad}.csv", parse_dates=["fecha"]).set_index("fecha")
        m = m.interpolate(limit_direction="both")
        m["cambio_tmax"] = m["tmax"].diff()
        # Media de las tres semanas anteriores, sin contar el propio día
        m["tmax_media21"] = m["tmax"].shift(1).rolling(21, min_periods=7).mean()
        m = m.loc[INICIO_ESTUDIO:FIN_ESTUDIO]
        fechas = m.index
        for col in m.columns:
            columnas.setdefault(col, []).append(m[col].to_numpy(float))
    return fechas, {col: np.vstack(v) for col, v in columnas.items()}


# --------------------------------------------------------------------------------------
# Pacientes
# --------------------------------------------------------------------------------------

def crear_pacientes(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    nombres = list(PERFILES)
    tabla = np.array([PERFILES[p] for p in nombres])
    perfil = rng.choice(len(nombres), n, p=tabla[:, 0])
    # Cada persona se desvía de la media de su perfil
    sens = tabla[perfil, 1:] * np.exp(rng.normal(0, 0.35, (n, 5)))

    discapacidad = rng.choice(3, n, p=[0.60, 0.30, 0.10])  # 0 leve, 1 moderada, 2 grave
    pesos_ciudad = np.array([c[2] for c in CIUDADES.values()])

    p = {
        "paciente": np.array([f"P{i:04d}" for i in range(1, n + 1)]),
        "perfil": np.array(nombres)[perfil],
        "sexo": rng.choice(["mujer", "hombre"], n, p=[0.67, 0.33]),
        "edad": np.clip(rng.normal(44, 11, n), 20, 75).round().astype(int),
        "ciudad_idx": rng.choice(len(CIUDADES), n, p=pesos_ciudad / pesos_ciudad.sum()),
        "discapacidad": discapacidad,
        "wearable": rng.random(n) < 0.50,
        "nuevo": rng.random(n) < 0.15,  # apartados para la prueba de usuario nuevo
        # Sensibilidades ocultas
        "s_calor": sens[:, 0],
        "s_frio": sens[:, 1],
        "s_sueno": sens[:, 2],
        "s_estres": sens[:, 3],
        "s_esfuerzo": sens[:, 4],
        "s_subida": 0.5 * sens[:, 0] * np.exp(rng.normal(0, 0.30, n)),
        "s_aclimatacion": 0.4 * sens[:, 0] * np.exp(rng.normal(0, 0.30, n)),
        "s_inactividad": 0.25 * np.exp(rng.normal(0, 0.40, n)),
        # Punto de partida y umbrales propios (leve -> moderado -> grave)
        "propension": rng.normal(0, 0.60, n) + 0.25 * discapacidad,
        "salto_moderado": np.exp(rng.normal(np.log(1.1), 0.25, n)),
        "salto_grave": np.exp(rng.normal(np.log(1.3), 0.25, n)),
        # La fatiga reacciona a los mismos factores, pero no con el mismo peso
        "fatiga_base": np.clip(rng.normal(4.0, 1.2, n) + 0.6 * discapacidad, 1, 8),
        "mult_fatiga": np.exp(rng.normal(0, 0.30, (n, 4))),
        # Hábitos
        "sueno_media": np.clip(rng.normal(6.9, 0.7, n), 5, 9),
        "estres_media": np.clip(rng.normal(1.0, 0.4, n), 0.2, 2.2),
        "carga_habitual": np.exp(rng.normal(np.log(30), 0.5, n)) * (1 - 0.25 * discapacidad),
        "exposicion_calor": rng.beta(4, 3, n),  # parte del calor de la calle que vive
        "adherencia": rng.beta(5, 3, n),  # probabilidad de seguir un consejo
        "constancia": rng.beta(12, 2, n),  # probabilidad de contestar el cuestionario
        "pulso_base": rng.normal(64, 7, n),
        "p_alcohol": rng.beta(2, 8, n),
        "p_cafeina": rng.beta(2, 5, n),
        "p_cena": rng.beta(2, 6, n),
        "p_salta": rng.beta(1.5, 10, n),
        "hidratacion_media": rng.normal(1.0, 0.35, n),
    }
    return p


# --------------------------------------------------------------------------------------
# Simulación día a día
# --------------------------------------------------------------------------------------

def simular(p: dict, fechas: pd.DatetimeIndex, meteo: dict, desplazamiento: float, semilla: int) -> dict:
    """Simula todos los días para todos los pacientes. Devuelve matrices día x paciente."""
    rng = np.random.default_rng(semilla)
    n, dias = len(p["paciente"]), len(fechas)
    c = p["ciudad_idx"]

    # La previsión que tendría la app la víspera: el dato real con algo de error
    prev_tmax = meteo["tmax"] + rng.normal(0, 1.2, meteo["tmax"].shape)
    prev_sens = meteo["sensacion_max"] + rng.normal(0, 1.5, meteo["tmax"].shape)

    nombres = [
        "horas_sueno", "calidad_sueno", "estres", "estres_nivel", "fiebre", "calor_real",
        "calor_vivido", "frio_real", "exposicion", "hidratacion", "consejo_dado",
        "consejo_seguido", "carga", "esfuerzo_relativo", "exceso", "inactividad", "alcohol",
        "cafeina", "cena_tardia", "comida_saltada", "oculto", "carga_latente", "p_alguno",
        "p_moderado_grave", "nivel", "fatiga", "fatiga_desv", "deficit", "pasos",
        "min_intensos", "pulso_reposo", "lleva_wearable", "tmax_prevista",
        "sensacion_prevista",
    ]
    r = {k: np.zeros((dias, n)) for k in nombres}

    estres_ayer = p["estres_media"].copy()
    fatiga_ayer = np.zeros(n)
    exceso_ayer = np.zeros(n)
    alcohol_ayer = np.zeros(n)
    cafeina_ayer = np.zeros(n)
    cena_ayer = np.zeros(n)
    ruido_sueno = np.zeros(n)
    oculto = np.zeros(n)
    dias_fiebre = np.zeros(n, dtype=int)
    deficits = np.zeros((3, n))
    historial_carga = np.tile(p["carga_habitual"], (28, 1))

    for t, fecha in enumerate(fechas):
        dia_semana = fecha.day_of_week
        finde = dia_semana >= 5
        laborable = not finde
        invierno = fecha.month in (12, 1, 2)

        tmax = meteo["tmax"][c, t]
        tmin = meteo["tmin"][c, t]
        sens = meteo["sensacion_max"][c, t]
        cambio = meteo["cambio_tmax"][c, t]
        media21 = meteo["tmax_media21"][c, t]

        # --- Sueño de anoche -----------------------------------------------------------
        ruido_sueno = 0.3 * ruido_sueno + rng.normal(0, 0.75, n)
        horas = (
            p["sueno_media"]
            + (0.35 if finde else 0.0)
            - 0.12 * np.maximum(0, tmin - 20)  # las noches calurosas se duerme peor
            - 0.25 * (estres_ayer - p["estres_media"])
            - 0.30 * cafeina_ayer
            - 0.25 * alcohol_ayer
            - 0.15 * cena_ayer
            + ruido_sueno
        )
        horas = np.clip(horas, 3, 10.5)
        deficit = p["sueno_media"] - horas
        deficits = np.vstack([deficits[1:], deficit])
        deficit3 = deficits.mean(axis=0)
        calidad = np.clip(
            np.round(6 - 1.3 * deficit - 0.25 * np.maximum(0, tmin - 22) + rng.normal(0, 1.1, n)), 1, 10
        )

        # --- Estrés ---------------------------------------------------------------------
        estres = (
            p["estres_media"]
            + 0.5 * (estres_ayer - p["estres_media"])
            + (0.10 if laborable else -0.25)
            + 0.15 * np.maximum(deficit, 0)
            + rng.normal(0, 0.55, n)
        )
        estres = np.clip(estres, 0, 3.5)
        estres_nivel = np.digitize(estres, [0.5, 1.5, 2.5])

        # --- Fiebre o infección -----------------------------------------------------------
        empieza = (dias_fiebre == 0) & (rng.random(n) < 0.008 * (1.8 if invierno else 1.0))
        dias_fiebre = np.where(empieza, rng.integers(2, 6, n), dias_fiebre)
        fiebre = dias_fiebre > 0
        dias_fiebre = np.maximum(0, dias_fiebre - 1)

        # --- Calor y frío -----------------------------------------------------------------
        calor_calle = np.maximum(0, sens - CONFORT_MAX) / 6
        frio_calle = np.maximum(0, CONFORT_MIN - tmax) / 6
        subida = np.maximum(0, cambio) / 5
        anomalia = np.maximum(0, tmax - media21) / 5
        anomalia_fria = np.maximum(0, media21 - tmax) / 5

        # Consejos: una primera versión de la app avisa con la previsión de calor
        consejo_dado = (prev_sens[c, t] >= 29) | ((prev_tmax[c, t] - meteo["tmax"][c, t - 1]) >= 6 if t else False)
        consejo_dado = np.broadcast_to(consejo_dado, (n,))
        seguido = consejo_dado & (rng.random(n) < p["adherencia"])

        exposicion = np.clip(p["exposicion_calor"] + (0.10 if finde else 0.0) + rng.normal(0, 0.18, n), 0.05, 1)
        exposicion = np.where(seguido, exposicion * 0.6, exposicion)
        hidratacion = np.clip(np.round(p["hidratacion_media"] + 0.3 * seguido + rng.normal(0, 0.5, n)), 0, 2)
        calor_extra = (rng.random(n) < 0.05) * 0.5  # ducha muy caliente, cocina, sauna
        calor = calor_calle * exposicion * (1 + 0.2 * (hidratacion == 0)) + calor_extra
        calor_vivido = np.digitize(calor + rng.normal(0, 0.12, n), [0.15, 0.6, 1.2])
        frio = frio_calle * np.clip(exposicion + 0.2, 0, 1) + 0.3 * anomalia_fria

        # --- Actividad ---------------------------------------------------------------------
        descanso = rng.random(n) < 0.18
        carga = (
            p["carga_habitual"]
            * np.exp(rng.normal(0, 0.55, n))
            * (1.25 if finde else 1.0)
            * (1 - 0.08 * np.clip(fatiga_ayer, 0, 5))  # con fatiga se mueven menos
            * (1 - 0.15 * np.minimum(calor_calle, 2))
            * np.where(descanso, 0.15, 1.0)
        )
        carga = np.where(fiebre, carga * 0.3, carga)
        carga = np.where(seguido, np.minimum(carga, p["carga_habitual"] * 1.2), carga)
        media28 = historial_carga.mean(axis=0)
        relativo = carga / media28
        exceso = np.maximum(0, relativo - 1.5)
        historial_carga = np.vstack([historial_carga[1:], carga])
        relativo7 = historial_carga[-7:].mean(axis=0) / media28
        inactividad = np.maximum(0, 0.6 - relativo7)

        # --- Hábitos de hoy ----------------------------------------------------------------
        alcohol = rng.random(n) < p["p_alcohol"] * (1.8 if finde else 0.8)
        cafeina = rng.random(n) < p["p_cafeina"]
        cena = rng.random(n) < p["p_cena"] * (1.5 if finde else 1.0)
        salta = rng.random(n) < p["p_salta"] * (1 + 0.5 * (estres > 1.5))

        # --- Factor oculto: lo que la app no ve ---------------------------------------------
        oculto = 0.6 * oculto + rng.normal(0, 0.5, n)

        # --- Pseudobrote --------------------------------------------------------------------
        latente = (
            desplazamiento
            + p["propension"]
            + p["s_calor"] * calor
            + p["s_subida"] * subida * exposicion
            + p["s_aclimatacion"] * anomalia * exposicion
            + p["s_frio"] * frio
            + p["s_sueno"] * (0.7 * np.clip(deficit, -1, 4) + 0.5 * np.clip(deficit3, -1, 3))
            + p["s_estres"] * (0.6 * (estres - 1) + 0.3 * (estres_ayer - 1))
            + p["s_esfuerzo"] * (0.7 * exceso + 0.5 * exceso_ayer)
            + p["s_inactividad"] * 2 * inactividad
            + 0.6 * p["s_calor"] * calor * np.minimum(exceso, 2)  # ejercicio con calor
            + 1.6 * fiebre
            + 0.15 * np.clip(fatiga_ayer, -3, 5)
            + 0.15 * alcohol_ayer
            + 0.10 * salta
            + oculto
        )
        z = latente + rng.logistic(0, 1, n)
        corte2 = p["salto_moderado"]
        corte3 = corte2 + p["salto_grave"]
        nivel = (z > 0).astype(int) + (z > corte2) + (z > corte3)

        # --- Fatiga -------------------------------------------------------------------------
        mf = p["mult_fatiga"]
        efecto = (
            mf[:, 0] * 0.6 * p["s_calor"] * calor
            + mf[:, 1] * 0.9 * p["s_sueno"] * (np.clip(deficit, -1.5, 4) + 0.5 * deficit3)
            + mf[:, 2] * 0.7 * p["s_estres"] * (estres - 1)
            + mf[:, 3] * p["s_esfuerzo"] * (0.3 * exceso + 0.6 * exceso_ayer)
            + 0.5 * p["s_frio"] * frio
            + 1.3 * fiebre
            + 0.7 * nivel
            + 0.5 * oculto
            + 0.20 * salta
            + 0.15 * alcohol_ayer
        )
        fatiga_desv = 0.45 * fatiga_ayer + efecto + rng.normal(0, 0.7, n)
        fatiga = np.clip(np.round(p["fatiga_base"] + fatiga_desv), 0, 10)

        # --- Lo que mediría un wearable -------------------------------------------------------
        lleva = p["wearable"] & (rng.random(n) > 0.08)
        pasos = np.round(2500 + 120 * carga * np.exp(rng.normal(0, 0.15, n)))
        min_intensos = np.round(carga * rng.uniform(0.2, 0.5, n))
        pulso = np.round(
            p["pulso_base"] + 4 * fiebre + 0.8 * np.maximum(deficit, 0) + 1.5 * exceso_ayer
            + 0.5 * oculto + rng.normal(0, 1.5, n)
        )

        for nombre, valor in (
            ("horas_sueno", horas), ("calidad_sueno", calidad), ("estres", estres),
            ("estres_nivel", estres_nivel), ("fiebre", fiebre), ("calor_real", calor),
            ("calor_vivido", calor_vivido), ("frio_real", frio), ("exposicion", exposicion),
            ("hidratacion", hidratacion), ("consejo_dado", consejo_dado),
            ("consejo_seguido", seguido), ("carga", carga), ("esfuerzo_relativo", relativo),
            ("exceso", exceso), ("inactividad", inactividad), ("alcohol", alcohol),
            ("cafeina", cafeina), ("cena_tardia", cena), ("comida_saltada", salta),
            ("oculto", oculto), ("carga_latente", latente), ("p_alguno", sigmoide(latente)),
            ("p_moderado_grave", sigmoide(latente - corte2)), ("nivel", nivel),
            ("fatiga", fatiga), ("fatiga_desv", fatiga_desv), ("deficit", deficit),
            ("pasos", pasos), ("min_intensos", min_intensos), ("pulso_reposo", pulso),
            ("lleva_wearable", lleva), ("tmax_prevista", prev_tmax[c, t]),
            ("sensacion_prevista", prev_sens[c, t]),
        ):
            r[nombre][t] = valor

        estres_ayer, fatiga_ayer, exceso_ayer = estres, np.clip(fatiga_desv, -4, 6), exceso
        alcohol_ayer, cafeina_ayer, cena_ayer = alcohol.astype(float), cafeina.astype(float), cena.astype(float)

    return r


def calibrar(p: dict, fechas, meteo, semilla: int) -> float:
    """Busca el desplazamiento que da la frecuencia objetivo de días con pseudobrote."""
    bajo, alto = -8.0, 0.0
    for _ in range(14):
        medio = (bajo + alto) / 2
        tasa = (simular(p, fechas, meteo, medio, semilla)["nivel"] >= 1).mean()
        bajo, alto = (medio, alto) if tasa < OBJETIVO_PSEUDOBROTE else (bajo, medio)
    return (bajo + alto) / 2


# --------------------------------------------------------------------------------------
# De la simulación a lo que la app habría recogido
# --------------------------------------------------------------------------------------

def construir_tablas(p: dict, fechas, meteo, r: dict, semilla: int):
    rng = np.random.default_rng(semilla + 1)
    n, dias = len(p["paciente"]), len(fechas)
    forma = (dias, n)
    c = p["ciudad_idx"]

    # Quién contesta: menos los días malos, que es justo lo que pasará en la realidad
    p_completo = p["constancia"] - 0.18 * (r["nivel"] >= 2) - 0.03 * np.clip(r["fatiga_desv"], 0, 4)
    completo = rng.random(forma) < p_completo
    rapida = ~completo & (rng.random(forma) < 0.6)
    manana = rng.random(forma) < np.minimum(p["constancia"] + 0.05, 0.99)
    lleva = r["lleva_wearable"].astype(bool)

    def largo(matriz):
        return np.asarray(matriz).T.reshape(-1)  # ordenado por paciente y luego por fecha

    def solo_si(matriz, mascara):
        return largo(np.where(mascara, matriz, np.nan))

    def por_ciudad(col):
        return largo(meteo[col][c].T)

    respuesta = np.where(completo, "completa", np.where(rapida, "rapida", "ninguna"))
    en_prueba = fechas >= pd.Timestamp(CORTE_PRUEBA)
    semana_prueba = fechas.day >= 22

    # Actividad: del wearable si lo lleva; si no, la categoría que contesta por la noche
    categoria = np.digitize(r["carga"], [5, 20, 50])  # 0 nada, 1 ligera, 2 moderada, 3 intensa
    carga_categoria = np.array([0.0, 12.0, 32.0, 75.0])[categoria]
    carga_medida = r["carga"] * np.exp(rng.normal(0, 0.05, forma))
    carga_obs = np.where(lleva, carga_medida, np.where(completo, carga_categoria, np.nan))

    diario = pd.DataFrame(
        {
            "paciente": np.repeat(p["paciente"], dias),
            "fecha": np.tile(fechas.strftime("%Y-%m-%d"), n),
            "particion_tiempo": np.tile(np.where(en_prueba, "prueba", "entreno"), n),
            "particion_bloques": np.tile(np.where(semana_prueba, "prueba", "entreno"), n),
            "laborable": np.tile((fechas.day_of_week < 5).astype(int), n),
            # Meteorología real del municipio
            "tmax": por_ciudad("tmax"),
            "tmin": por_ciudad("tmin"),
            "sensacion_max": por_ciudad("sensacion_max"),
            "humedad": por_ciudad("humedad"),
            "presion": por_ciudad("presion"),
            "horas_sol": por_ciudad("horas_sol"),
            "horas_luz": por_ciudad("horas_luz"),
            "cambio_tmax": por_ciudad("cambio_tmax").round(1),
            "tmax_media21": por_ciudad("tmax_media21").round(1),
            "tmax_prevista": largo(r["tmax_prevista"]).round(1),
            "sensacion_prevista": largo(r["sensacion_prevista"]).round(1),
            # Pregunta de la mañana
            "calidad_sueno": solo_si(r["calidad_sueno"], manana),
            # Cuestionario de la noche
            "respuesta": largo(respuesta),
            "fatiga": solo_si(r["fatiga"], completo),
            "pseudobrote": solo_si(r["nivel"] >= 1, completo | rapida),
            "nivel_pseudobrote": solo_si(r["nivel"], completo),
            "estres": solo_si(r["estres_nivel"], completo),
            "fiebre": solo_si(r["fiebre"], completo),
            "calor_vivido": solo_si(r["calor_vivido"], completo),
            "hidratacion": solo_si(r["hidratacion"], completo),
            "alcohol": solo_si(r["alcohol"], completo),
            "cafeina_tarde": solo_si(r["cafeina"], completo),
            "cena_tardia": solo_si(r["cena_tardia"], completo),
            "comida_saltada": solo_si(r["comida_saltada"], completo),
            "consejo_dado": largo(r["consejo_dado"]).astype(int),
            "consejo_seguido": solo_si(r["consejo_seguido"], completo & r["consejo_dado"].astype(bool)),
            "actividad_categoria": solo_si(categoria, completo & ~lleva),
            # Wearable
            "lleva_wearable": largo(lleva).astype(int),
            "horas_sueno": solo_si(r["horas_sueno"] + rng.normal(0, 0.25, forma), lleva).round(2),
            "pasos": solo_si(r["pasos"], lleva),
            "min_intensos": solo_si(r["min_intensos"], lleva),
            "pulso_reposo": solo_si(r["pulso_reposo"], lleva),
            "carga_actividad": largo(carga_obs).round(1),
        }
    )

    verdad_diaria = pd.DataFrame(
        {
            "paciente": diario["paciente"],
            "fecha": diario["fecha"],
            "nivel_real": largo(r["nivel"]).astype(int),
            "fatiga_real": largo(r["fatiga"]).astype(int),
            "p_alguno": largo(r["p_alguno"]).round(4),
            "p_moderado_grave": largo(r["p_moderado_grave"]).round(4),
            "calor_real": largo(r["calor_real"]).round(3),
            "frio_real": largo(r["frio_real"]).round(3),
            "deficit_sueno": largo(r["deficit"]).round(2),
            "estres_real": largo(r["estres"]).round(2),
            "esfuerzo_relativo": largo(r["esfuerzo_relativo"]).round(2),
            "factor_oculto": largo(r["oculto"]).round(3),
        }
    )

    ciudades = np.array(list(CIUDADES))
    pacientes = pd.DataFrame(
        {
            "paciente": p["paciente"],
            "sexo": p["sexo"],
            "edad": p["edad"],
            "ciudad": ciudades[c],
            "discapacidad": np.array(["leve", "moderada", "grave"])[p["discapacidad"]],
            "wearable": p["wearable"].astype(int),
            "nuevo": p["nuevo"].astype(int),
        }
    )

    ocultas = [
        "perfil", "s_calor", "s_frio", "s_sueno", "s_estres", "s_esfuerzo", "s_subida",
        "s_aclimatacion", "s_inactividad", "propension", "salto_moderado", "salto_grave",
        "fatiga_base", "sueno_media", "estres_media", "carga_habitual", "exposicion_calor",
        "adherencia", "constancia",
    ]
    verdad_pacientes = pd.DataFrame({"paciente": p["paciente"], **{k: p[k] for k in ocultas}})
    verdad_pacientes[ocultas[1:]] = verdad_pacientes[ocultas[1:]].round(3)

    return pacientes, diario, verdad_pacientes, verdad_diaria


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pacientes", type=int, default=400)
    parser.add_argument("--semilla", type=int, default=2026)
    args = parser.parse_args()

    rng = np.random.default_rng(args.semilla)
    fechas, meteo = cargar_meteo()
    p = crear_pacientes(args.pacientes, rng)

    desplazamiento = calibrar(p, fechas, meteo, args.semilla)
    r = simular(p, fechas, meteo, desplazamiento, args.semilla)
    pacientes, diario, verdad_pacientes, verdad_diaria = construir_tablas(p, fechas, meteo, r, args.semilla)

    SALIDA.mkdir(parents=True, exist_ok=True)
    pacientes.to_csv(SALIDA / "pacientes.csv", index=False)
    diario.to_csv(SALIDA / "diario.csv.gz", index=False)
    verdad_pacientes.to_csv(SALIDA / "verdad_pacientes.csv", index=False)
    verdad_diaria.to_csv(SALIDA / "verdad_diaria.csv.gz", index=False)

    print(f"Pacientes: {len(pacientes)}   Días: {len(fechas)}   Filas: {len(diario):,}")
    print(f"Desplazamiento calibrado: {desplazamiento:.3f}")
    print(f"Días con pseudobrote: {(r['nivel'] >= 1).mean():.1%}   moderado o grave: {(r['nivel'] >= 2).mean():.1%}")
    print(f"Guardado en {SALIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
