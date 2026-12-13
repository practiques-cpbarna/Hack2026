"""
Modelo jerárquico mejorado (interpretable, sin cajas negras, cero fugas temporales)
para predecir mañana:
  1. Riesgo de pseudobrote (cualquier nivel y moderado/grave) con margen de confianza.
  2. Fatiga prevista (0 a 10).
  3. Sensibilidades individuales (fusión multitarea pseudobrote + fatiga) y perfiles.
  4. Curva de personalización: a partir de cuántos días el modelo personal supera al general.

Además incluye `adaptar_paciente()` para personalización online en <5 ms dentro de la app
sin reentrenar los 400 pacientes, y exporta el modelo listo para producción.

Solo usa numpy, pandas, scipy y joblib.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from comprobar_datos import roc_auc_score

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data" / "generado"
RESULTADOS = RAIZ / "resultados"

CONFORT_MIN, CONFORT_MAX = 18.0, 24.0

# Variables permitidas según docs/dataset.md:
# - Entorno de mañana (t+1): SOLO previsión (tmax_prevista, sensacion_prevista, tmax_media21,
#   humedad, laborable, consejo_dado).
# - Persona / wearable / entorno de hoy (<= t): estrictamente causal.
ENTORNO = [
    "calor",
    "calor_extremo",
    "frio",
    "subida",
    "bajada",
    "sobre_habitual",
    "bajo_habitual",
    "humedad",
    "laborable",
    "consejo_dado_manana",
    "cambio_presion_hoy",
    "horas_luz_baja",
    "calor_hoy_meteo",
]

PERSONA = [
    "sueno_malo",
    "sueno_3dias",
    "horas_sueno_def",
    "estres",
    "estres_3dias",
    "fiebre",
    "fiebre_ayer",
    "fatiga_hoy",
    "fatiga_3dias",
    "fatiga_media_personal",
    "pseudobrote_hoy",
    "nivel_pseudo_hoy",
    "pseudo_7dias",
    "calor_vivido",
    "exceso",
    "exceso_ayer",
    "inactividad",
    "pulso_alto",
    "hidratacion_baja",
    "habitos_riesgo",
    "consejo_seguido",
    "resp_rapida",
    "resp_ninguna",
    # Interacciones clínicamente interpretables
    "calor_x_exceso",
    "calor_x_hidratacion",
    "calor_x_sueno",
    # Variables estáticas (ayudan especialmente en cold-start / usuarios nuevos)
    "disc_moderada",
    "disc_grave",
    "edad_norm",
]

VARIABLES = ENTORNO + PERSONA

# Variables con peso personalizado por persona (encogido hacia el común)
PERSONALES = [
    "calor",
    "frio",
    "subida",
    "sueno_malo",
    "estres",
    "exceso",
    "exceso_ayer",
    "fatiga_hoy",
    "calor_vivido",
]

NOMBRES = {
    "calor": "calor previsto",
    "calor_extremo": "calor extremo previsto",
    "frio": "frío previsto",
    "subida": "subida brusca de temperatura",
    "bajada": "bajada brusca de temperatura",
    "sobre_habitual": "más calor del habitual estas semanas",
    "bajo_habitual": "más frío del habitual estas semanas",
    "humedad": "humedad",
    "laborable": "día laborable",
    "consejo_dado_manana": "día con alerta preventiva",
    "cambio_presion_hoy": "bajada de presión atmosférica",
    "horas_luz_baja": "pocas horas de luz natural",
    "calor_hoy_meteo": "calor acumulado hoy",
    "sueno_malo": "has dormido mal",
    "sueno_3dias": "déficit de sueño acumulado (3 días)",
    "horas_sueno_def": "pocas horas de sueño (wearable)",
    "estres": "estrés",
    "estres_3dias": "estrés mantenido (3 días)",
    "fiebre": "fiebre o infección",
    "fiebre_ayer": "fiebre reciente (ayer)",
    "fatiga_hoy": "fatiga de hoy",
    "fatiga_3dias": "fatiga sostenida (3 días)",
    "fatiga_media_personal": "fatiga basal habitual",
    "pseudobrote_hoy": "pseudobrote hoy",
    "nivel_pseudo_hoy": "intensidad del pseudobrote hoy",
    "pseudo_7dias": "racha reciente de pseudobrotes",
    "calor_vivido": "calor que has pasado hoy",
    "exceso": "esfuerzo por encima de lo habitual",
    "exceso_ayer": "esfuerzo acumulado de ayer",
    "inactividad": "varios días de poca actividad",
    "pulso_alto": "pulso en reposo elevado (wearable)",
    "hidratacion_baja": "poca hidratación hoy",
    "habitos_riesgo": "hábitos desfavorables (alcohol/cafeína/comidas)",
    "consejo_seguido": "seguiste los consejos",
    "resp_rapida": "respuesta rápida (día difícil)",
    "resp_ninguna": "sin cuestionario hoy",
    "calor_x_exceso": "combinación de calor y esfuerzo",
    "calor_x_hidratacion": "calor con poca hidratación",
    "calor_x_sueno": "calor tras dormir mal",
    "disc_moderada": "discapacidad basal moderada",
    "disc_grave": "discapacidad basal grave",
    "edad_norm": "edad",
    "sueno_anoche": "has dormido mal esta noche",
}


def sigmoide(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


# --------------------------------------------------------------------------------------
# Feature engineering estrictamente causal (cero fugas temporales)
# --------------------------------------------------------------------------------------

def preparar() -> pd.DataFrame:
    """Construye una fila por persona y día con todo lo disponible la noche t para predecir t+1."""
    d = pd.read_csv(DATOS / "diario.csv.gz", parse_dates=["fecha"])
    v = pd.read_csv(DATOS / "verdad_diaria.csv.gz", parse_dates=["fecha"])
    pac = pd.read_csv(DATOS / "pacientes.csv")

    d = d.merge(v[["paciente", "fecha", "nivel_real", "fatiga_real"]], on=["paciente", "fecha"])
    d = d.merge(pac[["paciente", "nuevo", "discapacidad", "edad", "sexo"]], on="paciente")
    d = d.sort_values(["paciente", "fecha"]).reset_index(drop=True)
    g = d.groupby("paciente", sort=False)

    def manana(col):
        return g[col].shift(-1)

    def ayer(col):
        return g[col].shift(1)

    def media_previa(col):
        """Media causal de la propia persona hasta ayer; el primer día, la media global."""
        return g[col].transform(lambda s: s.expanding().mean().shift(1)).fillna(d[col].mean())

    def ffill_causal(col, limit: int = 2):
        """Arrastre estrictamente causal (máx `limit` días) dentro de cada paciente."""
        return g[col].transform(lambda s: s.ffill(limit=limit))

    f = pd.DataFrame({"paciente": d["paciente"], "fecha": d["fecha"], "nuevo": d["nuevo"]})
    f["fecha_objetivo"] = manana("fecha")
    f["particion_tiempo"] = manana("particion_tiempo")
    f["particion_bloques"] = manana("particion_bloques")

    # --- Mañana (t+1): SOLO previsión meteorológica permitida ----------------------------
    sens_m = manana("sensacion_prevista")
    tmax_m = manana("tmax_prevista")
    media21_m = manana("tmax_media21")
    f["calor"] = np.maximum(0.0, sens_m - CONFORT_MAX) / 6.0
    f["calor_extremo"] = np.maximum(0.0, sens_m - 29.0) / 5.0
    f["frio"] = np.maximum(0.0, CONFORT_MIN - tmax_m) / 6.0
    f["subida"] = np.maximum(0.0, tmax_m - d["tmax"]) / 5.0
    f["bajada"] = np.maximum(0.0, d["tmax"] - tmax_m) / 5.0
    f["sobre_habitual"] = np.maximum(0.0, tmax_m - media21_m) / 5.0
    f["bajo_habitual"] = np.maximum(0.0, media21_m - tmax_m) / 5.0
    f["humedad"] = (manana("humedad") - 65.0) / 15.0
    f["laborable"] = manana("laborable")
    f["consejo_dado_manana"] = manana("consejo_dado").fillna(0.0)

    # Entorno conocido hasta hoy (t)
    f["cambio_presion_hoy"] = np.maximum(0.0, -(d["presion"] - ayer("presion"))) / 5.0
    f["horas_luz_baja"] = np.maximum(0.0, 11.5 - d["horas_luz"]) / 2.5
    f["calor_hoy_meteo"] = np.maximum(0.0, d["sensacion_max"] - CONFORT_MAX) / 6.0

    # --- Hoy (<= t): cuestionario, respuesta rápida y wearable ---------------------------
    sueno_raw = -(d["calidad_sueno"] - media_previa("calidad_sueno")) / 2.0
    sueno = sueno_raw.groupby(d["paciente"]).transform(lambda s: s.ffill(limit=1))
    f["sueno_malo"] = sueno
    f["sueno_3dias"] = sueno_raw.groupby(d["paciente"]).transform(lambda s: s.rolling(3, min_periods=1).mean())
    f["horas_sueno_def"] = np.maximum(0.0, 7.5 - d["horas_sueno"]) / 2.0  # solo si lleva wearable

    estres_ff = ffill_causal("estres", limit=2)
    f["estres"] = estres_ff - 1.0
    f["estres_3dias"] = g["estres"].transform(lambda s: s.rolling(3, min_periods=1).mean()) - 1.0

    f["fiebre"] = ffill_causal("fiebre", limit=1)
    f["fiebre_ayer"] = ayer("fiebre")

    # Fatiga con arrastre causal decaído en huecos (en vez de poner 0.0)
    fat_med = media_previa("fatiga")
    fat_dev_raw = (d["fatiga"] - fat_med) / 2.0
    fat_dev_lag1 = fat_dev_raw.groupby(d["paciente"]).shift(1) * 0.65
    fat_dev_lag2 = fat_dev_raw.groupby(d["paciente"]).shift(2) * 0.40
    f["fatiga_hoy"] = fat_dev_raw.fillna(fat_dev_lag1).fillna(fat_dev_lag2)
    f["fatiga_3dias"] = fat_dev_raw.groupby(d["paciente"]).transform(lambda s: s.rolling(3, min_periods=1).mean())
    f["fatiga_media_personal"] = (fat_med - 5.5) / 2.0

    # Pseudobrote hoy (100% presente en completa Y en rapida!)
    f["pseudobrote_hoy"] = d["pseudobrote"].fillna(ayer("pseudobrote") * 0.4)
    f["nivel_pseudo_hoy"] = d["nivel_pseudobrote"].fillna(d["pseudobrote"] * 1.3)
    f["pseudo_7dias"] = g["pseudobrote"].transform(lambda s: s.rolling(7, min_periods=1).mean())

    f["calor_vivido"] = ffill_causal("calor_vivido", limit=1)

    # Carga de actividad y sobreesfuerzo (hoy y ayer por efecto retardado)
    media28 = g["carga_actividad"].transform(lambda s: s.rolling(28, min_periods=7).mean().shift(1))
    media28 = media28.fillna(media_previa("carga_actividad")).clip(lower=1.0)
    media7 = g["carga_actividad"].transform(lambda s: s.rolling(7, min_periods=3).mean())
    exceso_raw = np.maximum(0.0, d["carga_actividad"] / media28 - 1.35)
    f["exceso"] = exceso_raw
    f["exceso_ayer"] = exceso_raw.groupby(d["paciente"]).shift(1)
    f["inactividad"] = np.maximum(0.0, 0.6 - media7 / media28)

    # Pulso en reposo elevado (wearable)
    pulso_med = media_previa("pulso_reposo")
    f["pulso_alto"] = (d["pulso_reposo"] - pulso_med) / 4.0

    # Hidratación y hábitos
    f["hidratacion_baja"] = (d["hidratacion"] == 0).where(d["hidratacion"].notna()).astype(float)
    hab = (
        d["alcohol"].fillna(0)
        + d["cafeina_tarde"].fillna(0)
        + d["cena_tardia"].fillna(0)
        + d["comida_saltada"].fillna(0)
    )
    f["habitos_riesgo"] = hab.where(d["respuesta"] == "completa")

    f["consejo_seguido"] = d["consejo_seguido"]

    # Separar respuesta rápida vs ninguna (clave!)
    f["resp_rapida"] = (d["respuesta"] == "rapida").astype(float)
    f["resp_ninguna"] = (d["respuesta"] == "ninguna").astype(float)

    # Interacciones clínicamente interpretables
    f["calor_x_exceso"] = f["calor"] * f["exceso"].fillna(0.0)
    f["calor_x_hidratacion"] = f["calor"] * f["hidratacion_baja"].fillna(0.0)
    f["calor_x_sueno"] = f["calor"] * np.maximum(0.0, f["sueno_malo"].fillna(0.0))

    # Estáticas del paciente (cruciales en cold-start)
    f["disc_moderada"] = (d["discapacidad"] == "moderada").astype(float)
    f["disc_grave"] = (d["discapacidad"] == "grave").astype(float)
    f["edad_norm"] = (d["edad"] - 42.0) / 12.0

    # Actualización de la mañana (t+1): sueño de esa noche
    f["sueno_anoche"] = -(manana("calidad_sueno") - media_previa("calidad_sueno")) / 2.0

    f[VARIABLES + ["sueno_anoche"]] = f[VARIABLES + ["sueno_anoche"]].fillna(0.0)

    # --- Objetivos de mañana (t+1) -------------------------------------------------------
    f["obs_alguno"] = manana("pseudobrote")
    f["obs_moderado_grave"] = (manana("nivel_pseudobrote") >= 2).where(manana("nivel_pseudobrote").notna()).astype(float)
    f["obs_fatiga"] = manana("fatiga")
    nivel_m = manana("nivel_real")
    f["real_alguno"] = (nivel_m >= 1).where(nivel_m.notna()).astype(float)
    f["real_moderado_grave"] = (nivel_m >= 2).where(nivel_m.notna()).astype(float)
    f["real_fatiga"] = manana("fatiga_real")
    f["fatiga_media"] = fat_med
    f["sin_respuesta_hoy"] = (d["respuesta"] != "completa").astype(float)

    return f.dropna(subset=["particion_tiempo"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Modelo jerárquico con Laplace + personalización online por paciente (<5 ms)
# --------------------------------------------------------------------------------------

class ModeloJerarquico:
    """
    Modelo jerárquico (efectos fijos comunes + efectos aleatorios por persona con Laplace).
    Soporta:
      - Entrenamiento conjunto sobre cohorte (`ajustar`).
      - Personalización online de UN solo paciente en <5 ms (`adaptar_paciente`) usando
        los pesos comunes y varianzas `tau2` como prior empírico bayesiano.
    """

    def __init__(self, variables: list[str], personales: list[str], familia: str, l2_beta: float = 2.0):
        self.variables = list(variables)
        self.personales = list(personales)
        self.familia = familia
        self.l2_beta = l2_beta

    def _matrices(self, f: pd.DataFrame):
        x = (f[self.variables].to_numpy(float) - self.media) / self.escala
        X = np.column_stack([np.ones(len(f)), x])
        indices = [0] + [1 + self.variables.index(v) for v in self.personales]
        return X, X[:, indices]

    def ajustar(self, f: pd.DataFrame, objetivo: str, vueltas: int = 7, personalizado: bool = True):
        f = f[f[objetivo].notna()]
        self.media = f[self.variables].mean().to_numpy()
        self.escala = f[self.variables].std().replace(0, 1).to_numpy()
        self.pacientes = {p: i for i, p in enumerate(f["paciente"].unique())}
        pid = f["paciente"].map(self.pacientes).to_numpy()
        y = f[objetivo].to_numpy(float)
        X, Z = self._matrices(f)
        n, k, kr = len(self.pacientes), X.shape[1], Z.shape[1]

        self.centro = float(y.mean()) if self.familia == "normal" else 0.0
        y = y - self.centro
        tau2 = np.full(kr, 0.25 if personalizado else 1e-8)
        sigma2 = float(y.var()) if self.familia == "normal" else 1.0
        theta = np.zeros(k + n * kr)

        def perdida(theta, tau2, sigma2):
            beta, B = theta[:k], theta[k:].reshape(n, kr)
            eta = X @ beta + np.einsum("ij,ij->i", Z, B[pid])
            if self.familia == "logistica":
                valor = np.sum(np.logaddexp(0, eta) - y * eta)
                resid = sigmoide(eta) - y
            else:
                valor = 0.5 * np.sum((y - eta) ** 2) / sigma2
                resid = (eta - y) / sigma2
            valor += 0.5 * np.sum(B**2 / tau2) + 0.5 * self.l2_beta * np.sum(beta[1:] ** 2)
            g_beta = X.T @ resid
            g_beta[1:] += self.l2_beta * beta[1:]
            g_B = np.column_stack([np.bincount(pid, weights=resid * Z[:, j], minlength=n) for j in range(kr)])
            g_B += B / tau2
            return valor, np.concatenate([g_beta, g_B.ravel()])

        for _ in range(vueltas if personalizado else 1):
            theta = minimize(
                perdida, theta, args=(tau2, sigma2), jac=True, method="L-BFGS-B",
                options={"maxiter": 400},
            ).x
            beta, B = theta[:k], theta[k:].reshape(n, kr)
            eta = X @ beta + np.einsum("ij,ij->i", Z, B[pid])
            if self.familia == "logistica":
                prob = sigmoide(eta)
                w = prob * (1.0 - prob)
            else:
                sigma2 = max(float(np.mean((y - eta) ** 2)), 1e-4)
                w = np.full(len(y), 1.0 / sigma2)

            H = np.empty((n, kr, kr))
            for a in range(kr):
                for b in range(a, kr):
                    H[:, a, b] = H[:, b, a] = np.bincount(pid, weights=w * Z[:, a] * Z[:, b], minlength=n)
            H[:, np.arange(kr), np.arange(kr)] += 1.0 / tau2
            covarianza = np.linalg.inv(H)
            if personalizado:
                tau2 = np.clip(
                    (B**2).mean(axis=0) + covarianza[:, np.arange(kr), np.arange(kr)].mean(axis=0),
                    1e-4,
                    4.0,
                )

        self.beta, self.B, self.tau2, self.sigma2, self.covarianza = beta, B, tau2, sigma2, covarianza
        return self

    def adaptar_paciente(self, df_paciente: pd.DataFrame, objetivo: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Personalización ONLINE para un solo paciente (nuevo o existente) en <5 ms!
        Mantiene fijos `beta` y `tau2` aprendidos de la población y calcula el MAP
        y la covarianza posterior (Laplace) de `B_i` solo con el historial de esa persona.
        """
        sub = df_paciente[df_paciente[objetivo].notna()]
        kr = 1 + len(self.personales)
        prior_cov = np.diag(self.tau2)
        if len(sub) == 0:
            return np.zeros(kr), prior_cov

        X, Z = self._matrices(sub)
        y = sub[objetivo].to_numpy(float) - self.centro
        base_eta = X @ self.beta
        inv_tau2 = 1.0 / self.tau2

        if self.familia == "normal":
            # Solución analítica exacta (cerrada) en <0.2 ms!
            H = (Z.T @ Z) / self.sigma2 + np.diag(inv_tau2)
            rhs = (Z.T @ (y - base_eta)) / self.sigma2
            b_i = np.linalg.solve(H, rhs)
            cov_i = np.linalg.inv(H)
            return b_i, cov_i

        # Logística: MAP convexo en ~1-2 ms
        def nll_i(b_i):
            eta = base_eta + Z @ b_i
            val = np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * np.sum((b_i**2) * inv_tau2)
            grad = Z.T @ (sigmoide(eta) - y) + b_i * inv_tau2
            return float(val), grad

        b_i = minimize(nll_i, np.zeros(kr), jac=True, method="L-BFGS-B").x
        p_i = sigmoide(base_eta + Z @ b_i)
        w_i = p_i * (1.0 - p_i)
        H = (Z.T * w_i) @ Z + np.diag(inv_tau2)
        cov_i = np.linalg.inv(H)
        return b_i, cov_i

    def registrar_paciente(self, paciente_id: str, b_i: np.ndarray, cov_i: np.ndarray) -> None:
        """Guarda/actualiza los pesos personalizados de un paciente en el modelo en memoria."""
        if paciente_id in self.pacientes:
            idx = self.pacientes[paciente_id]
            self.B[idx] = b_i
            self.covarianza[idx] = cov_i
        else:
            idx = len(self.pacientes)
            self.pacientes[paciente_id] = idx
            self.B = np.vstack([self.B, b_i[None, :]])
            self.covarianza = np.concatenate([self.covarianza, cov_i[None, :, :]], axis=0)

    def predecir(self, f: pd.DataFrame, overrides: dict[str, tuple[np.ndarray, np.ndarray]] | None = None):
        """Devuelve predicción puntual y banda de confianza del 80%."""
        X, Z = self._matrices(f)
        eta = X @ self.beta
        varianza = (Z**2) @ self.tau2

        if overrides:
            for pid_val, (b_i, cov_i) in overrides.items():
                mask = (f["paciente"] == pid_val).to_numpy()
                if mask.any():
                    eta[mask] += Z[mask] @ b_i
                    varianza[mask] = np.einsum("ij,jk,ik->i", Z[mask], cov_i, Z[mask])
        else:
            pid = f["paciente"].map(self.pacientes).fillna(-1).astype(int).to_numpy()
            conocido = pid >= 0
            eta[conocido] += np.einsum("ij,ij->i", Z[conocido], self.B[pid[conocido]])
            varianza[conocido] = np.einsum("ij,ijk,ik->i", Z[conocido], self.covarianza[pid[conocido]], Z[conocido])

        desv = 1.2816 * np.sqrt(np.maximum(varianza, 1e-8))
        if self.familia == "logistica":
            return sigmoide(eta), sigmoide(eta - desv), sigmoide(eta + desv)
        eta = eta + self.centro
        return eta, eta - desv, eta + desv

    def motivos(self, fila: pd.Series, cuantos: int = 3, b_override: np.ndarray | None = None) -> list[dict]:
        """Explicación aditiva exacta de los factores que más elevan el riesgo mañana."""
        x = (fila[self.variables].to_numpy(float) - self.media) / self.escala
        pesos = self.beta[1:].copy()
        if b_override is not None:
            for j, v in enumerate(self.personales):
                pesos[self.variables.index(v)] += b_override[1 + j]
        else:
            i = self.pacientes.get(fila["paciente"])
            if i is not None:
                for j, v in enumerate(self.personales):
                    pesos[self.variables.index(v)] += self.B[i, 1 + j]
        aporte = pesos * x
        orden = np.argsort(-aporte)[:cuantos]
        return [
            {"factor": NOMBRES.get(self.variables[j], self.variables[j]), "aporte": round(float(aporte[j]), 2)}
            for j in orden if aporte[j] > 0.05
        ]

    def sensibilidades(self) -> pd.DataFrame:
        tabla = {"paciente": list(self.pacientes)}
        for j, v in enumerate(self.personales):
            tabla[v] = self.beta[1 + self.variables.index(v)] + self.B[:, 1 + j]
        return pd.DataFrame(tabla)


# --------------------------------------------------------------------------------------
# Utilidades de evaluación
# --------------------------------------------------------------------------------------

def brier(real, prob) -> float:
    return float(np.mean((np.asarray(prob) - np.asarray(real)) ** 2))


def calibracion(real, prob, tramos=(0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0001)) -> pd.DataFrame:
    grupo = pd.cut(prob, list(tramos), right=False)
    t = pd.DataFrame({"real": real, "prob": prob}).groupby(grupo, observed=True)
    return pd.DataFrame({
        "dias": t.size(),
        "riesgo_predicho": t.prob.mean().round(3),
        "ocurrio": t.real.mean().round(3),
    })


def kmedias(x: np.ndarray, k: int, semilla: int = 0, vueltas: int = 60) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    mejor, mejor_coste = None, np.inf
    for _ in range(30):
        centros = x[rng.choice(len(x), k, replace=False)]
        for _ in range(vueltas):
            grupo = np.argmin(((x[:, None] - centros[None]) ** 2).sum(-1), axis=1)
            centros = np.array([x[grupo == j].mean(0) if (grupo == j).any() else centros[j] for j in range(k)])
        coste = ((x - centros[grupo]) ** 2).sum()
        if coste < mejor_coste:
            mejor, mejor_coste = grupo, coste
    return mejor


def evaluar_riesgo(f, entreno, prueba, objetivo, variables, personales, etiqueta):
    obs, real = f"obs_{objetivo}", f"real_{objetivo}"
    modelo = ModeloJerarquico(variables, personales, "logistica").ajustar(f[entreno], obs)
    general = ModeloJerarquico(variables, personales, "logistica").ajustar(f[entreno], obs, personalizado=False)

    p = f[prueba & f[real].notna()].copy()
    p["riesgo"], p["riesgo_min"], p["riesgo_max"] = modelo.predecir(p)
    p["general"] = general.predecir(p)[0]
    tasa = f[entreno].groupby("paciente")[obs].mean()
    p["frecuencia"] = p["paciente"].map(tasa).fillna(f.loc[entreno, obs].mean())
    hoy = "pseudobrote_hoy" if objetivo == "alguno" else None
    y = p[real].to_numpy()

    m = {
        "prueba": etiqueta,
        "dias_de_prueba": int(len(p)),
        "frecuencia_real": round(float(y.mean()), 4),
        "brier_modelo": round(brier(y, p["riesgo"]), 5),
        "brier_modelo_general": round(brier(y, p["general"]), 5),
        "brier_frecuencia_personal": round(brier(y, p["frecuencia"]), 5),
        "auc_modelo": round(roc_auc_score(y, p["riesgo"]), 3),
        "auc_modelo_general": round(roc_auc_score(y, p["general"]), 3),
        "auc_frecuencia_personal": round(roc_auc_score(y, p["frecuencia"]), 3),
    }
    if hoy:
        m["brier_manana_como_hoy"] = round(brier(y, p[hoy]), 5)
        m["auc_manana_como_hoy"] = round(roc_auc_score(y, p[hoy]), 3)
    m["mejora_sobre_frecuencia_personal"] = round(1.0 - m["brier_modelo"] / m["brier_frecuencia_personal"], 3)
    m["mejora_sobre_modelo_general"] = round(1.0 - m["brier_modelo"] / m["brier_modelo_general"], 3)
    return m, modelo, p


def curva_personalizacion(
    modelo_p: ModeloJerarquico,
    modelo_f: ModeloJerarquico,
    f_nuevos: pd.DataFrame,
    horizontes=(0, 7, 14, 30, 60, 90, 180, 365),
) -> list[dict]:
    """
    Estudio clave para la presentación (sección 11 de docs/diseno.md):
    Sobre los 58 usuarios NUEVOS (nunca vistos en entrenamiento), mide cómo mejoran
    las predicciones en el 2.º año a medida que el paciente acumula 0, 7, 14, 30, 60,
    90, 180 y 365 días de historial en el 1.er año!
    """
    train_n = f_nuevos[f_nuevos["particion_tiempo"] == "entreno"].copy()
    test_n = f_nuevos[(f_nuevos["particion_tiempo"] == "prueba") & f_nuevos["real_alguno"].notna()].copy()
    y_p = test_n["real_alguno"].to_numpy()
    y_f = test_n["real_fatiga"].to_numpy()

    resultados_curva = []
    for h in horizontes:
        ov_p, ov_f = {}, {}
        if h > 0:
            for pid, g in train_n.groupby("paciente", sort=False):
                # Últimos h días antes del inicio del año de prueba (o primeros h días del año 1)
                sub = g.iloc[:h]
                ov_p[pid] = modelo_p.adaptar_paciente(sub, "obs_alguno")
                ov_f[pid] = modelo_f.adaptar_paciente(sub, "obs_fatiga")

        prob, pmin, pmax = modelo_p.predecir(test_n, overrides=ov_p if h > 0 else None)
        fat, _, _ = modelo_f.predecir(test_n, overrides=ov_f if h > 0 else None)
        fat = np.clip(fat, 0.0, 10.0)

        resultados_curva.append({
            "dias_historial": h,
            "brier_pseudobrote": round(brier(y_p, prob), 5),
            "auc_pseudobrote": round(roc_auc_score(y_p, prob), 3),
            "margen_medio": round(float((pmax - pmin).mean()), 3),
            "mae_fatiga": round(float(np.abs(fat - y_f).mean()), 3),
        })
    return resultados_curva


def main() -> None:
    t0 = time.time()
    RESULTADOS.mkdir(exist_ok=True)
    f = preparar()
    conocido = f["nuevo"] == 0
    entreno = conocido & (f["particion_tiempo"] == "entreno")
    prueba = conocido & (f["particion_tiempo"] == "prueba")

    metricas: dict = {
        "filas": int(len(f)),
        "pacientes_entreno": int(f[entreno].paciente.nunique()),
        "n_variables": len(VARIABLES),
    }

    # 1. Pseudobrote (aviso de la noche)
    m, modelo_p, pred = evaluar_riesgo(f, entreno, prueba, "alguno", VARIABLES, PERSONALES, "segundo año")
    metricas["pseudobrote"] = m
    cal = calibracion(pred["real_alguno"], pred["riesgo"])
    metricas["pseudobrote"]["calibracion"] = json.loads(
        cal.reset_index(names="tramo").astype({"tramo": str}).to_json(orient="records")
    )
    print("== Pseudobrote (mejorado), aviso de la noche")
    print(json.dumps({k: v for k, v in m.items() if k != "calibracion"}, indent=1, ensure_ascii=False))
    print(cal)

    # 2. Actualización de la mañana (con sueño de esa noche)
    m2, _, _ = evaluar_riesgo(
        f, entreno, prueba, "alguno",
        VARIABLES + ["sueno_anoche"], PERSONALES + ["sueno_anoche"],
        "segundo año, con el sueño de esa noche",
    )
    metricas["pseudobrote_manana"] = m2
    print(f"\n== Con sueño de la mañana: Brier {m2['brier_modelo']}  AUC {m2['auc_modelo']}")

    # 3. Moderado o grave
    m3, modelo_mg, pred_mg = evaluar_riesgo(
        f, entreno, prueba, "moderado_grave", VARIABLES, PERSONALES, "segundo año"
    )
    metricas["moderado_grave"] = m3
    print(f"\n== Moderado/grave: Brier {m3['brier_modelo']}  AUC {m3['auc_modelo']}")

    # 4. Partición por semanas (comprobación secundaria)
    eb, pb = conocido & (f["particion_bloques"] == "entreno"), conocido & (f["particion_bloques"] == "prueba")
    m4, _, _ = evaluar_riesgo(f, eb, pb, "alguno", VARIABLES, PERSONALES, "última semana de cada mes")
    metricas["pseudobrote_por_semanas"] = m4
    print(f"\n== Partición por semanas: Brier {m4['brier_modelo']}  AUC {m4['auc_modelo']}")

    # 5. Fatiga (0-10)
    modelo_f = ModeloJerarquico(VARIABLES, PERSONALES, "normal").ajustar(f[entreno], "obs_fatiga")
    pf = f[prueba & f["real_fatiga"].notna()].copy()
    pf["prevista"], pf["prevista_min"], pf["prevista_max"] = modelo_f.predecir(pf)
    pf["prevista"] = pf["prevista"].clip(0.0, 10.0)
    media_persona = pf["paciente"].map(f[entreno].groupby("paciente").obs_fatiga.mean())
    hoy_f = (pf["fatiga_hoy"] * 2.0 + pf["fatiga_media"]).where(pf["sin_respuesta_hoy"] == 0, media_persona)
    metricas["fatiga"] = {
        "error_medio_modelo": round(float((pf.prevista - pf.real_fatiga).abs().mean()), 3),
        "error_medio_manana_como_hoy": round(float((hoy_f - pf.real_fatiga).abs().mean()), 3),
        "error_medio_media_personal": round(float((media_persona - pf.real_fatiga).abs().mean()), 3),
    }
    print("\n== Fatiga (MAE 0-10):", metricas["fatiga"])

    # 6. Usuarios nuevos (cold-start puro + curva de personalización por días!)
    f_nuevos = f[f["nuevo"] == 1].copy()
    nuevos = f_nuevos[f_nuevos["real_alguno"].notna()].copy()
    nuevos["riesgo"], nuevos["riesgo_min"], nuevos["riesgo_max"] = modelo_p.predecir(nuevos)
    nuevos["fatiga_prevista"] = np.clip(modelo_f.predecir(nuevos)[0], 0.0, 10.0)
    nuevos["riesgo_mg"] = modelo_mg.predecir(nuevos)[0]
    y_n = nuevos["real_alguno"].to_numpy()
    metricas["usuarios_nuevos"] = {
        "pacientes": int(nuevos.paciente.nunique()),
        "brier_modelo": round(brier(y_n, nuevos["riesgo"]), 5),
        "brier_frecuencia_global": round(brier(y_n, np.full(len(y_n), f.loc[entreno, "obs_alguno"].mean())), 5),
        "auc_modelo": round(roc_auc_score(y_n, nuevos["riesgo"]), 3),
        "mae_fatiga": round(float((nuevos["fatiga_prevista"] - nuevos["real_fatiga"]).abs().mean()), 3),
        "margen_medio": round(float((nuevos.riesgo_max - nuevos.riesgo_min).mean()), 3),
        "margen_medio_conocidos": round(float((pred.riesgo_max - pred.riesgo_min).mean()), 3),
    }
    print("\n== Usuarios nuevos (cold-start):", metricas["usuarios_nuevos"])

    # Curva de personalización (cuántos días hacen falta para superar al modelo general!)
    curva = curva_personalizacion(modelo_p, modelo_f, f_nuevos)
    metricas["curva_personalizacion_dias"] = curva
    print("\n== Curva de personalización (58 usuarios nuevos, evaluados en 2.º año):")
    for row_c in curva:
        print(
            f"   {row_c['dias_historial']:3d} días -> "
            f"Brier={row_c['brier_pseudobrote']:.5f}  AUC={row_c['auc_pseudobrote']:.3f}  "
            f"Margen={row_c['margen_medio']:.3f}  MAE_fatiga={row_c['mae_fatiga']:.3f}"
        )

    # 7. Fusión multitarea de sensibilidades (pseudobrote + fatiga continua -> 10x más señal!)
    verdad = pd.read_csv(DATOS / "verdad_pacientes.csv")
    sp = modelo_p.sensibilidades().set_index("paciente")
    sf = modelo_f.sensibilidades().set_index("paciente")

    def _z(series: pd.Series) -> pd.Series:
        return (series - series.mean()) / (series.std() + 1e-8)

    # Combinamos las sensibilidades z-normalizadas de pseudobrote y fatiga (+ exceso_ayer para esfuerzo!)
    sf_esfuerzo = _z(sf["exceso"]) + 0.6 * _z(sf["exceso_ayer"])
    sp_esfuerzo = _z(sp["exceso"]) + 0.6 * _z(sp["exceso_ayer"])

    sens_fusion = pd.DataFrame({
        "paciente": sp.index,
        "calor": 0.55 * _z(sp["calor"]) + 0.45 * _z(sf["calor"]),
        "frio": 0.35 * _z(sp["frio"]) + 0.65 * _z(sf["frio"]),
        "sueno": 0.35 * _z(sp["sueno_malo"]) + 0.65 * _z(sf["sueno_malo"]),
        "estres": 0.35 * _z(sp["estres"]) + 0.65 * _z(sf["estres"]),
        "esfuerzo": 0.35 * _z(sp_esfuerzo) + 0.65 * _z(sf_esfuerzo),
    }).reset_index(drop=True)

    s_eval = sens_fusion.merge(verdad, on="paciente")
    pares = {
        "calor": "s_calor",
        "frio": "s_frio",
        "sueno": "s_sueno",
        "estres": "s_estres",
        "esfuerzo": "s_esfuerzo",
    }
    metricas["recuperacion"] = {
        v: round(float(s_eval[v].corr(s_eval[real], method="spearman")), 2)
        for v, real in pares.items()
    }
    print("\n== Recuperación de sensibilidades (multitarea pseudobrote + fatiga):", metricas["recuperacion"])

    # Perfiles por k-medias sobre las sensibilidades fusionadas
    x_clust = s_eval[list(pares)].to_numpy()
    x_clust = (x_clust - x_clust.mean(0)) / x_clust.std(0)
    s_eval["grupo"] = kmedias(x_clust, 4)
    cruce = pd.crosstab(s_eval["grupo"], s_eval["perfil"])
    metricas["perfiles_acierto"] = round(float(cruce.max(axis=1).sum() / len(s_eval)), 2)
    print("\n== Grupos encontrados frente a perfiles reales:")
    print(cruce)
    print(f"Pacientes bien agrupados: {metricas['perfiles_acierto']:.0%}")

    metricas["tiempo_entrenamiento_seg"] = round(time.time() - t0, 1)

    # 8. Guardar todos los entregables pedidos en docs/dataset.md + bundle para la app!
    (RESULTADOS / "metricas_mejorado.json").write_text(
        json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    sens_fusion.round(3).to_csv(RESULTADOS / "sensibilidades_mejorado.csv", index=False)

    # predicciones.csv (parte de prueba + usuarios nuevos)
    pred_out_conocidos = pd.DataFrame({
        "paciente": pred["paciente"].values,
        "fecha": pred["fecha_objetivo"].dt.strftime("%Y-%m-%d").values,
        "riesgo_pseudobrote": pred["riesgo"].round(4).values,
        "fatiga_prevista": pf["prevista"].round(2).values,
        "riesgo_moderado_grave": pred_mg["riesgo"].round(4).values,
    })
    pred_out_nuevos = pd.DataFrame({
        "paciente": nuevos["paciente"].values,
        "fecha": nuevos["fecha_objetivo"].dt.strftime("%Y-%m-%d").values,
        "riesgo_pseudobrote": nuevos["riesgo"].round(4).values,
        "fatiga_prevista": nuevos["fatiga_prevista"].round(2).values,
        "riesgo_moderado_grave": nuevos["riesgo_mg"].round(4).values,
    })
    pd.concat([pred_out_conocidos, pred_out_nuevos], ignore_index=True).to_csv(
        RESULTADOS / "predicciones.csv", index=False
    )

    # Bundle ligero listo para producción / app (incluye los 3 modelos entrenados)
    bundle = {
        "modelo_pseudobrote": modelo_p,
        "modelo_moderado_grave": modelo_mg,
        "modelo_fatiga": modelo_f,
        "variables": VARIABLES,
        "personales": PERSONALES,
        "nombres": NOMBRES,
    }
    joblib.dump(bundle, RESULTADOS / "modelo_base.joblib", compress=3)
    print(f"\nTiempo total: {metricas['tiempo_entrenamiento_seg']}s")
    print(f"Guardados: metricas_mejorado.json, sensibilidades_mejorado.csv, predicciones.csv, modelo_base.joblib")


if __name__ == "__main__":
    main()
