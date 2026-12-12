"""Modelo jerárquico: predice para mañana el riesgo de pseudobrote y la fatiga.

Cada persona tiene sus propios pesos (sensibilidades), que se suponen variaciones de unos
pesos comunes a todos. Se ajusta por máxima verosimilitud penalizada; la variación entre
personas y el margen de cada predicción salen de una aproximación de Laplace.

Solo usa numpy, pandas y scipy, para que funcione en cualquier equipo.

Uso:  python src/modelo.py
Deja las métricas, las gráficas y un ejemplo para la demo en resultados/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from comprobar_datos import roc_auc_score

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data" / "generado"
RESULTADOS = RAIZ / "resultados"

CONFORT_MIN, CONFORT_MAX = 18.0, 24.0

# Variables del modelo. Las de "mañana" vienen de la previsión; las de "hoy", del
# cuestionario de la noche y del wearable.
ENTORNO = ["calor", "frio", "subida", "bajada", "sobre_habitual", "bajo_habitual", "humedad", "laborable"]
PERSONA = ["sueno_malo", "sueno_3dias", "estres", "fiebre", "fatiga_hoy", "pseudobrote_hoy",
           "calor_vivido", "exceso", "inactividad", "consejo_seguido", "sin_respuesta"]
VARIABLES = ENTORNO + PERSONA
# Las que tienen un peso distinto para cada persona
PERSONALES = ["calor", "frio", "subida", "sueno_malo", "estres", "exceso", "fatiga_hoy", "calor_vivido"]

NOMBRES = {
    "calor": "calor previsto", "frio": "frío previsto", "subida": "subida brusca de temperatura",
    "bajada": "bajada brusca de temperatura", "sobre_habitual": "más calor del habitual estas semanas",
    "bajo_habitual": "más frío del habitual estas semanas", "humedad": "humedad",
    "laborable": "día laborable", "sueno_malo": "has dormido mal", "sueno_3dias": "sueño acumulado",
    "estres": "estrés", "fiebre": "fiebre o infección", "fatiga_hoy": "fatiga de hoy",
    "pseudobrote_hoy": "pseudobrote hoy", "calor_vivido": "calor que has pasado hoy",
    "exceso": "esfuerzo por encima de lo habitual", "inactividad": "varios días de poca actividad",
    "consejo_seguido": "seguiste los consejos", "sin_respuesta": "sin cuestionario",
    "sueno_anoche": "has dormido mal esta noche",
}


def sigmoide(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


# --------------------------------------------------------------------------------------
# De la tabla diaria a las variables del modelo
# --------------------------------------------------------------------------------------

def preparar() -> pd.DataFrame:
    """Una fila por persona y día: lo que se sabe esta noche y lo que pasa mañana."""
    d = pd.read_csv(DATOS / "diario.csv.gz", parse_dates=["fecha"])
    v = pd.read_csv(DATOS / "verdad_diaria.csv.gz", parse_dates=["fecha"])
    pac = pd.read_csv(DATOS / "pacientes.csv")
    d = d.merge(v[["paciente", "fecha", "nivel_real", "fatiga_real"]], on=["paciente", "fecha"])
    d = d.merge(pac[["paciente", "nuevo"]], on="paciente").sort_values(["paciente", "fecha"]).reset_index(drop=True)
    g = d.groupby("paciente", sort=False)

    def manana(col):
        return g[col].shift(-1)

    def media_previa(col):
        """Media de la propia persona hasta ayer; el primer día, la media de todos."""
        return g[col].transform(lambda s: s.expanding().mean().shift(1)).fillna(d[col].mean())

    f = pd.DataFrame({"paciente": d["paciente"], "fecha": d["fecha"], "nuevo": d["nuevo"]})
    f["particion_tiempo"] = manana("particion_tiempo")
    f["particion_bloques"] = manana("particion_bloques")

    # --- Mañana: previsión del tiempo -----------------------------------------------------
    sens_m, tmax_m, media21_m = manana("sensacion_prevista"), manana("tmax_prevista"), manana("tmax_media21")
    f["calor"] = np.maximum(0, sens_m - CONFORT_MAX) / 6
    f["frio"] = np.maximum(0, CONFORT_MIN - tmax_m) / 6
    f["subida"] = np.maximum(0, tmax_m - d["tmax"]) / 5
    f["bajada"] = np.maximum(0, d["tmax"] - tmax_m) / 5
    f["sobre_habitual"] = np.maximum(0, tmax_m - media21_m) / 5
    f["bajo_habitual"] = np.maximum(0, media21_m - tmax_m) / 5
    f["humedad"] = (manana("humedad") - 65) / 15
    f["laborable"] = manana("laborable")

    # --- Hoy: cuestionario y wearable -------------------------------------------------------
    sueno = -(d["calidad_sueno"] - media_previa("calidad_sueno")) / 2  # positivo = peor que su media
    f["sueno_malo"] = sueno
    f["sueno_3dias"] = sueno.groupby(d["paciente"]).transform(lambda s: s.rolling(3, min_periods=1).mean())
    f["estres"] = d["estres"] - 1
    f["fiebre"] = d["fiebre"]
    f["fatiga_hoy"] = (d["fatiga"] - media_previa("fatiga")) / 2
    f["pseudobrote_hoy"] = d["pseudobrote"]
    f["calor_vivido"] = d["calor_vivido"]
    media28 = g["carga_actividad"].transform(lambda s: s.rolling(28, min_periods=7).mean().shift(1))
    media28 = media28.fillna(media_previa("carga_actividad")).clip(lower=1)
    media7 = g["carga_actividad"].transform(lambda s: s.rolling(7, min_periods=3).mean())
    f["exceso"] = np.maximum(0, d["carga_actividad"] / media28 - 1.5)
    f["inactividad"] = np.maximum(0, 0.6 - media7 / media28)
    f["consejo_seguido"] = d["consejo_seguido"]
    f["sin_respuesta"] = (d["respuesta"] != "completa").astype(float)
    # Actualización de la mañana: ya se sabe cómo ha dormido
    f["sueno_anoche"] = -(manana("calidad_sueno") - media_previa("calidad_sueno")) / 2

    f[VARIABLES + ["sueno_anoche"]] = f[VARIABLES + ["sueno_anoche"]].fillna(0.0)

    # --- Lo que pasa mañana -------------------------------------------------------------------
    f["obs_alguno"] = manana("pseudobrote")  # lo que la app llega a saber
    f["obs_moderado_grave"] = (manana("nivel_pseudobrote") >= 2).where(manana("nivel_pseudobrote").notna()).astype(float)
    f["obs_fatiga"] = manana("fatiga")
    nivel_m = manana("nivel_real")
    f["real_alguno"] = (nivel_m >= 1).where(nivel_m.notna()).astype(float)  # lo que pasó de verdad
    f["real_moderado_grave"] = (nivel_m >= 2).where(nivel_m.notna()).astype(float)
    f["real_fatiga"] = manana("fatiga_real")
    f["fatiga_media"] = media_previa("fatiga")
    return f.dropna(subset=["particion_tiempo"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Ajuste
# --------------------------------------------------------------------------------------

class Modelo:
    """Pesos comunes más pesos por persona, encogidos hacia los comunes."""

    def __init__(self, variables: list[str], personales: list[str], familia: str):
        self.variables, self.personales, self.familia = variables, personales, familia

    def _matrices(self, f: pd.DataFrame):
        x = (f[self.variables].to_numpy(float) - self.media) / self.escala
        X = np.column_stack([np.ones(len(f)), x])
        indices = [0] + [1 + self.variables.index(v) for v in self.personales]
        return X, X[:, indices]

    def ajustar(self, f: pd.DataFrame, objetivo: str, vueltas: int = 6, personalizado: bool = True):
        f = f[f[objetivo].notna()]
        self.media = f[self.variables].mean().to_numpy()
        self.escala = f[self.variables].std().replace(0, 1).to_numpy()
        self.pacientes = {p: i for i, p in enumerate(f["paciente"].unique())}
        pid = f["paciente"].map(self.pacientes).to_numpy()
        y = f[objetivo].to_numpy(float)
        X, Z = self._matrices(f)
        n, k, kr = len(self.pacientes), X.shape[1], Z.shape[1]

        self.centro = y.mean() if self.familia == "normal" else 0.0
        y = y - self.centro
        tau2 = np.full(kr, 0.25 if personalizado else 1e-8)
        sigma2 = y.var() if self.familia == "normal" else 1.0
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
            valor += 0.5 * np.sum(B**2 / tau2) + 0.5 * np.sum(beta[1:] ** 2)
            g_beta = X.T @ resid
            g_beta[1:] += beta[1:]
            g_B = np.column_stack([np.bincount(pid, weights=resid * Z[:, j], minlength=n) for j in range(kr)])
            g_B += B / tau2
            return valor, np.concatenate([g_beta, g_B.ravel()])

        for _ in range(vueltas if personalizado else 1):
            theta = minimize(perdida, theta, args=(tau2, sigma2), jac=True, method="L-BFGS-B",
                             options={"maxiter": 400}).x
            beta, B = theta[:k], theta[k:].reshape(n, kr)
            eta = X @ beta + np.einsum("ij,ij->i", Z, B[pid])
            if self.familia == "logistica":
                prob = sigmoide(eta)
                w = prob * (1 - prob)
            else:
                sigma2 = float(np.mean((y - eta) ** 2))
                w = np.full(len(y), 1 / sigma2)
            # Cuánto se sabe de los pesos de cada persona (aproximación de Laplace)
            H = np.empty((n, kr, kr))
            for a in range(kr):
                for b in range(a, kr):
                    H[:, a, b] = H[:, b, a] = np.bincount(pid, weights=w * Z[:, a] * Z[:, b], minlength=n)
            H[:, np.arange(kr), np.arange(kr)] += 1 / tau2
            covarianza = np.linalg.inv(H)
            if personalizado:
                tau2 = (B**2).mean(axis=0) + covarianza[:, np.arange(kr), np.arange(kr)].mean(axis=0)

        self.beta, self.B, self.tau2, self.sigma2, self.covarianza = beta, B, tau2, sigma2, covarianza
        return self

    def predecir(self, f: pd.DataFrame):
        """Devuelve la predicción y su margen (80 %). Un paciente desconocido usa los pesos comunes."""
        X, Z = self._matrices(f)
        pid = f["paciente"].map(self.pacientes).fillna(-1).astype(int).to_numpy()
        conocido = pid >= 0
        eta = X @ self.beta
        varianza = (Z**2) @ self.tau2  # sin datos propios: la variación entre personas
        eta[conocido] += np.einsum("ij,ij->i", Z[conocido], self.B[pid[conocido]])
        varianza[conocido] = np.einsum("ij,ijk,ik->i", Z[conocido], self.covarianza[pid[conocido]], Z[conocido])
        desv = 1.2816 * np.sqrt(varianza)
        if self.familia == "logistica":
            return sigmoide(eta), sigmoide(eta - desv), sigmoide(eta + desv)
        eta = eta + self.centro
        return eta, eta - desv, eta + desv

    def motivos(self, fila: pd.Series, cuantos: int = 3) -> list[dict]:
        """Los factores que más suben el riesgo de ese día respecto a un día normal de esa persona."""
        x = (fila[self.variables].to_numpy(float) - self.media) / self.escala
        pesos = self.beta[1:].copy()
        i = self.pacientes.get(fila["paciente"])
        if i is not None:
            for j, v in enumerate(self.personales):
                pesos[self.variables.index(v)] += self.B[i, 1 + j]
        aporte = pesos * x
        orden = np.argsort(-aporte)[:cuantos]
        return [{"factor": NOMBRES[self.variables[j]], "aporte": round(float(aporte[j]), 2)}
                for j in orden if aporte[j] > 0.05]

    def sensibilidades(self) -> pd.DataFrame:
        """El peso de cada factor para cada persona (común + propio)."""
        tabla = {"paciente": list(self.pacientes)}
        for j, v in enumerate(self.personales):
            tabla[v] = self.beta[1 + self.variables.index(v)] + self.B[:, 1 + j]
        return pd.DataFrame(tabla)


# --------------------------------------------------------------------------------------
# Medidas
# --------------------------------------------------------------------------------------

def brier(real, prob) -> float:
    return float(np.mean((np.asarray(prob) - np.asarray(real)) ** 2))


def calibracion(real, prob, tramos=(0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0001)) -> pd.DataFrame:
    grupo = pd.cut(prob, list(tramos), right=False)
    t = pd.DataFrame({"real": real, "prob": prob}).groupby(grupo, observed=True)
    return pd.DataFrame({"dias": t.size(), "riesgo_predicho": t.prob.mean().round(3), "ocurrio": t.real.mean().round(3)})


def kmedias(x: np.ndarray, k: int, semilla: int = 0, vueltas: int = 50) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    mejor, mejor_coste = None, np.inf
    for _ in range(20):
        centros = x[rng.choice(len(x), k, replace=False)]
        for _ in range(vueltas):
            grupo = np.argmin(((x[:, None] - centros[None]) ** 2).sum(-1), axis=1)
            centros = np.array([x[grupo == j].mean(0) if (grupo == j).any() else centros[j] for j in range(k)])
        coste = ((x - centros[grupo]) ** 2).sum()
        if coste < mejor_coste:
            mejor, mejor_coste = grupo, coste
    return mejor


def evaluar_riesgo(f, entreno, prueba, objetivo, variables, personales, etiqueta) -> tuple[dict, Modelo, pd.DataFrame]:
    obs, real = f"obs_{objetivo}", f"real_{objetivo}"
    modelo = Modelo(variables, personales, "logistica").ajustar(f[entreno], obs)
    general = Modelo(variables, personales, "logistica").ajustar(f[entreno], obs, personalizado=False)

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
    m["mejora_sobre_frecuencia_personal"] = round(1 - m["brier_modelo"] / m["brier_frecuencia_personal"], 3)
    m["mejora_sobre_modelo_general"] = round(1 - m["brier_modelo"] / m["brier_modelo_general"], 3)
    return m, modelo, p


def main() -> None:
    RESULTADOS.mkdir(exist_ok=True)
    f = preparar()
    conocido = f["nuevo"] == 0
    entreno = conocido & (f["particion_tiempo"] == "entreno")
    prueba = conocido & (f["particion_tiempo"] == "prueba")
    metricas: dict = {"filas": int(len(f)), "pacientes_entreno": int(f[entreno].paciente.nunique())}

    # --- Pseudobrote: aviso de la noche ------------------------------------------------------
    m, modelo, pred = evaluar_riesgo(f, entreno, prueba, "alguno", VARIABLES, PERSONALES, "segundo año")
    metricas["pseudobrote"] = m
    cal = calibracion(pred["real_alguno"], pred["riesgo"])
    metricas["pseudobrote"]["calibracion"] = json.loads(cal.reset_index(names="tramo").astype({"tramo": str}).to_json(orient="records"))
    print("== Pseudobrote (cualquier nivel), aviso de la noche")
    print(json.dumps({k: v for k, v in m.items() if k != "calibracion"}, indent=1, ensure_ascii=False))
    print(cal)

    # --- Actualización de la mañana: ya se sabe el sueño ----------------------------------------
    m2, _, _ = evaluar_riesgo(f, entreno, prueba, "alguno", VARIABLES + ["sueno_anoche"],
                              PERSONALES + ["sueno_anoche"], "segundo año, con el sueño de esa noche")
    metricas["pseudobrote_manana"] = m2
    print(f"\n== Con la actualización de la mañana: Brier {m2['brier_modelo']}  AUC {m2['auc_modelo']}")

    # --- Moderado o grave ----------------------------------------------------------------------
    m3, _, _ = evaluar_riesgo(f, entreno, prueba, "moderado_grave", VARIABLES, PERSONALES, "segundo año")
    metricas["moderado_grave"] = m3
    print(f"\n== Moderado o grave: Brier {m3['brier_modelo']} (frecuencia personal {m3['brier_frecuencia_personal']})  AUC {m3['auc_modelo']}")

    # --- La partición por semanas: 3 semanas de cada mes para entrenar, el resto para probar ------
    eb, pb = conocido & (f["particion_bloques"] == "entreno"), conocido & (f["particion_bloques"] == "prueba")
    m4, _, _ = evaluar_riesgo(f, eb, pb, "alguno", VARIABLES, PERSONALES, "última semana de cada mes")
    metricas["pseudobrote_por_semanas"] = m4
    print(f"\n== Partición por semanas: Brier {m4['brier_modelo']} (frecuencia personal {m4['brier_frecuencia_personal']})  AUC {m4['auc_modelo']}")

    # --- Usuarios nuevos: nunca vistos, solo pesos comunes -----------------------------------------
    nuevos = f[(f["nuevo"] == 1) & f["real_alguno"].notna()].copy()
    nuevos["riesgo"], nuevos["riesgo_min"], nuevos["riesgo_max"] = modelo.predecir(nuevos)
    y = nuevos["real_alguno"].to_numpy()
    metricas["usuarios_nuevos"] = {
        "pacientes": int(nuevos.paciente.nunique()),
        "brier_modelo": round(brier(y, nuevos["riesgo"]), 5),
        "brier_frecuencia_global": round(brier(y, np.full(len(y), f.loc[entreno, "obs_alguno"].mean())), 5),
        "auc_modelo": round(roc_auc_score(y, nuevos["riesgo"]), 3),
        "margen_medio": round(float((nuevos.riesgo_max - nuevos.riesgo_min).mean()), 3),
        "margen_medio_conocidos": round(float((pred.riesgo_max - pred.riesgo_min).mean()), 3),
    }
    print("\n== Usuarios nuevos:", metricas["usuarios_nuevos"])

    # --- Fatiga -----------------------------------------------------------------------------------
    mf = Modelo(VARIABLES, PERSONALES, "normal").ajustar(f[entreno], "obs_fatiga")
    pf = f[prueba & f["real_fatiga"].notna()].copy()
    pf["prevista"], pf["prevista_min"], pf["prevista_max"] = mf.predecir(pf)
    pf["prevista"] = pf["prevista"].clip(0, 10)
    media_persona = pf["paciente"].map(f[entreno].groupby("paciente").obs_fatiga.mean())
    hoy = (pf["fatiga_hoy"] * 2 + pf["fatiga_media"]).where(pf["sin_respuesta"] == 0, media_persona)
    metricas["fatiga"] = {
        "error_medio_modelo": round(float((pf.prevista - pf.real_fatiga).abs().mean()), 3),
        "error_medio_manana_como_hoy": round(float((hoy - pf.real_fatiga).abs().mean()), 3),
        "error_medio_media_personal": round(float((media_persona - pf.real_fatiga).abs().mean()), 3),
    }
    print("\n== Fatiga (error medio en puntos de 0 a 10):", metricas["fatiga"])

    # --- ¿Recupera las sensibilidades escondidas? ---------------------------------------------------
    verdad = pd.read_csv(DATOS / "verdad_pacientes.csv")
    s = modelo.sensibilidades().merge(verdad, on="paciente")
    pares = {"calor": "s_calor", "frio": "s_frio", "sueno_malo": "s_sueno", "estres": "s_estres", "exceso": "s_esfuerzo"}
    metricas["recuperacion"] = {v: round(float(s[v].corr(s[real], method="spearman")), 2) for v, real in pares.items()}
    print("\n== Parecido entre la sensibilidad estimada y la real (1 = idéntico):", metricas["recuperacion"])

    # --- Perfiles ------------------------------------------------------------------------------------
    x = s[list(pares)].to_numpy()
    x = (x - x.mean(0)) / x.std(0)
    s["grupo"] = kmedias(x, 4)
    cruce = pd.crosstab(s["grupo"], s["perfil"])
    metricas["perfiles_acierto"] = round(float(cruce.max(axis=1).sum() / len(s)), 2)
    print("\n== Grupos encontrados frente a perfiles reales")
    print(cruce)
    print(f"pacientes bien agrupados: {metricas['perfiles_acierto']:.0%}")

    # --- Guardar -------------------------------------------------------------------------------------
    (RESULTADOS / "metricas.json").write_text(json.dumps(metricas, indent=1, ensure_ascii=False), encoding="utf-8")
    s.drop(columns=[c for c in verdad.columns if c not in ("paciente", "perfil")]).round(3).to_csv(
        RESULTADOS / "sensibilidades.csv", index=False)

    # Un ejemplo para la demo: el día de más riesgo de un paciente sensible al calor
    candidatos = pred[pred.paciente.isin(s[s.perfil == "calor"].paciente)]
    fila = candidatos.loc[candidatos.riesgo.idxmax()]
    fila_f = pf[(pf.paciente == fila.paciente) & (pf.fecha == fila.fecha)]
    ejemplo = {
        "paciente": fila.paciente,
        "prediccion_para": str((fila.fecha + pd.Timedelta(days=1)).date()),
        "riesgo_pseudobrote": int(round(fila.riesgo * 100)),
        "margen": [int(round(fila.riesgo_min * 100)), int(round(fila.riesgo_max * 100))],
        "motivos": modelo.motivos(fila),
        "fatiga_prevista": None if fila_f.empty else round(float(fila_f.prevista.iloc[0]), 1),
        "lo_que_paso": {"pseudobrote": bool(fila.real_alguno)},
    }
    (RESULTADOS / "ejemplo_prediccion.json").write_text(json.dumps(ejemplo, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n== Ejemplo para la demo")
    print(json.dumps(ejemplo, indent=1, ensure_ascii=False))

    graficas(cal, s, metricas)


def graficas(cal: pd.DataFrame, s: pd.DataFrame, metricas: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = ejes[0]
    ax.plot([0, 100], [0, 100], color="#999999", linestyle="--", linewidth=1, label="Acierto perfecto")
    ax.plot(cal.riesgo_predicho * 100, cal.ocurrio * 100, marker="o", color="#1f6feb", label="Modelo")
    tope = float(max(cal.riesgo_predicho.max(), cal.ocurrio.max()) * 100) + 5
    ax.set(xlim=(0, tope), ylim=(0, tope), xlabel="Riesgo que dijo el modelo (0-100)",
           ylabel="Días en que hubo pseudobrote (%)", title="¿El número es de fiar?")
    ax.legend(frameon=False)

    ax = ejes[1]
    m = metricas["pseudobrote"]
    nombres = ["Mañana\ncomo hoy", "Frecuencia\nde la persona", "Modelo\ngeneral", "Modelo\npersonal"]
    valores = [m["brier_manana_como_hoy"], m["brier_frecuencia_personal"], m["brier_modelo_general"], m["brier_modelo"]]
    barras = ax.bar(nombres, valores, color=["#c9c9c9", "#c9c9c9", "#8fb8f6", "#1f6feb"])
    ax.bar_label(barras, fmt="%.3f")
    ax.set(ylabel="Error (Brier): más bajo es mejor", title="¿Aporta algo el modelo?")

    ax = ejes[2]
    ax.scatter(s.s_calor, s.calor, s=12, alpha=0.6, color="#d1481f")
    ax.set(xlabel="Sensibilidad al calor escondida en los datos", ylabel="Sensibilidad al calor que encuentra el modelo",
           title=f"¿Encuentra a quién le afecta el calor? (parecido {metricas['recuperacion']['calor']})")

    for ax in ejes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "resultados.png", dpi=130)


if __name__ == "__main__":
    main()
