"""Comprueba que el dataset generado es razonable antes de entrenar nada.

Uso:  python src/comprobar_datos.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATOS = Path(__file__).resolve().parent.parent / "data" / "generado"


def roc_auc_score(real, puntuacion) -> float:
    """AUC por rangos: probabilidad de que un día con pseudobrote puntúe más que uno sin él."""
    real = np.asarray(real).astype(bool)
    rangos = pd.Series(np.asarray(puntuacion, dtype=float)).rank().to_numpy()
    pos, neg = real.sum(), (~real).sum()
    return float((rangos[real].sum() - pos * (pos + 1) / 2) / (pos * neg))


def main() -> None:
    d = pd.read_csv(DATOS / "diario.csv.gz", parse_dates=["fecha"])
    v = pd.read_csv(DATOS / "verdad_diaria.csv.gz", parse_dates=["fecha"])
    pac = pd.read_csv(DATOS / "pacientes.csv")
    vp = pd.read_csv(DATOS / "verdad_pacientes.csv")
    t = d.merge(v, on=["paciente", "fecha"]).merge(vp[["paciente", "perfil"]], on="paciente")
    t["mes"] = t["fecha"].dt.month
    t["alguno"] = (t["nivel_real"] >= 1).astype(int)

    print("== Población")
    print(f"pacientes {len(pac)}  mujeres {(pac.sexo == 'mujer').mean():.0%}  con wearable {pac.wearable.mean():.0%}  apartados como nuevos {pac.nuevo.mean():.0%}")
    print(pac.ciudad.value_counts(normalize=True).round(2).to_dict())
    print(pac.discapacidad.value_counts(normalize=True).round(2).to_dict())
    print(f"sensibles al calor (s_calor > 0,5): {(vp.s_calor > 0.5).mean():.0%}")

    print("\n== Frecuencia real de cada nivel (0 nada, 1 leve, 2 moderado, 3 grave)")
    print(t.nivel_real.value_counts(normalize=True).sort_index().round(3).to_dict())
    por_persona = t.groupby("paciente").alguno.sum() / 2
    print(f"pseudobrotes por persona y año: mín {por_persona.min():.0f}  mediana {por_persona.median():.0f}  máx {por_persona.max():.0f}")

    print("\n== Días con pseudobrote por perfil y estación (%)")
    t["estacion"] = t.mes.map(lambda m: "invierno" if m in (12, 1, 2) else "verano" if m in (6, 7, 8) else "resto")
    print((t.pivot_table(index="perfil", columns="estacion", values="alguno") * 100).round(1))

    print("\n== Días con pseudobrote según el calor que ha pasado (0-3), solo perfil calor (%)")
    c = t[(t.perfil == "calor") & t.calor_vivido.notna()]
    print((c.groupby("calor_vivido").alguno.mean() * 100).round(1).to_dict())
    print("con fiebre / sin fiebre (%):", (t.groupby("fiebre").alguno.mean() * 100).round(1).to_dict())

    print("\n== Fatiga")
    print(f"media {t.fatiga_real.mean():.1f}  desv. {t.fatiga_real.std():.1f}  en 0: {(t.fatiga_real == 0).mean():.1%}  en 10: {(t.fatiga_real == 10).mean():.1%}")
    ayer = t.groupby("paciente").fatiga_real.shift(1)
    print(f"parecido con la de ayer (correlación dentro de cada persona): {(t.fatiga_real - t.groupby('paciente').fatiga_real.transform('mean')).corr(ayer - t.groupby('paciente').fatiga_real.transform('mean')):.2f}")
    print("fatiga media según nivel de pseudobrote:", t.groupby("nivel_real").fatiga_real.mean().round(1).to_dict())

    print("\n== Relaciones entre variables")
    print(f"noches calurosas y calidad de sueño (tmin vs calidad): {t.tmin.corr(t.calidad_sueno):.2f}")
    print(f"déficit de sueño y estrés: {t.deficit_sueno.corr(t.estres_real):.2f}")
    print(f"fatiga de ayer y actividad de hoy: {ayer.corr(t.esfuerzo_relativo):.2f}")

    print("\n== Respuestas")
    print(t.respuesta.value_counts(normalize=True).round(3).to_dict())
    malo = t.nivel_real >= 2
    print(f"contestan completo: días normales {(t.respuesta[~malo] == 'completa').mean():.0%}  días malos {(t.respuesta[malo] == 'completa').mean():.0%}")
    print(f"días con consejo: {t.consejo_dado.mean():.0%}  seguido cuando se dio: {t.consejo_seguido.mean():.0%}")

    print("\n== Hasta dónde se puede predecir")
    print(f"techo (conociendo el riesgo real del día): AUC {roc_auc_score(t.alguno, t.p_alguno):.2f}")
    ant = t.groupby("paciente").alguno.shift(1)
    ok = ant.notna()
    print(f"suponer que mañana será como hoy: AUC {roc_auc_score(t.alguno[ok], ant[ok]):.2f}")
    tasa = t.groupby("paciente").alguno.transform("mean")
    print(f"usar la frecuencia media de cada persona: AUC {roc_auc_score(t.alguno, tasa):.2f}")


if __name__ == "__main__":
    main()
