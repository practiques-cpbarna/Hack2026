"""Descarga la meteorología diaria real de varias ciudades catalanas.

Fuente: archivo histórico de Open-Meteo (https://open-meteo.com), sin clave.
Guarda un CSV por ciudad en data/meteo/. Si el archivo ya existe, no lo vuelve a pedir.

Uso:  python src/descargar_meteo.py
"""

from __future__ import annotations

import csv
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CARPETA = RAIZ / "data" / "meteo"

# Dos años completos. Se pide un mes de más al principio para poder calcular
# la media de las semanas anteriores desde el primer día.
INICIO = "2024-11-01"
FIN = "2026-11-30"

# nombre: (latitud, longitud, peso de población aproximado para repartir pacientes)
CIUDADES = {
    "barcelona": (41.39, 2.17, 0.50),
    "tarragona": (41.12, 1.25, 0.13),
    "girona": (41.98, 2.82, 0.13),
    "lleida": (41.62, 0.62, 0.12),
    "manresa": (41.73, 1.83, 0.08),
    "puigcerda": (42.43, 1.93, 0.04),
}

VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_max",
    "relative_humidity_2m_mean",
    "surface_pressure_mean",
    "sunshine_duration",
    "daylight_duration",
]

COLUMNAS = [
    "fecha",
    "tmax",
    "tmin",
    "tmedia",
    "sensacion_max",
    "humedad",
    "presion",
    "horas_sol",
    "horas_luz",
]


def descargar(nombre: str, lat: float, lon: float) -> Path:
    destino = CARPETA / f"{nombre}.csv"
    if destino.exists():
        return destino
    consulta = urllib.parse.urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "start_date": INICIO,
            "end_date": FIN,
            "daily": ",".join(VARIABLES),
            "timezone": "Europe/Madrid",
        }
    )
    url = f"https://archive-api.open-meteo.com/v1/archive?{consulta}"
    with urllib.request.urlopen(url, timeout=60) as respuesta:
        datos = json.load(respuesta)["daily"]

    filas = zip(datos["time"], *(datos[v] for v in VARIABLES))
    with destino.open("w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(COLUMNAS)
        for fecha, tmax, tmin, tmedia, sens, hum, pres, sol, luz in filas:
            escritor.writerow(
                [
                    fecha,
                    tmax,
                    tmin,
                    tmedia,
                    sens,
                    hum,
                    pres,
                    None if sol is None else round(sol / 3600, 2),
                    None if luz is None else round(luz / 3600, 2),
                ]
            )
    return destino


def main() -> int:
    CARPETA.mkdir(parents=True, exist_ok=True)
    for nombre, (lat, lon, _) in CIUDADES.items():
        ruta = descargar(nombre, lat, lon)
        with ruta.open(encoding="utf-8") as f:
            dias = sum(1 for _ in f) - 1
        print(f"{nombre:10s} {dias} días  ->  {ruta.relative_to(RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
