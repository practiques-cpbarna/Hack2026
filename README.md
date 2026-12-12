# Hack2026

App para personas con esclerosis múltiple, para el reto **«Demà, millor · El meu dia amb EM»**
de bitsxlaMarató.

Predice el riesgo de pseudobrote y la fatiga de cada persona el día antes, explica los motivos,
da consejos para reducir los síntomas y hace visible el coste que pagan las familias mientras
esperan las ayudas.

## Estado

Hay un generador de datos sintéticos y un primer modelo de predicción. La app todavía no
está construida.

## Documentación

- [Diseño](docs/diseno.md): qué predecimos, arquitectura del análisis, factores, recogida de
  datos y decisiones pendientes.
- [Dataset](docs/dataset.md): qué contiene el dataset sintético, cómo usarlo y los números
  de referencia del primer modelo.

## Cómo reproducirlo

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python src/descargar_meteo.py
.venv\Scripts\python src/generar_datos.py
.venv\Scripts\python src/comprobar_datos.py
.venv\Scripts\python src/modelo.py
```

Los datos generados quedan en `data/generado/` y no se suben al repositorio. Las métricas y
la gráfica quedan en `resultados/`.
