# Hack2026

App para personas con esclerosis múltiple, para el reto **«Demà, millor · El meu dia amb EM»**
de bitsxlaMarató.

Predice el riesgo de pseudobrote y la fatiga de cada persona el día antes, explica los motivos,
da consejos para reducir los síntomas y hace visible el coste que pagan las familias mientras
esperan las ayudas.

## Estado

Hay un generador de datos sintéticos y un primer modelo de predicción. La app todavía no
está construida.

## La app (MVP)

`app/index.html` es un prototipo que funciona, en un solo archivo y sin instalar nada. Para
abrirlo:

```
python -m http.server 5173 --directory app
```

y entrar en http://localhost:5173 desde el navegador (mejor a tamaño de móvil).

- La demo transcurre el martes 14 de julio de 2026, con datos de ejemplo de una usuaria.
- Todo lo que se registra (sueño, cuestionario, gastos, ayudas) se guarda en el navegador y
  recalcula la previsión. En Ajustes se vuelve a los datos de ejemplo.
- La previsión usa una versión reducida del modelo, con pesos de ejemplo. El modelo real
  está en `src/`.
- La voz usa el reconocimiento del navegador (Chrome) y reglas fijas, sin IA. Si no hay
  micrófono, se puede escribir la frase.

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
