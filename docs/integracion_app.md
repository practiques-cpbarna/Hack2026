# Guía rápida para integrar el modelo en la app

Esta guía explica cómo conectar el modelo de predicción y personalización a la app sin necesidad de tocar nada de Machine Learning.

El modelo nuevo mejora al primero en todo (acierta más el riesgo de pseudobrote y la fatiga, aprende mucho mejor qué le afecta a cada persona y funciona bien incluso si el usuario solo pulsa el botón rápido de *"hoy ha sido un mal día"*). Ya viene **entrenado y empaquetado** en un único archivo ligero de **634 KB**, y tarda solo **~12 milisegundos** por llamada.

---

## 1. Qué necesitas instalar y qué archivos usar

Solo necesitas tener instaladas las librerías de `requirements.txt` (incluye `joblib`):

```bash
pip install -r requirements.txt
```

Los **dos únicos archivos** que usa la app son:
* `src/modelo_app.py` → el código con las dos funciones que vas a llamar.
* `resultados/modelo_base.joblib` → el modelo ya entrenado (se carga automáticamente).

Para comprobar que todo funciona en tu ordenador, ejecuta:
```bash
python src/modelo_app.py
```

---

## 2. Cómo usarlo en el backend (solo 2 funciones)

```python
from src.modelo_app import ModeloApp

# Cargar una sola vez al arrancar el servidor (tarda <0.1 s)
app_modelo = ModeloApp()
```

### Función 1: Predecir cómo estará mañana (`predecir_manana`)
Llámala cuando quieras mostrar la pantalla de **"Mañana"** al usuario (o tras guardar su check-in de la noche):

```python
resultado = app_modelo.predecir_manana(
    paciente_id="USER_123",
    historial_reciente=[
        # Lista de diccionarios con los últimos días del usuario (idealmente 3 a 7 días;
        # si es su primer día, basta con 1 diccionario; los campos que falten se pueden omitir)
        {
            "fecha": "2026-07-06",
            "respuesta": "completa",   # "completa", "rapida" o "ninguna"
            "fatiga": 5.0,             # 0 a 10
            "pseudobrote": 0,          # 0 o 1
            "calidad_sueno": 6.0,      # 1 a 10
            "estres": 1,               # 0 nada, 1 leve, 2 moderado, 3 alto
            "fiebre": 0,               # 0 o 1
            "calor_vivido": 2,         # 0 a 3
            "tmax": 28.0,
        },
        {
            "fecha": "2026-07-07",
            "respuesta": "completa",
            "fatiga": 6.0,
            "pseudobrote": 0,
            "calidad_sueno": 4.0,
            "estres": 2,
            "fiebre": 0,
            "calor_vivido": 2,
            "tmax": 29.0,
        },
    ],
    prevision_manana={
        # Previsión meteorológica para mañana (p. ej. de Open-Meteo)
        "tmax_prevista": 34.5,
        "sensacion_prevista": 36.0,
        "tmax_media21": 27.0,   # opcional: media de los últimos 21 días
        "humedad": 72.0,
        "laborable": 1,         # 1 lun-vie, 0 fin de semana
    },
    perfil_paciente={
        "edad": 35,
        "discapacidad": "leve",  # "leve", "moderada" o "grave"
    },
)
```

#### Qué devuelve `resultado` (listo para pintar en pantalla)
```json
{
  "paciente": "USER_123",
  "personalizado": true,
  "nivel_riesgo": "ALT",
  "riesgo_pseudobrote": 61,
  "margen_pseudobrote": [48, 73],
  "riesgo_moderado_grave": 29,
  "fatiga_prevista": 7.7,
  "margen_fatiga": [6.3, 9.1],
  "motivos": [
    { "factor": "subida brusca de temperatura", "aporte": 1.92 },
    { "factor": "has dormido mal", "aporte": 0.55 },
    { "factor": "calor previsto", "aporte": 0.41 }
  ],
  "alerta_posible_brote_real": false,
  "tiempo_ms": 11.4
}
```

**Qué significa cada campo para la UI:**
* `nivel_riesgo`: `"BAIX"`, `"MODERAT"` o `"ALT"` → el color del semáforo en la pantalla principal.
* `riesgo_pseudobrote` y `margen_pseudobrote`: probabilidad de 0 a 100 % (y su rango probable, ej. `61 %`, entre `48 %` y `73 %`).
* `fatiga_prevista` y `margen_fatiga`: nota prevista de 0 a 10 (si prefieres mostrarla sobre 100, multiplica por 10).
* `motivos`: los **3 factores principales** que explican por qué sale ese riesgo, ya redactados en texto legible para mostrar debajo del aviso.
* `alerta_posible_brote_real`: si es `true` (el usuario lleva 2+ días seguidos con pseudobrote), mostrar un aviso recomendando consultar al equipo clínico para descartar un brote real (>24 h).

---

### Función 2: Personalizar el modelo para ese usuario (`actualizar_paciente`)
Llámala **cada vez que el usuario guarde un nuevo día** (o una vez al día). Solo actualiza a esa persona en **~13 ms** y devuelve un diccionario JSON muy pequeño (~2 KB) que puedes guardar en vuestra base de datos:

```python
actualizacion = app_modelo.actualizar_paciente(
    paciente_id="USER_123",
    historial_dias=todos_los_dias_del_usuario,  # lista de dicts o DataFrame
    perfil_paciente={"edad": 35, "discapacidad": "leve"},
)

# Guardar actualizacion["pesos_json"] en la BD asociado a USER_123
```

Si reinicias el servidor, puedes restaurar los pesos de un usuario guardado en BD en menos de 1 ms con:
```python
app_modelo.cargar_pesos_paciente("USER_123", pesos_json_de_la_bd)
```

> **Nota:** si un usuario es **nuevo** (0 días de historial), no hace falta llamar a `actualizar_paciente`: `predecir_manana()` funciona igualmente desde el primer día usando el modelo general y se irá personalizando a partir de la primera semana de uso.
