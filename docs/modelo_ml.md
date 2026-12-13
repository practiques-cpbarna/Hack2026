# Modelo Predictivo de *Demà, millor* — Diseño, Rigor y Resultados

Este documento explica el modelo de Machine Learning implementado en [`src/modelo_mejorado.py`](../src/modelo_mejorado.py), por qué es la arquitectura adecuada para el reto, qué alternativas descartamos, cómo garantizamos el rigor científico y qué resultados obtiene.

---

## 1. Qué predice y cómo está estructurado

Cada noche (día `t`), a partir del historial del paciente hasta hoy y la previsión meteorológica de mañana (`t+1`), el sistema ejecuta **modelos independientes con la misma arquitectura jerárquica**:

1. **Riesgo de pseudobrote mañana (`modelo_pseudobrote`, familia logística):** devuelve una probabilidad calibrada de `0 %` a `100 %` junto con un **intervalo de confianza del 80 %** (`margen_pseudobrote`).
2. **Fatiga prevista mañana (`modelo_fatiga`, familia normal):** devuelve una nota continua de `0` a `10` con su intervalo de confianza del 80 % (`margen_fatiga`).
3. *(Opcional)* **Riesgo de pseudobrote moderado o grave (`modelo_moderado_grave`, familia logística):** restringido probabilísticamente para garantizar siempre $P(\text{moderado/grave}) \le P(\text{cualquier pseudobrote})$.

Además, incluye una **regla de seguridad clínica** (diapositiva 4 del reto): si el empeoramiento intenso persiste más de 24 h (2+ días seguidos), activa `alerta_posible_brote_real = true` para derivar al equipo clínico, diferenciando el **pseudobrote temporal (<24 h)** que el modelo anticipa del **brote real (>24 h)** que queda fuera del alcance del modelo.

---

## 2. Qué modelo hemos elegido y por qué

Hemos elegido un **Modelo Bayesiano Jerárquico (efectos mixtos con aproximación de Laplace)** implementado únicamente con `numpy`, `pandas` y `scipy`.

### Cómo funciona (en una frase)
El modelo aprende unos **pesos comunes a toda la población** ($\beta$) y unas **desviaciones personales** ($B_i$) encogidas (*shrinkage*) hacia los pesos comunes según la varianza poblacional ($\tau^2$).

* **Día 1 (usuario nuevo, sin historial):** $B_i = 0$ → usa automáticamente el modelo poblacional (y su discapacidad/edad) con un margen de incertidumbre amplio.
* **Con 7, 30, 180 días de uso:** $B_i$ se desplaza suavemente hacia los desencadenantes reales de esa persona (p. ej., alta sensibilidad al calor/Uhthoff o al déficit de sueño) y el margen de incertidumbre se estrecha a la mitad.
* **Interpretabilidad exacta (cero cajas negras):** la contribución de cada factor $j$ a la predicción de mañana es exactamente $w_{i,j} \cdot x_j$. Así podemos explicar al paciente los 2–3 motivos reales de cada aviso (*"subida brusca de temperatura"*, *"has dormido mal"*, *"calor previsto"*).
* **Personalización online en ~13 ms:** cuando un usuario guarda un nuevo día en la app, `adaptar_paciente()` reajusta **solo** los parámetros de esa persona manteniendo fijo el *prior* poblacional, sin reentrenar los 400 pacientes.

---

## 3. Comparativa con otras alternativas (y qué modelos NUNCA deberíamos haber elegido)

### Modelos que SÍ eran candidatos razonables
| Modelo | Ventajas | Por qué nuestro Jerárquico (Laplace) es mejor aquí |
| :--- | :--- | :--- |
| **Regresión logística / lineal global** (sin jerarquía) | Muy rápida e interpretable. | Asume que todos los pacientes reaccionan igual al calor, frío o sueño (`AUC 0.735` vs `0.768` personalizado). |
| **Un modelo independiente por paciente** | Personaliza al 100 %. | **Falla en usuarios nuevos y con pocos datos:** sobreajusta gravemente los primeros meses cuando solo hay 1–5 pseudobrotes. |
| **Modelo Bayesiano completo con MCMC** (PyMC / NumPyro en MareNostrum 5) | Posterior exacta sin aproximación de Laplace. | Con ~300 días/persona da prácticamente el mismo Brier/AUC (±0.002), pero tarda minutos/horas y **no se puede reentrenar en milisegundos dentro de la app**. |
| **Baseline inicial (`src/modelo.py`)** | Misma familia jerárquica, buen punto de partida. | Mezclaba `respuesta == "rapida"` con `ninguna`, rellenaba huecos con `0.0`, no incluía interacciones (*calor × esfuerzo*), lags de 2 días, variables de wearable ni fusión multitarea para sensibilidades. |

### Modelos que NUNCA deberíamos haber elegido para este reto
* **Redes neuronales profundas (MLP, LSTM, Transformers):** son **cajas negras** (prohibidas explícitamente por el principio no negociable *"res de caixes negres"* del reto), necesitan muchísimos datos por paciente para personalizar sin sobreajustar y no ofrecen márgenes calibrados fiables con pocos registros.
* **XGBoost / LightGBM / Random Forest sin estructura jerárquica:** aunque con SHAP se pueden aproximar explicaciones, **no comparten información jerárquicamente** para adaptar a un usuario nuevo en 7 días, suelen estar peor calibrados en probabilidades extremas y no se personalizan en 13 ms por usuario en la app.
* **Modelos entrenados con partición aleatoria (`train_test_split`):** en series temporales mezclan días futuros con pasados (*data leakage*) e inflan artificialmente el AUC.

---

## 4. Cómo garantizamos el rigor científico

1. **Cero fugas temporales (*data leakage*):**
   * Todas las medias personales (`media_previa`, `media28`), arrastres en huecos (`ffill` decaído) y acumulados son **estrictamente causales** (solo usan datos $\le$ día `t`).
   * Del día `t+1` solo se usan columnas de **previsión meteorológica permitidas** (`tmax_prevista`, `sensacion_prevista`, `tmax_media21`, `humedad`, `laborable`, `consejo_dado`), nunca la temperatura real (`tmax`) ni datos futuros del paciente.
2. **Entrenamiento realista con huecos, evaluación contra la verdad:**
   * Se entrena únicamente con lo que la app vería (`diario.csv.gz`, con 19 % de días incompletos y más abandonos en días malos).
   * Se evalúa contra `verdad_diaria.csv.gz` (la realidad sin huecos) para evitar sesgo de supervivencia.
3. **Triple validación:**
   * **Principal (Año 1 → Año 2):** 342 pacientes conocidos entrenados en el 1.er año y evaluados en los `124.830` días del 2.º año.
   * **Secundaria (3 semanas / 1 semana por mes):** `77.292` días de prueba.
   * **Usuarios nuevos (58 pacientes nunca vistos):** evaluación *cold-start* + curva de personalización progresiva a 0, 7, 14, 30, 60, 90, 180 y 365 días.

---

## 5. Resultados obtenidos (y valoración honesta)

### Comparativa frente al baseline y modelos de referencia (2.º año, `124.830` días)

| Métrica | Mañana = hoy | Frecuencia personal | Baseline (`modelo.py`) | **Modelo mejorado** |
| :--- | :---: | :---: | :---: | :---: |
| **Pseudobrote — Brier** (↓ mejor) | 0.13479 | 0.08300 | 0.07623 | **0.07585** |
| **Pseudobrote — AUC** (↑ mejor) | 0.587 | 0.674 | 0.763 | **0.768** |
| **Con sueño de la mañana — AUC** | — | 0.674 | 0.770 | **0.774** |
| **Moderado o grave — AUC** | — | 0.693 | 0.777 | **0.779** |
| **Partición 3s/1s — AUC** | 0.572 | 0.673 | 0.758 | **0.763** |
| **Usuarios nuevos (58) — AUC** | — | — | 0.694 | **0.702** |
| **Fatiga (0–10) — MAE** (↓ mejor) | 1.072 | 1.379 | 0.996 | **0.955** |
| **Recuperación: Calor** (Spearman) | — | — | 0.59 | **0.67** |
| **Recuperación: Frío** | — | — | 0.23 | **0.35** (+52 %) |
| **Recuperación: Sueño** | — | — | 0.30 | **0.54** (+80 %) |
| **Recuperación: Estrés** | — | — | 0.43 | **0.67** (+56 %) |
| **Recuperación: Esfuerzo** | — | — | 0.22 | **0.41** (+86 %) |
| **Perfiles bien agrupados (4 grupos)** | — | — | 52 % | **68 %** (+16 pp) |

### Curva de personalización (58 usuarios nunca vistos, evaluados en el 2.º año)

| Días de historial | Brier pseudobrote | AUC pseudobrote | Margen incertidumbre | MAE fatiga |
| :---: | :---: | :---: | :---: | :---: |
| **0 días** (cold-start) | 0.07846 | 0.716 | ±0.150 | 1.109 |
| **7 días** (1 semana) | 0.07793 | 0.722 | ±0.147 | **1.009** (-9 %) |
| **14 días** | 0.07766 | 0.731 | ±0.142 | 0.995 |
| **30 días** (1 mes) | 0.07696 | 0.743 | ±0.136 | 0.979 |
| **60 días** | 0.07649 | 0.751 | ±0.131 | 0.968 |
| **180 días** | 0.07580 | 0.758 | ±0.117 | 0.956 |
| **365 días** | **0.07449** | **0.771** | **±0.079** | **0.934** |

### Calibración (¿es fiable el porcentaje que ve el paciente?)
* Cuando el modelo predice `2.9 %`, ocurre el **`3.2 %`** de los días.
* Cuando predice `24.2 %`, ocurre el **`25.7 %`**.
* Cuando predice `37.7 %`, ocurre el **`36.8 %`**.
* Cuando predice `63.1 %`, ocurre el **`59.7 %`**.

### ¿Son buenos estos resultados? (Valoración honesta)
* **Sí, son muy sólidos:** el techo teórico máximo de este dataset (un oráculo conociendo la probabilidad oculta exacta de cada día) es **`AUC = 0.85`**, debido al ruido aleatorio, al error de previsión meteorológica y a factores no observados. Alcanzar **`0.768–0.779`** captura ~77 % de toda la señal teóricamente predecible, con calibración excelente y personalización demostrable desde la primera semana.
* **Limitaciones transparentes:**
  1. `frío` (`0.35`) y `esfuerzo` (`0.41`) siguen siendo más difíciles de estimar que `calor` (`0.67`) y `estrés` (`0.67`) porque en municipios costeros catalanes hay menos días de frío extremo y menos eventos de sobreesfuerzo al año.
  2. Estos resultados validan el **método estadístico** sobre datos sintéticos calibrados con la literatura; en producción con pacientes reales será imprescindible recalibrar con datos clínicos reales (con consentimiento explícito RGPD).
