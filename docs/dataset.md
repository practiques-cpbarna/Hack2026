# Dataset sintético de Hack2026

Datos simulados de 400 personas con esclerosis múltiple durante dos años (1 de diciembre de
2024 a 30 de noviembre de 2026), cruzados con la meteorología real de seis municipios
catalanes. **No son datos de pacientes reales.**

Sirven para entrenar un modelo que prediga, la noche antes, si mañana la persona tendrá un
pseudobrote y cuánta fatiga tendrá, y que explique por qué.

## Archivos

| Archivo | Contenido |
|---|---|
| `pacientes.csv` | Una fila por persona: lo que la app sabría de ella |
| `diario.csv.gz` | Una fila por persona y día (292.000 filas): lo que la app habría recogido |
| `objetivo_real.csv.gz` | Lo que pasó de verdad cada día, sin huecos. **Solo para puntuar, nunca para entrenar** |

## Qué hay que hacer

Para cada persona y cada día `t`, predecir lo que pasa el día `t+1`:

1. **Riesgo de pseudobrote** (cualquier nivel), como probabilidad entre 0 y 1. Es lo principal.
2. **Fatiga** de 0 a 10.
3. Opcional: riesgo de pseudobrote **moderado o grave** (`nivel_pseudobrote` de 2 o 3).

### Qué información se puede usar

La predicción se hace la noche del día `t`. Se puede usar:

- **Todo lo de la fila `t` y de las anteriores** de esa persona.
- **De la fila `t+1`, solo la previsión del tiempo:** `tmax_prevista`, `sensacion_prevista`,
  `tmax_media21`, `laborable` y `consejo_dado`. La humedad de `t+1` también se admite, como
  si fuera previsión.

El resto de columnas de la fila `t+1` son el futuro y no se pueden usar. En particular, no
uséis `tmax` ni `sensacion_max` de `t+1` (el dato real): usad las columnas `_prevista`.

### Cómo partir los datos

| Parte | Filas |
|---|---|
| Entrenamiento | Pacientes con `nuevo = 0`, días con `particion_tiempo = entreno` (primer año) |
| Prueba | Los mismos pacientes, días con `particion_tiempo = prueba` (segundo año) |
| Usuarios nuevos | Pacientes con `nuevo = 1`. No se usan para entrenar; se predicen aparte |

La columna `particion_bloques` da una partición alternativa (las tres primeras semanas de
cada mes para entrenar y el resto para probar). Es una segunda comprobación, no la principal.

Se entrena con lo que la app habría visto (`pseudobrote`, `nivel_pseudobrote`, `fatiga`, con
sus huecos) y se puntúa contra `objetivo_real.csv.gz`.

### Condiciones

- **El modelo tiene que ser interpretable.** El reto no admite cajas negras: cada predicción
  debe poder explicarse con los factores que la causan.
- **Tiene que aprender de cada persona.** Las personas reaccionan distinto a los mismos
  factores; un modelo igual para todos no es lo que buscamos.
- **Hay huecos.** Los días sin cuestionario tienen las columnas vacías, y los días malos se
  contestan menos. No descartéis esos días sin más.

## Qué nos tenéis que devolver

1. **`predicciones.csv`**: una fila por persona y día predicho de la parte de prueba y de los
   usuarios nuevos, con las columnas `paciente`, `fecha` (el día predicho, `t+1`),
   `riesgo_pseudobrote` (0 a 1), `fatiga_prevista` y, si lo hacéis, `riesgo_moderado_grave`.
2. **`sensibilidades.csv`**: una fila por persona con el peso que el modelo da a cada factor:
   `paciente`, `calor`, `frio`, `sueno`, `estres`, `esfuerzo`. Nosotros lo comparamos con las
   sensibilidades reales, que solo tenemos nosotros.
3. **Las métricas** sobre la parte de prueba, con el número de referencia al lado (tabla de
   abajo).
4. **El código** y cuatro líneas: qué modelo es, qué variables usa, cuánto tarda en entrenar
   y con qué librerías.

Presentamos mañana por la mañana, así que cuanto antes llegue, mejor. Un resultado parcial
esta noche vale más que uno completo mañana.

### Números de referencia

Son los de nuestro modelo (`src/modelo.py`), sobre el segundo año:

| Medida | Nuestro modelo | Frecuencia de cada persona | Mañana como hoy |
|---|---|---|---|
| Brier del pseudobrote (más bajo, mejor) | 0,0762 | 0,0830 | 0,1351 |
| AUC del pseudobrote (más alto, mejor) | 0,763 | 0,674 | 0,579 |
| Error medio de fatiga, en puntos | 1,00 | 1,38 | 1,07 |

Usuarios nuevos: Brier 0,0780, AUC 0,694.

Como orientación, conociendo el riesgo real de cada día el AUC llega a 0,85. Nadie puede
superar eso con estos datos; un resultado por encima indica que se ha colado información
del futuro.

## Columnas de `pacientes.csv`

| Columna | Significado |
|---|---|
| `paciente` | Identificador |
| `sexo`, `edad` | |
| `ciudad` | Municipio, del que sale la meteorología |
| `discapacidad` | leve, moderada o grave |
| `wearable` | 1 si tiene reloj o pulsera |
| `nuevo` | 1 si se aparta para la prueba de usuario nuevo |

## Columnas de `diario.csv.gz`

Las columnas vacías significan que ese dato no se recogió ese día.

| Columna | Significado |
|---|---|
| `paciente`, `fecha` | |
| `particion_tiempo`, `particion_bloques` | `entreno` o `prueba` |
| `laborable` | 1 de lunes a viernes |
| **Meteorología real** | |
| `tmax`, `tmin` | Temperatura máxima y mínima, °C |
| `sensacion_max` | Sensación térmica máxima, °C |
| `humedad` | Humedad media, % |
| `presion` | Presión media, hPa |
| `horas_sol`, `horas_luz` | Horas de sol y de luz |
| `cambio_tmax` | Diferencia de `tmax` con el día anterior |
| `tmax_media21` | Media de `tmax` de las tres semanas anteriores |
| `tmax_prevista`, `sensacion_prevista` | La previsión para ese día hecha la víspera |
| **Pregunta de la mañana** | |
| `calidad_sueno` | Cómo ha dormido, de 1 a 10 |
| **Cuestionario de la noche** | |
| `respuesta` | `completa`, `rapida` (solo dijo si fue bien o mal) o `ninguna` |
| `fatiga` | De 0 a 10 |
| `pseudobrote` | 1 si lo ha tenido |
| `nivel_pseudobrote` | 0 nada, 1 leve, 2 moderado, 3 grave |
| `estres` | 0 nada, 1 leve, 2 moderado, 3 alto |
| `fiebre` | 1 si ha tenido fiebre o infección |
| `calor_vivido` | Calor que ha pasado: 0 nada, 1 leve, 2 moderado, 3 alto |
| `hidratacion` | 0 poca, 1 normal, 2 mucha |
| `alcohol`, `cafeina_tarde`, `cena_tardia`, `comida_saltada` | 1 si ocurrió |
| `consejo_dado` | 1 si la app dio consejos para ese día |
| `consejo_seguido` | 1 si los siguió; vacío si no hubo consejo |
| `actividad_categoria` | 0 nada, 1 ligera, 2 moderada, 3 intensa. Solo si ese día no llevaba wearable |
| **Wearable** | |
| `lleva_wearable` | 1 si ese día lo llevaba |
| `horas_sueno`, `pasos`, `min_intensos`, `pulso_reposo` | Solo si lo llevaba |
| `carga_actividad` | Carga del día: del wearable si lo llevaba; si no, estimada de la categoría |

## Columnas de `objetivo_real.csv.gz`

| Columna | Significado |
|---|---|
| `paciente`, `fecha` | |
| `nivel_real` | Nivel de pseudobrote que hubo de verdad, de 0 a 3 |
| `fatiga_real` | Fatiga que hubo de verdad, de 0 a 10 |

## Cómo se han generado

`src/generar_datos.py`. Cada persona tiene sensibilidades ocultas al calor, al frío, al
sueño, al estrés y al esfuerzo, repartidas en cuatro perfiles. El generador es a propósito
más complicado que cualquier modelo sencillo: combina factores (ejercicio con calor), tiene
efectos con un día de retraso, un factor que la app no ve, errores al contestar y días sin
respuesta.

| Dato | Valor | Origen |
|---|---|---|
| Meteorología | Real, Open-Meteo | Dato real |
| Mujeres | 67 % | Presentación del reto |
| Sensibles al calor | 60 % | Presentación del reto (60–80 %) |
| Días con pseudobrote | 9 % | Supuesto nuestro |
| Moderado o grave | 4 % | Supuesto nuestro |
| Fatiga media | 5,5 sobre 10 | Supuesto nuestro |
| Peso de cada factor | Ver el código | Supuesto nuestro |
| Días con cuestionario completo | 81 % (56 % los días malos) | Supuesto nuestro |

Validar con estos datos demuestra que el método funciona, no que esos factores afecten así
a pacientes reales.
