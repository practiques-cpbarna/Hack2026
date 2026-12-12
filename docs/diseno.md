# Diseño de Hack2026

Documento de trabajo. Recoge lo decidido hasta el 12 de diciembre de 2026 para el reto
**«Demà, millor · El meu dia amb EM»** de bitsxlaMarató. Nada de esto está implementado todavía.

## 1. Qué hace la app

Para personas con esclerosis múltiple (EM), y ampliable a ELA:

1. **Predice** el riesgo de pseudobrote o día malo de cada persona, el día antes.
2. **Explica** los motivos de cada predicción.
3. **Aconseja** qué hacer ese día para reducir los síntomas.
4. **Cuenta** el coste oculto: lo que paga la familia mientras espera las ayudas.

### Qué pide el reto

| Requisito | Qué significa para nosotros |
|---|---|
| Recoger el día a día sin esfuerzo | Si registrar cuesta más de unos segundos, la gente lo deja |
| Cruzarlo con el entorno | Temperatura, cambios bruscos, humedad, presión y horas de luz |
| Aprender el patrón y explicarlo | Riesgo por persona, con motivos, sin cajas negras |
| Hacer visible el coste oculto | Gastos y tiempos de espera de las ayudas |

Dos principios obligatorios: **privacidad por diseño** (cifrado, consentimiento explícito y
granular, RGPD) y **modelos interpretables**.

### Límite clínico

- **Pseudobrote** (fenómeno de Uhthoff): dura menos de 24 horas y cede al enfriarse el cuerpo.
  Es lo que predecimos.
- **Brote real**: dura más de 24 horas y hay inflamación nueva. Queda fuera del modelo. Si hay
  síntomas nuevos o peores durante más de un día sin fiebre, la app avisa y deriva al equipo
  clínico.

## 2. Qué predecimos

El **síntoma diario** (fatiga y si ha habido algo que no se ha podido hacer), no los brotes.
Los brotes son demasiado raros para aprender nada por persona; los días malos son frecuentes.

«Día malo» se define respecto a cada persona: un día claramente peor que su media habitual.

## 3. Arquitectura del análisis

Un modelo principal y dos análisis pequeños que se apoyan en él.

| Pieza | Qué hace | Técnica |
|---|---|---|
| Modelo principal | Predice el riesgo, da los motivos, calcula las sensibilidades de cada persona y las medias de todos | Modelo jerárquico bayesiano |
| Perfiles | Agrupa a las personas con sensibilidades parecidas | Clustering sobre el resultado del modelo principal |
| Alimentos concretos | Señala posibles relaciones y evalúa experimentos personales | Estadística sencilla sobre lo que el modelo principal no explica |

El LLM no predice nada: convierte la voz en datos y redacta los consejos.

### Modelo principal

Se entrena con los datos de todos los usuarios a la vez. Cada persona tiene sus propias
sensibilidades y todas se suponen variaciones de un patrón común. De un único entrenamiento
salen:

- **Lo individual:** cuánto afecta cada factor a cada persona.
- **Lo común:** la media de cada sensibilidad y cuánto varía entre personas.

Un usuario nuevo empieza con las sensibilidades medias (o las de su perfil) y el modelo se va
personalizando con sus datos.

Con muchos factores y pocos días por persona, el modelo debe partir de que casi ningún factor
afecta y dejar que los datos demuestren lo contrario. Así se evitan falsos culpables.

### Perfiles

Se agrupan las personas según las sensibilidades que ha calculado el modelo principal. El perfil
es un punto de partida para usuarios nuevos y un resultado para investigación, no una etiqueta
fija: cada persona sigue teniendo sus propios valores.

### Alimentos concretos

Va aparte porque el modelo principal solo ve grupos de alimentos:

1. El modelo principal predice cada día con el resto de factores.
2. Se mira lo que no ha sabido explicar: días peores o mejores de lo previsto.
3. Se comprueba si esos días coinciden con un alimento.

Reglas:

- Solo se señala algo con suficientes repeticiones (orientativo: 10–15 días con el alimento y
  otros tantos sin él).
- Se presenta como «posible relación», nunca como causa.
- La app propone un **experimento personal** para comprobarlo: un periodo sin el alimento y
  otro con él, y compara.
- No se sugieren dietas restrictivas sin un profesional.

Con muchos usuarios, la misma comprobación se hace juntando a todos y gana fiabilidad.

## 4. Factores del modelo principal

Todos estos entran en el modelo principal. Solo los alimentos concretos van aparte.

### Entorno (automático, por ubicación)

| Factor | Cómo se mide |
|---|---|
| Calor | Grados por encima de un umbral de confort |
| Frío | Grados por debajo de ese umbral |
| Cambio brusco | Diferencia de temperatura con el día anterior |
| Aclimatación | Temperatura frente a la media de las últimas 2–4 semanas |
| Humedad | Combinada con el calor (sensación térmica) |
| Presión atmosférica | Exploratorio: lo pide el reto, evidencia débil |
| Horas de luz | Exploratorio: lo pide el reto, evidencia débil |

### Persona

| Factor | Cómo se mide |
|---|---|
| Síntoma del día anterior | La fatiga de ayer |
| Sueño | Valoración subjetiva 1–10 cada mañana; horas del wearable si las hay; acumulado de 3 días |
| Estrés | El de ayer, 1–10 |
| Fiebre o infección | Sí o no |
| Hidratación | Poca, normal o mucha |
| Tipo de día | Laborable o festivo |
| Ciclo menstrual | Opcional, con consentimiento expreso |

### Actividad (wearable, o una pregunta si no lo hay)

| Factor | Qué indica |
|---|---|
| Pasos frente a su media | Si hoy se ha movido más o menos de lo habitual |
| Minutos de actividad intensa | Esfuerzo que sube la temperatura corporal |
| Pulso en reposo frente a su media | Mala recuperación, estrés o infección que empieza |
| VFC nocturna frente a su media | Recuperación y carga acumulada |

La VFC solo se compara con la propia persona y el mismo dispositivo. La EM afecta al sistema
nervioso autónomo, así que no se muestra como «puntuación de recuperación».

### Alimentación (por grupos)

Alcohol, cafeína por la tarde, cena tardía o copiosa, comidas saltadas, y grupos de alimentos
(lácteos, gluten, ultraprocesados, picante, comidas muy calientes…).

Los efectos de la comida son hipótesis: no hay evidencia sólida de que alimentos concretos
provoquen fatiga en la EM de un día para otro.

## 5. Recogida de datos

| Momento | Qué se recoge |
|---|---|
| Mañana | Sueño 1–10 (un toque). Después se actualiza la predicción de hoy |
| Noche | Fatiga de hoy, si hubo algo que no se pudo hacer, estrés, fiebre, hidratación, comida. Después se muestra la predicción de mañana, siempre |
| Todo el día | Meteorología por ubicación; wearable por tandas |

Reglas:

- **Cuestionario adaptativo:** solo pregunta lo que no haya llegado del wearable ese día.
- **Botón «día malo»:** un solo toque para los días en que no se puede contestar. Sin él se
  pierden justo los peores días y el modelo aprende que casi nunca pasa nada.
- **Fuente de cada dato:** se guarda si viene de wearable, de pregunta o si falta.
- **Cada persona, frente a su media:** así un dato de wearable y uno de cuestionario son
  comparables.
- **Wearables:** vía Apple Health y Health Connect, no marca por marca.
- **Sin micrófono nocturno:** mucho trabajo, choca con la privacidad y aporta poco frente a
  la pregunta de un toque.

### Voz

1. **Voz a texto:** reconocimiento del móvil o Amazon Transcribe. Sin LLM.
2. **Texto a datos:** LLM por API (Bedrock, región europea) con un esquema de salida fijo.
   Solo extrae; si algo no se ha dicho, queda vacío.
3. **Clasificación:** una tabla nuestra convierte cada alimento en su grupo. Así la misma
   comida da siempre el mismo dato.
4. **Confirmación:** la app enseña lo que ha entendido y se corrige con un toque.
5. **Texto original:** se guarda para poder reprocesar.

La voz se usa para comida, observaciones libres y gastos. Las escalas 1–10 van con botones.

## 6. Predicción, avisos y consejos

- **Predicción de mañana:** al acabar el cuestionario de la noche, siempre, sea buena o mala.
- **Actualización de la mañana:** cuando se conoce el sueño.
- **Recálculo durante el día:** con la temperatura real y las tandas del wearable. No es en
  tiempo real: cada hora o cada pocas horas.
- **Avisos:** uno o dos al día como máximo, solo si el riesgo sube bastante respecto al de la
  mañana, con umbral personal y siempre con un consejo.
- **Motivos:** los factores que más suman al riesgo de ese día.

### Consejos

1. Catálogo de consejos por factor, sacado de guías de asociaciones de EM y revisado por un
   clínico.
2. El modelo elige los del factor que más riesgo aporta hoy.
3. El LLM solo los redacta. No los inventa.
4. Por la noche se pregunta si se siguió el consejo y cómo fue.

Los consejos solo tienen sentido sobre factores que la persona puede cambiar.

### Gráficas

- **Curva de riesgo por horas** para todos, porque la meteorología es continua. El wearable
  añade correcciones personales.
- **Síntomas reales:** un punto al día sobre la curva.
- No se unen con una línea suave datos que no existen. Sin wearable, la incertidumbre se
  muestra más ancha.

## 7. Coste oculto

Es un tercio del reto, no un extra.

- Registro de gastos por imagen, voz o texto: terapias, transporte, material, cuidados.
- Fecha de solicitud y fecha de resolución de cada ayuda.
- Resultado: lo pagado del propio bolsillo mientras se esperaba, por persona y agregable.
- Avisos de plazos de ayudas, ligados a tendencias de empeoramiento.
- Escalas autoinformadas validadas (EQ-5D-5L, Barthel adaptado).

## 8. Datos y cómputo

| Fuente | Uso |
|---|---|
| Dataset sintético de la organización | Reto principal |
| Floodlight Open (Roche) | Reto extra, datos reales |
| Meteorología histórica | Contexto ambiental |

Solo podremos validar los factores que tengan columna en el dataset.

### MareNostrum 5

Tenemos acceso el 12 de diciembre y la mañana del 13. El modelo principal con el dataset
sintético no necesita un superordenador; donde sí aporta:

- **Validación a gran escala:** entrenar el modelo cientos de veces con datos distintos para
  demostrar que recupera las sensibilidades reales.
- **Cuántos días hacen falta:** medir a partir de cuántos días de datos la predicción personal
  supera a la general. Es un buen resultado para la presentación.
- **Comparar variantes** del modelo en paralelo.
- **Floodlight Open**, si abordamos el reto extra.

Precauciones: no usar la potencia para cambiar a redes neuronales (el reto exige modelos
interpretables) y confirmar con los mentores cómo instalar las librerías, porque estos
clústeres suelen no tener salida a internet.

### Herramientas previstas

Python; PyMC o Bambi (o NumPyro en GPU) para el modelo principal, scikit-learn para los
perfiles y pandas para el análisis de alimentos. Alternativa si el modelo bayesiano se
atasca: un modelo mixto clásico con statsmodels.

## 9. Límites

- **Asociación, no causa.** Los resultados son hipótesis para hablar con el neurólogo.
- **La temperatura ambiente es una aproximación de la corporal.**
- **Datos de salud:** categoría especial del RGPD. El análisis entre usuarios solo usa datos
  de quien haya consentido su uso para investigación, sin identificadores.

## 10. Pendiente de decidir

- Tecnología de la app (móvil, web, backend).
- Qué columnas trae el dataset sintético y qué factores se pueden validar.
- Si abordamos el reto extra de Floodlight Open.
- Reparto del trabajo.
