# Diseño de Hack2026

Documento de trabajo. Recoge lo decidido hasta el 12 de diciembre de 2026 para el reto
**«Demà, millor · El meu dia amb EM»** de bitsxlaMarató. Lo que ya está construido se lista en
la sección 11.

## 1. Qué hace la app

Para personas con esclerosis múltiple (EM), y ampliable a ELA:

1. **Predice** el riesgo de pseudobrote y la fatiga de cada persona, el día antes.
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

Dos cosas, las dos para el día siguiente: **si la persona tendrá un pseudobrote o algo que le
impida hacer su vida normal**, y **cuánta fatiga tendrá**. Todo lo demás gira en torno a esto.

### Pseudobrote

- **Resultado:** un indicador de riesgo de 0 a 100 para mañana, con sus motivos y los
  consejos para evitarlo.
- **Qué significa el número:** es una probabilidad. Un 70 quiere decir que, de cada 10 días
  como ese, unos 7 acaban en pseudobrote para esa persona.
- **De dónde se aprende:** de dos preguntas cada noche.

  1. «¿Cuánta fatiga has tenido hoy?», del 0 al 10.
  2. «¿Has tenido un pseudobrote?», sí o no. Si la respuesta es sí, se pregunta la
     intensidad:

  | Nivel | Significado |
  |---|---|
  | Leve | Lo he notado, pero he hecho vida normal |
  | Moderado | He tenido que dejar o adaptar cosas |
  | Grave | No he podido hacer vida normal |

  Para el modelo, la segunda pregunta da cuatro niveles ordenados: nada, leve, moderado y
  grave. La primera es lo que aprende el modelo de fatiga y, además, un dato de entrada para
  el de pseudobrote (cómo estaba ayer).

- **Qué devuelve el modelo:** la probabilidad de cada nivel para mañana. El indicador
  principal de 0 a 100 es la probabilidad de moderado o grave; el desglose por niveles se
  muestra debajo.
- **Umbrales personales:** el modelo calcula una «carga» diaria por persona y los puntos a
  partir de los cuales pasa a leve, moderado o grave. Esos puntos son distintos para cada
  persona. Es el mismo modelo jerárquico, en su versión para respuestas ordenadas.
- **Si faltan datos para tres niveles,** se agrupan en sí o no (moderado o grave frente al
  resto). Al revés no se puede, así que se pregunta siempre con niveles.

Los brotes reales no se predicen: son demasiado raros para aprender nada por persona.

### Fatiga

El reto pide anticipar también la fatiga: su ejemplo de salida es «Mañana: riesgo alto de
fatiga. Motivos: subida de 8 °C, poco sueño». Se predice con el mismo modelo y las mismas
variables, cambiando solo lo que se predice.

- **De dónde se aprende:** de la fatiga del día, del 0 al 10, preguntada cada noche.
- **Qué devuelve:** la fatiga prevista para mañana con su margen, y el riesgo de 0 a 100 de
  que sea alta para esa persona (claramente por encima de su nivel habitual).
- **Dos modelos, las mismas entradas:** uno para pseudobrote y otro para fatiga. Cada persona
  tiene sensibilidades distintas en cada uno, así que los motivos pueden ser diferentes.
- **Ventaja:** la fatiga se registra todos los días, mientras que los pseudobrotes son pocos.
  El modelo de fatiga se personaliza antes y su dato de ayer alimenta al de pseudobrote.
- **Consejos propios:** dosificar la energía, planificar descansos, cuidar el sueño.

### Cómo sabemos si acierta

Cada noche la persona contesta lo que ha pasado y la app ya tenía guardado lo que predijo la
víspera. Compararlo es automático; no hay que preguntar nada más.

| Comprobación | Qué mira |
|---|---|
| Calibración | De los días en que dijo «riesgo 70», ¿hubo pseudobrote en unos 7 de cada 10? |
| Mejora sobre lo simple | ¿Se equivoca menos que suponer «mañana será como hoy» o que usar la frecuencia media de esa persona? Se mide con el Brier score: cuanto más bajo, mejor |
| Cuánto conoce a la persona | El margen de cada predicción. «40, entre 15 y 70» es un usuario nuevo; «40, entre 33 y 47», uno conocido |

Para evaluar se entrena con los primeros meses de cada paciente y se comprueba con los
últimos. Nunca se mezclan los días al azar.

La app muestra el estado según el margen: «aprendiendo», «ajustándose» o «personalizado».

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

### Primera vuelta: las doce variables

El modelo se entrena primero solo con estas. Tienen el respaldo más sólido, se pueden obtener
de cualquier usuario y son las que cita el reto. El resto de factores de esta sección se
añaden en una segunda vuelta, cuando el modelo de doce ya funcione.

| Variable | De dónde sale |
|---|---|
| Calor | Automático, de la temperatura |
| Frío | Automático, de la temperatura |
| Cambio brusco respecto a ayer | Automático, de la temperatura |
| Aclimatación | Automático, de la temperatura |
| Humedad | Automático |
| Sueño | Pregunta de la mañana |
| Estrés | Pregunta de la noche, cuatro niveles |
| Actividad física | Wearable, o una pregunta si no lo hay |
| Fiebre o infección | Pregunta de la noche, sí o no |
| Cómo estaba ayer | La fatiga y el nivel de pseudobrote de la víspera |
| Calor que ha pasado | Pregunta de la noche, cuatro niveles |
| Siguió los consejos | Pregunta de la noche, sí o no |

**Calor y frío van separados.** Salen de un solo dato, la temperatura, medido respecto a una
zona de confort (por ejemplo, 18–24 °C). Con una sola variable el modelo no podría aprender
que los dos extremos son malos, ni distinguir a quien le afecta el calor de quien le afecta
el frío.

**Calor que ha pasado.** La temperatura de la calle no es la que vive la persona: aire
acondicionado, duchas calientes, sol directo. Sobre esta respuesta se calculan también el
cambio brusco y la aclimatación.

**Siguió los consejos.** Sin este dato, cuanto mejor funcionen los consejos peor aprende el
modelo: vería «mucho calor y no pasó nada» y concluiría que el calor no afecta.

**Cuándo añadir una variable nueva.** Solo si es frecuente, barata de recoger y cambia el
consejo. Lo demás queda dentro de la incertidumbre del modelo; para los casos raros están
las observaciones por voz.

### Formato de los datos

Una tabla con una fila por persona y día: una columna por variable y, al final, lo que pasó
al día siguiente (nivel de pseudobrote y fatiga). El generador de datos, el modelo y la app
trabajan sobre esa misma tabla.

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
| Cómo estaba ayer | La fatiga y el nivel de pseudobrote de la víspera |
| Sueño | Valoración subjetiva 1–10 cada mañana; horas del wearable si las hay; acumulado de 3 días |
| Estrés | El de ayer, en cuatro niveles: nada, leve, moderado o alto |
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

**Esfuerzo relativo.** No importa solo si ha hecho ejercicio, sino cuánto respecto a lo que
viene haciendo:

1. **Carga del día:** duración por intensidad. Con wearable, minutos en cada zona de pulso.
   Sin wearable, una pregunta (nada, ligera, moderada o intensa) y la duración aproximada.
2. **Esfuerzo relativo:** la carga de hoy dividida entre la media de sus últimas 4 semanas.
3. **Dos variables para el modelo:** cuánto se ha pasado de lo habitual y cuánto se ha quedado
   por debajo. Así puede aprender que el exceso empeora y que la actividad moderada ayuda.

Durante las primeras semanas no hay media propia; hasta entonces se usa la categoría tal cual.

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
| Noche | Fatiga de hoy (0–10), si ha tenido un pseudobrote y, si es que sí, su intensidad (leve, moderado o grave), estrés, fiebre, calor que ha pasado, si siguió los consejos, hidratación, comida. Después se muestran el riesgo de pseudobrote y la fatiga prevista para mañana, siempre |
| Todo el día | Meteorología por ubicación; wearable por tandas |

Reglas:

- **Cuestionario adaptativo:** solo pregunta lo que no haya llegado del wearable ese día.
- **Respuesta rápida:** para cuando no se quiere contestar el cuestionario, dos botones de un
  toque, «hoy bien» y «hoy mal». Guardan lo imprescindible: si ha pasado o no. Sin ellos se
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

La voz se usa para comida, observaciones libres y gastos. Las escalas y los niveles van con
botones.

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

Los consejos solo tienen sentido sobre factores que la persona puede cambiar. Reducen el
riesgo, no lo eliminan, y la app lo dice así.

### Tendencia de empeoramiento

Aparte de la predicción diaria, la app compara las últimas semanas con la línea base de la
propia persona. Si empeora de forma sostenida, sugiere consultar al equipo clínico y revisar
qué ayudas puede pedir.

### Informe para la consulta

Un resumen de una página con la evolución y los desencadenantes de esa persona, para llevar
al neurólogo. Sale de los datos que ya se recogen.

### Gráficas

- **Curva de riesgo por horas** para todos, porque la meteorología es continua. El wearable
  añade correcciones personales.
- **Síntomas reales:** un punto al día sobre la curva.
- No se unen con una línea suave datos que no existen. Sin wearable, la incertidumbre se
  muestra más ancha.

## 7. Coste oculto

Es un tercio del reto, no un extra.

### Ventana de gastos

| Campo | Detalle |
|---|---|
| Concepto | Texto libre |
| Importe | En euros |
| Fecha | Por defecto, hoy |
| Categoría | Terapias, desplazamientos, adaptaciones y material, o cuidados |
| Imagen | Opcional: foto del tique o de lo comprado |

La fecha y la categoría hacen falta para el resultado: sin fecha no se sabe qué se pagó
durante la espera, y sin categoría no hay desglose. Las horas de cuidado informal se apuntan
en horas y se convierten a euros con una tarifa de referencia.

Más adelante, la foto del tique puede rellenar sola el concepto y el importe.

### Ayudas

No es una función principal, pero es lo que permite calcular el coste oculto.

| Momento | Qué se apunta |
|---|---|
| Al pedirla | Concepto, fecha de solicitud, cuantía a la que se opta y si es un pago único o mensual |
| Mientras se espera | Queda como una tarjeta pequeña con el botón «Ya la he recibido» |
| Al pulsar el botón | Fecha en que ha llegado (por defecto, hoy) y cuantía recibida |

La tarjeta permite también marcarla como denegada.

### Resultado

- Días de espera de cada ayuda, frente a los 180 que fija la ley.
- Lo pagado del propio bolsillo entre la solicitud y la resolución, con desglose por
  categoría.
- Balance del año: gastos frente a ayudas recibidas, y cuánto queda sin cubrir.
- Diferencia entre la cuantía solicitada y la recibida.
- Las mismas cifras, agregables entre personas para políticas públicas.

### Además
- Avisos de plazos de ayudas, ligados a tendencias de empeoramiento.

### Escalas validadas (EQ-5D-5L y Barthel)

**Propuesta de mejora: no se construye para la presentación.** El reto las propone como
ampliación para anticipar necesidades de apoyo. No entran en la predicción diaria: cambian
en semanas o meses, no de un día para otro. La idea principal a presentar es el aviso de
cuándo pedir ayudas.

| Escala | Qué mide | Límite en EM |
|---|---|---|
| EQ-5D-5L | Calidad de vida: movilidad, cuidado personal, actividades, dolor y ánimo, más una nota de salud de 0 a 100 | No distingue bien la discapacidad leve de la moderada y no recoge la fatiga ni los cambios dentro del día |
| Barthel | Autonomía en diez actividades básicas, de 0 a 100 | En personas con poca discapacidad casi todas puntúan el máximo |

Cómo las usamos:

- **Cada mes o cada trimestre,** no a diario. Al darse de alta se pasa la primera.
- **Tendencia de empeoramiento:** una bajada sostenida es una señal más fiable que el ruido
  del día a día. Dispara la sugerencia de consultar al equipo clínico.
- **Ayudas:** una bajada del Barthel indica que puede ser momento de pedir la valoración de
  dependencia. Con esperas de más de 250 días, pedirla pronto importa. El grado lo decide un
  baremo oficial propio (BVD), así que es una señal, no una predicción del grado.
- **Coste frente a calidad de vida:** el EQ-5D-5L es la medida estándar en economía de la
  salud y permite relacionar el coste oculto con la calidad de vida.
- **Modelo:** el nivel de autonomía entra como un dato de la persona, no del día. Ayuda con
  los usuarios nuevos y con los perfiles.
- **Informe para la consulta:** son escalas que el equipo clínico reconoce.

El EQ-5D-5L tiene derechos: es gratuito para uso no comercial, pero hay que registrarse en
EuroQol antes de incluirlo en la app.

## 8. Datos y cómputo

| Fuente | Uso |
|---|---|
| Dataset sintético de la organización | Reto principal |
| Floodlight Open (Roche) | Reto extra, datos reales |
| Meteorología histórica | Contexto ambiental |

Solo podremos validar los factores que tengan columna en el dataset.

### Pacientes sintéticos propios

Con una sola persona real no se puede entrenar el modelo, porque aprende de cómo varían las
personas entre sí. Generamos unos 300 pacientes durante un año:

- Meteorología real de varias ciudades catalanas.
- Sensibilidades y umbrales ocultos por paciente, repartidos en 3 o 4 perfiles.
- Sueño, estrés, actividad y fiebre simulados día a día.
- Nivel de pseudobrote y fatiga de cada día, calculados a partir de lo anterior más azar.

Como conocemos lo que hemos escondido, podemos comprobar si el modelo lo recupera. El dataset
de la organización es la prueba oficial y la persona real, un caso de demostración. Validar
con datos simulados demuestra que el método funciona, no que esos factores afecten a
pacientes reales.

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

### Privacidad por diseño

Lo que se explica en la presentación, con una pantalla de consentimiento de ejemplo:

- **Consentimiento en dos interruptores separados:** usar mis datos para mis predicciones
  (necesario) y compartirlos sin identificadores para investigación (opcional, apagado por
  defecto). Se puede retirar en cualquier momento.
- **Solo lo necesario:** la ubicación se guarda a nivel de municipio, que basta para la
  meteorología. El audio no se guarda; la voz se convierte en texto en el móvil.
- **Cifrado** en el envío y en el almacenamiento, en servidores de la Unión Europea.
- **Al LLM** se le envía el texto sin nombre ni identificadores.
- **Exportar y borrar:** la persona puede llevarse sus datos o eliminarlos.

Los datos compartidos para investigación van sin identificadores, pero no se describen como
anónimos: con datos de salud y ubicación, una persona podría llegar a ser reconocible. Un
producto real necesitaría una evaluación de impacto de protección de datos.

### Adaptación a ELA

Se reutiliza la estructura, pero no basta con cambiar lo que se predice.

| | EM | ELA |
|---|---|---|
| Qué se anticipa | Pseudobrote y fatiga de mañana | Pérdida de función en semanas o meses, y cuándo hará falta más apoyo |
| Cómo se mide | Preguntas diarias | Escalas funcionales periódicas (Barthel adaptado, ALSFRS-R) |
| Cómo se usa | Pantalla táctil | Voz o reloj, y que pueda rellenarlo el cuidador |
| Coste oculto | Importante | Central: cuidados de 24 horas y progresión rápida |

Se mantienen el registro diario, el modelo por persona, el módulo de costes y ayudas y el
informe para el equipo clínico.

## 10. Pendiente de decidir

- Tecnología de la demo (móvil, web, backend).
- Qué columnas trae el dataset sintético y qué factores se pueden validar.
- Si abordamos el reto extra de Floodlight Open.
- Reparto del trabajo.
- Qué era el «calendario» de las notas iniciales y si entra.

## 11. Qué falta por construir

Estado a medianoche del 12 de diciembre.

Hecho:

- Generador de pacientes sintéticos con meteorología real (`src/generar_datos.py`,
  descrito en [dataset.md](dataset.md)).
- Primer modelo de pseudobrote y de fatiga, con pesos por persona (`src/modelo.py`).
- Métricas y gráfica en `resultados/`.

Resultados del primer modelo sobre el segundo año (datos que no ha visto):

| Medida | Modelo | Frecuencia de cada persona | Mañana como hoy |
|---|---|---|---|
| Error del riesgo de pseudobrote (Brier) | 0,076 | 0,083 | 0,135 |
| Capacidad de distinguir días (AUC) | 0,76 | 0,67 | 0,58 |
| Error medio de fatiga, en puntos | 1,00 | 1,38 | 1,07 |

- El número está bien calibrado: cuando dice 24, ocurre el 26 % de las veces.
- Encuentra a quién le afecta el calor (parecido 0,59 con la sensibilidad escondida) y,
  peor, el estrés (0,43) y el sueño (0,30). Frío y esfuerzo, apenas (0,2).
- Los perfiles no se recuperan bien todavía: 52 % de pacientes bien agrupados.
- Con usuarios nuevos acierta menos (AUC 0,69) y su margen es el doble de ancho, como debe.

Pendiente para presentar:

1. Mejorar el modelo en MareNostrum 5 (versión bayesiana completa, niveles ordenados).
2. Estudio de cuántos días hacen falta para que la predicción sea personal.
3. Demo: cuestionario de la noche, pantalla de mañana con motivos y consejos, y calculadora
   del coste oculto.
4. Catálogo de consejos, aunque sea corto y marcado como pendiente de revisión clínica.
5. Presentación.

Si da tiempo: mejorar los perfiles, informe para la consulta y extracción de comida por voz.

Solo como diseño en la presentación: avisos durante el día, integración real con wearables,
experimentos de alimentos, análisis entre usuarios, pantalla de consentimiento y cifrado,
adaptación a ELA, y escalas validadas con el aviso de cuándo pedir ayudas.
