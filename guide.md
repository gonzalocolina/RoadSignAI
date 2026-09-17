Quiero desarrollar de principio a fin un proyecto de Machine Learning / Computer Vision cuyo objetivo sea crear un sistema capaz de analizar vídeo en tiempo real y detectar señales de tráfico españolas.

El sistema final debe realizar dos tareas sobre cada señal detectada:

1. Detectar su posición en la imagen y dibujar una **bounding box** alrededor de ella.
2. Identificar y mostrar el **tipo de señal** detectada, mostrando su nombre o clase junto a la bounding box.

El objetivo es que el sistema funcione con **señales de tráfico utilizadas en España** y que el resultado final sea suficientemente sólido, técnico y visualmente atractivo como para utilizarlo como proyecto destacado de portfolio y presentarlo a empresas y reclutadores de perfiles de **Software Engineering, AI/ML y Computer Vision**.

Este documento mezcla requisitos, investigación ya realizada y decisiones de alcance. **No redescubras desde cero** lo que ya está contrastado más abajo. Sí debes verificar detalles operativos (URLs, licencias, disponibilidad, nombres exactos de clases) antes de descargar o entrenar.

## 0. Producto, alcance y hardware real

### Producto (v1)

- **Entrada:** vídeo de dashcam / conducción (también imágenes sueltas para evaluación).
- **Salida:** bounding box + nombre de la señal en español (y código DGT si aplica) + confianza, con cajas estables en el tiempo.
- **Taxonomía:** unas **25–40 clases** frecuentes del catálogo español, no el catálogo completo.
- **Tiempo real:** medido en el único hardware disponible, una **NVIDIA GeForce GTX 1650 Laptop**. Definir un objetivo concreto (por ejemplo ≥25 FPS a 640×640 con el modelo nano, o el máximo sostenible a la resolución elegida) y reportarlo. No afirmar “tiempo real en Jetson/Raspberry” si no se ha medido ahí.

### Hardware: esto es una restricción dura

**El proyecto no se va a probar en hardware embebido real.** No hay Jetson, no hay Raspberry Pi, no hay acelerador Hailo, ni se comprará ninguno para este trabajo.

El único hardware de entrenamiento e inferencia es:

* **NVIDIA GeForce GTX 1650 Laptop** (~4 GB de VRAM).
* CPU del mismo portátil, solo como referencia secundaria de latencia si aporta.

Toda mención a Jetson, Raspberry Pi, Hailo, TensorRT en placa, TOPS, vatios o “edge deployment físico” en este documento o en investigación previa existe **únicamente para dimensionar la red**:

* Preferir modelos **nano/small**.
* Pensar en exportación (ONNX, FP16) y en un tamaño/latencia que *podrían* caber en edge.
* No diseñar un modelo que solo tenga sentido en una GPU de escritorio potente.

**No implementes, no simules y no documentes como hecho** un despliegue en Jetson, Raspberry Pi, Hailo, TensorRT embebido ni mediciones de FPS/consumo en esas placas. En el README, deja claro que el target de ejecución real es la GTX 1650 y que la compatibilidad edge es un criterio de diseño, no una validación experimental.

Optimización de inferencia en v1: **ONNX y/o FP16 sobre la 1650**. INT8, TensorRT de Jetson o HEF de Hailo quedan fuera de v1 salvo que puedan ejecutarse de forma realista en esta GPU y aporten una comparación medible aquí. Si TensorRT no es viable en la 1650 (arquitectura Turing, 4 GB, drivers), no lo fuerces: ONNX + PyTorch FP16 basta.

### Fuera de v1 (trabajo futuro, no camino crítico)

* Dataset propio de 3.000–8.000 imágenes con anotación masiva.
* Pipeline de anotación con Grounding DINO + SAM2, salvo que sea estrictamente necesario para un recorte pequeño de test.
* Despliegue físico en Jetson / Raspberry Pi + Hailo.
* Cubrir todo el catálogo DGT.
* Arquitectura CNN propia desde cero.
* Distillation, pruning e INT8 como bloqueos.
* Datos sintéticos 3D o generativos por defecto.
* Detectar solo 1 de cada N frames como experimento obligatorio.

Un reclutador mira 30 segundos de vídeo y un README. Prioriza **pocas clases bien reconocidas, un demo fluido y métricas honestas**.

### Disclaimer

El sistema es un proyecto de percepción / Computer Vision. **No es un sistema de ayuda a la conducción (ADAS)** y no debe presentarse como tal.

---

## 1. Desarrollo completamente autónomo

Todo el desarrollo debe realizarse de forma **autónoma y agentic**, minimizando al máximo la intervención por mi parte.

Debes asumir que **no voy a poder darte permisos o confirmaciones manualmente para cada comando que ejecutes**. Por tanto:

* No diseñes el proyecto suponiendo que podrás detenerte continuamente para preguntarme si puedes ejecutar un comando.
* Prioriza herramientas, comandos y procesos **no interactivos**.
* Evita cualquier flujo que dependa de que yo tenga que pulsar "Allow", confirmar una instalación o introducir manualmente parámetros continuamente.
* Cuando existan varias alternativas, elige tú la opción técnicamente más adecuada y continúa con ella.
* Si encuentras un problema de permisos, dependencias, compatibilidad o configuración, intenta resolverlo autónomamente utilizando una alternativa técnicamente razonable en lugar de detener el desarrollo.
* No esperes mi aprobación para pequeñas decisiones de arquitectura, librerías, estructura del proyecto, configuración del entrenamiento o herramientas.
* Solo debes detener el proceso para solicitar mi intervención cuando exista una decisión que sea realmente imposible de resolver de forma autónoma o cuando sea imprescindible una acción física o una credencial que no tengas.
* Nunca supongas que puedes desactivar medidas de seguridad del sistema o saltarte restricciones del entorno. En esos casos, busca una alternativa compatible.

Excepciones reales (sí puedes parar): licencias de datasets incompatibles con un repo público, coste de GPU cloud no autorizado, necesidad de grabar vídeo en carretera, o credenciales que no existan.

El objetivo es que el proyecto pueda avanzar como si estuviera siendo desarrollado por un ingeniero autónomo, dejando al final documentación clara de las decisiones tomadas (`docs/decisions.md` o equivalente).

---

## 2. Investigación ya realizada (punto de partida)

Esta sección resume hallazgos contrastados. Úsala como base. Completa huecos (localizar URLs, comprobar licencias, listar clases exactas) en un time-box corto; no reabras un estudio exhaustivo de “todos los datasets del mundo”.

### 2.1 Situación de los datos

No hay un dataset grande, bien documentado y exclusivamente español que cubra el catálogo fino con miles de ejemplos por clase. El trabajo de verdad no es “encontrar el dataset español perfecto”, sino **definir una taxonomía DGT y mapear fuentes heterogéneas a ella**.

#### Ceit-TSR (validación / robustez, no train principal)

Publicado por Ceit (País Vasco). Imágenes reales desde vehículos.

* 264 imágenes, 418 bounding boxes, 40 vídeos.
* Cámaras y móviles diversos.
* Lluvia, reflejos, suciedad del parabrisas, motion blur, señales lejanas, bajo contraste.
* Categorías gruesas: speed-limit, prohibitory, mandatory, caution, yield, restriction end, más una categoría extra.
* Referencia: artículo *Sensors on the Move…* (Sensors 2021); datos citados en GitHub `oipa/CITS-traffic-alerts` (verificar disponibilidad).

Úsalo principalmente como **validación externa y análisis de robustez**. Es español y difícil; es pequeño y no es fine-grained.

#### DORIE (carretera española, señales agrupadas, objetos pequeños)

*Dataset of Road Infrastructure Elements* (2025). Imágenes desde un vehículo de patrulla en la **A2 (España)**. Zenodo: https://doi.org/10.5281/zenodo.17277466 — paper: Sensors 2025, https://doi.org/10.3390/s25216653

* 938 imágenes anotadas a mano.
* ~6.852 instancias.
* Resolución nativa 5568×4872.
* 10 clases de infraestructura/tráfico, no solo señales.
* Las señales **no** se clasifican de forma individual. Se agrupan (taxonomía tipo Houben / europea):
  * Pro — prohibición
  * Dan — peligro
  * Man — obligación
  * Oth — otras
* Sirve para aprender “hay una señal aquí” y para el problema de **señales pequeñas**, no para distinguir R-301_50 de R-301_70.
* Split espacial por tramos de autovía (hay que respetarlo; no remezclar a lo loco).
* Desbalance fuerte: danger/mandatory tienen pocas instancias frente a guardrail/delineator.

Resultados del paper a **576×640**, mAP50 global:

* YOLO11n ≈ **47,1%**
* YOLO11s ≈ **56,9%**
* YOLO11m ≈ **58,3%**

Las clases de señal difíciles bajan mucho más (p. ej. danger sign ~4,5% mAP50 con YOLO11n a esa resolución). Subir a **1120×1280** mejora de forma muy notable los objetos pequeños y degrada el FPS. **Conclusión para este proyecto:** resolución de entrada y tamaño del modelo importan mucho; un nano a 640 puede ser insuficiente para señales lejanas.

Si se usa DORIE, **filtra a clases de señal** (o úsalo para un detector binario/superclase). No entrenes un detector de guardrails/coches como si fuera el producto.

#### Dataset Roboflow “Spanish traffic signs” (baseline candidato, hay que auditarlo)

Se ha citado un dataset en Roboflow con aproximadamente:

* 1.110 imágenes, 25 clases, bounding boxes, formato YOLO.
* Split ~850 train / 260 val.
* Licencia indicada como Public Domain.
* Clases tipo R-1, R-101, R-301_20 … R-301_120, R-302, R-303, R-304, S-1, S-13, TP-18, etc.

Es atractivo porque ya tiene estructura fine-grained española. **Advertencia:** hay que localizarlo, comprobar origen, calidad de anotación y licencia real. En Roboflow hay muchos datasets de señales mal documentados (a veces de otros países con códigos parecidos). **No construyas todo el proyecto dependiendo exclusivamente de él.** Trátalo como experimento rápido / baseline si supera la auditoría.

#### Mapillary Traffic Sign Dataset (pretraining / transferencia, no distribución alegre)

* ~100k imágenes, ~52k fully annotated, cientos de clases, bounding boxes, múltiples países.
* No es específicamente español.
* Licencia original **CC BY-NC-SA**: cuidado con reutilizar y redistribuir en un portfolio público. Si se usa, documenta la licencia y no asumas uso comercial.

Puede ayudar a que el modelo aprenda el aspecto de una señal en condiciones reales (pretraining o transferencia), no como dataset “español” de marketing.

#### Open Data de Santander

Inventario municipal de señales (localización geográfica e iconos), CC BY 4.0. **No es un dataset fotográfico de detección.** Como mucho, referencia de pictogramas o apoyo a sintéticos. No es train de detección.

#### Otras fuentes europeas / clasificación

Pueden ser útiles para **mapear clases Vienna-compatible** o para un clasificador en crop (GTSRB, GTSDB, BTSD/BTSC, Mixset / daus-lab Spanish Traffic Sign Dataset de clasificación, etc.). Distingue siempre detección (bbox en escena) vs clasificación (recorte). El Mixset español clásico es sobre todo **clasificación**, no un detector de vídeo.

### 2.2 Catálogo oficial español 2025

El 1 de julio de 2025 entró en vigor una actualización del catálogo (Real Decreto 465/2025). Hay señales nuevas, pictogramas modificados y otras eliminadas; la sustitución física es progresiva.

Familias de códigos (órdenes de magnitud, no un recuento que haya que memorizar): P-*, R-*, S-*. No todos los códigos son clases visualmente independientes.

**v1 no cubre el catálogo entero.** El ángulo de portfolio es: detector de señales españolas **alineado al catálogo 2025**, empezando por las clases más frecuentes (~25–40).

**Primera tarea concreta de investigación (antes de entrenar):**

1. Fijar la lista exacta de 25–40 clases (código DGT + nombre en español).
2. Localizar todas las fuentes de datos usables y su licencia.
3. Definir el mapa de fusión de etiquetas (Roboflow / Ceit / DORIE / Europa → taxonomía DGT 2025).

Esa lista y ese mapa determinan casi todo lo demás. Documéntalos.

### 2.3 Arquitectura: no entrenar desde cero

Entrenar una CNN propia desde cero no está justificado. Transfer learning / fine-tuning sobre un detector existente es la vía.

YOLO no es “automáticamente la mejor opción”, pero es la familia más razonable para este alcance (ecosistema, exportación, tracking integrado, tamaños nano/small). RT-DETR u otras arquitecturas pesadas no encajan bien con 4 GB de VRAM salvo evidencia clara.

Ultralytics actual incluye **YOLO26** además de YOLO11. Cifras oficiales aproximadas de YOLO26n (COCO, 640): ~2,4 M parámetros, ~5,5 GFLOPs, mAP50-95 ~40,9, ~38,9 ms CPU ONNX, ~1,7 ms T4 TensorRT. YOLO11n ronda ~2,6 M parámetros y ~6,6 GFLOPs. **Los números COCO no predicen el rendimiento en señales españolas.** Hay que medirlos en *nuestro* dataset.

Razón histórica para tener en cuenta YOLO11n: ecosistemas edge (p. ej. Hailo) maduraron antes con YOLO11. En este proyecto **eso solo informa el tamaño**, porque no vamos a desplegar en Hailo. YOLO11n sigue siendo un baseline excelente por ligereza y ecosistema; YOLO26n es un experimento actual válido.

**No implementes una red desde cero.** Justifícalo en una frase en el README.

### 2.4 Dos arquitecturas a comparar (esto sí es el estudio experimental)

**Arquitectura A — detector multiclass (una etapa)**

Frame → YOLO (nano/small) → bbox + confianza + clase (R-301_50, …).

Más simple. Con muchas clases parecidas y pocos ejemplos, el detector plano puede degradar.

**Arquitectura B — detector genérico + clasificador**

Frame → YOLO detecta `traffic_sign` → crop → clasificador ligero (p. ej. MobileNetV3-Small / EfficientNet-Lite) → clase fina.

Permite crecer en clases sin convertir el detector en un problema de 200 vías. El coste es una segunda red en inferencia (hay que medir FPS en la 1650).

Compara ambas. No decidas de antemano cuál es mejor.

### 2.5 El cuello de botella: señales pequeñas

En 1920×1080 una señal lejana puede ocupar 20–40 px. Al redimensionar a 640×640 casi desaparece. DORIE lo confirma con números.

En v1, como mínimo un ablation de resolución (elige lo que quepa en 4 GB), por ejemplo:

* 640×640 vs 960×960 (1280×1280 solo si la VRAM lo permite con batch 1 / nano).

Mide mAP, FPS, VRAM. El modelo “ganador” es el mejor compromiso en la **1650**, no el de mayor mAP a cualquier coste.

Técnicas opcionales si el recall de objetos pequeños es malo: input más alto, tiling/SAHI en evaluación (puede ser lento), o arquitectura B sobre crops. No conviertas SAHI en el runtime de vídeo si mata el FPS.

### 2.6 Vídeo: tracking

No hagas solo `frame → detector → frame`. Añade tracking (ByteTrack o BoT-SORT; Ultralytics los soporta). Objetivos:

* Mismo ID a lo largo de frames.
* Evitar que la etiqueta parpadee (50 / 70 / 50).
* Demo visualmente profesional.

Detectar cada 2–3 frames y trackear en medio es una optimización **opcional** de v1, no un requisito. Si hay tiempo, un ablation pequeño (cada 1 vs cada 2 frames) en la 1650 está bien.

### 2.7 Datos sintéticos

No asumas que hacen falta. Orden:

1. Augmentation clásica fuerte (mosaic, blur, exposición, perspectiva, lluvia/niebla ligeras).
2. Copy-paste **solo** para clases raras, con evaluación aislada y **nunca** en val/test.
3. SVG-sobre-foto, 3D o difusión: fuera del camino crítico. El domain gap suele hacer daño.

Iconos del catálogo / Santander pueden servir como referencia visual, no como atajo milagroso.

---

## 3. Hardware y tamaño de red (sin placa edge)

### Entrenamiento e inferencia reales

* GPU: **GTX 1650 Laptop, ~4 GB VRAM**.
* Batch pequeño; cuidado con resolución alta.
* Modelos objetivo: **YOLO11n / YOLO26n** como candidatos ligeros; **YOLO11s** como experimento de capacidad. Evita medium/large salvo un smoke test que quepa.

Estimación orientativa de entrenamiento (órdenes de magnitud, no contrato):

* ~1.100 imágenes, 640×640, 100 epochs, nano, batch pequeño: **unas 2–6 h**.
* ~3.000 imágenes: **5–15 h**.
* Subir a 960/1280 dispara tiempo y VRAM.

El coste real del proyecto no es esperar al fit: es datos, mapeo de clases, experimentos, evaluación y el demo de vídeo.

### “Edge” como criterio de diseño, no como laboratorio

Al elegir modelo, pregúntate: ¿esto seguiría siendo razonable en un Jetson Nano/Orin o un Pi + acelerador *si* alguien lo exportara? Si la respuesta es “solo funciona como YOLO11x a 1280 en una 4090”, descártalo.

No hace falta demostrar FPS en esas placas. Basta con:

* parámetros, GFLOPs, tamaño en disco;
* FPS/latencia/VRAM **medidos en la 1650**;
* exportación ONNX (y FP16 si es estable).

---

## 4. Diseño experimental

Metodología reproducible: configs YAML, seeds fijas, registro de métricas (W&B, MLflow o CSV; modo no interactivo).

### Split (regla dura)

**Nunca** hagas split aleatorio de frames del mismo vídeo.

Mal:

```text
video_01 frame 001 train, 002 val, 003 test
```

Bien:

```text
video_01 → TRAIN
video_02 → VAL
video_03 → TEST
```

Mejor aún: partir por **ruta / viaje / secuencia**. Frames consecutivos son casi idénticos; un split por frame infla el mAP y miente.

Si un dataset ya trae split, respétalo y documenta si hay riesgo de fuga.

### Experimentos de v1 (3–5, no una matriz combinatoria)

1. **Baseline:** YOLO11n multiclass fine-tuned (y, si es barato, el mismo nano pretrained sin fine-tune como suelo).
2. **Capacidad:** YOLO11s multiclass.
3. **Arquitectura actual ligera:** YOLO26n multiclass.
4. **Dos etapas:** YOLO11n (`traffic_sign`) + clasificador ligero.
5. **Resolución:** el mejor de los anteriores a 640 vs una resolución mayor que quepa en 4 GB.

Opcional si hay margen: con/sin tracking en métricas de vídeo; ONNX/FP16 vs PyTorch.

No compares 8 detectores distintos ni datasets enteros sin mapeo de clases. La historia es: dataset mapeado → modelos ligeros → objetos pequeños → vídeo con tracking → exportación.

### Métricas a publicar

Detección (no “accuracy 95%”):

* Precision, Recall, mAP50, mAP50-95.
* AP por clase y matriz de confusión.
* Análisis por tamaño de bbox (pequeñas / medianas / grandes) si es viable.

Eficiencia, **siempre en GTX 1650 Laptop**:

* FPS, latencia por frame, VRAM, tamaño del modelo, parámetros, GFLOPs.
* PyTorch vs ONNX vs FP16 cuando exista comparación real.

Vídeo:

* FPS real del pipeline (detección + tracking + overlay).
* Estabilidad cualitativa (parpadeo de clase, IDs).
* Fallos: oclusión, noche, lluvia, señales lejanas, varias señales a la vez.

### Artefactos

Datasets y pesos no caben en GitHub a lo bruto. Planifica Hugging Face / Git LFS / DVC o instrucciones de descarga. No subas secretos.

---

## 5. Estimación del esfuerzo

Diferencia siempre: tiempo de GPU, tiempo de agente, tiempo humano (grabar vídeo, credenciales).

Orden de magnitud para una v1 seria, **sin** dataset masivo propio ni placa edge:

* Investigación residual + taxonomía + mapa de etiquetas: 4–8 h.
* Entorno, descarga, limpieza, conversión: 8–20 h.
* Baseline + 3–5 experimentos: 20–80 h de GPU (en 1650, a menudo en segundo plano) y 10–20 h de análisis.
* Vídeo + tracking + overlay: 5–10 h.
* ONNX/FP16 + evaluación: 4–8 h.
* README, figuras, demo, LinkedIn: 8–15 h.

Total humano/agente orientativo de v1: **unas 60–90 h**, no 130 h con anotación masiva y Jetson. Si el dataset propio grande se cuela, el proyecto se infla: **no lo dejes colarse**.

---

## 6. Desarrollo del proyecto

Una vez cerradas taxonomía y fuentes, implementa. Mínimo:

* Estructura de proyecto limpia (no un notebook suelto).
* Código de entrenamiento y evaluación.
* Gestión/configuración de datasets y **mapa de clases**.
* Scripts reproducibles no interactivos (`train`, `eval`, `infer-video`).
* Inferencia sobre imágenes y sobre vídeo.
* Bounding boxes + nombre de señal en español + confianza.
* Tracking en vídeo.
* Configuración por archivos/parámetros.
* Registro de métricas y checkpoints.
* Documentación de decisiones.
* Overlay de FPS en el vídeo de demo si no estorba.

La inferencia final debe tomar un vídeo real de conducción y producir otro vídeo con las detecciones. Si no hay vídeo propio, usa uno con licencia clara (o un recorte de test) y documenta la fuente.

Nombres en pantalla: **español + código** (p. ej. `R-301 50 — Velocidad máxima`), no solo IDs opacos.

---

## 7. Optimización para inferencia

Sobre la **GTX 1650**, cuando el modelo sea funcional:

* Exportar ONNX.
* Probar FP16 si es estable y mide precisión vs FPS.
* INT8 solo si puedes calibrar y medir la caída de mAP **en esta GPU**. Si no, no lo finjas.

Compara antes/después: precisión, FPS, latencia, memoria, tamaño. No optimices solo para el número de megabytes.

No escribas un pipeline TensorRT-Jetson ni recetas Hailo HEF como si se hubieran ejecutado.

---

## 8. Robustez

Prueba fuera de las imágenes “bonitas” del train:

* Señales lejanas y pequeñas.
* Parcialmente ocultas.
* Mala iluminación, contraluz, noche.
* Lluvia, desenfoque, movimiento de cámara.
* Varios ángulos y varias señales a la vez.

Ceit-TSR es especialmente útil aquí. Documenta fallos con ejemplos visuales (aciertos **y** errores). Las señales pequeñas son el fallo esperado: trátalo como resultado, no como sorpresa.

---

## 9. Resultado final orientado a portfolio

No terminar en un notebook. El repo debe parecer ingeniería real.

* Código limpio.
* README profesional: problema, taxonomía DGT 2025, datasets y licencias, arquitectura, métricas, limitaciones, cómo reproducir con un subset pequeño.
* Comparación de los experimentos de la sección 4.
* Resultados de ONNX/FP16 en la 1650.
* Ejemplos visuales y vídeo demostrativo.
* `docs/decisions.md` con las 5 decisiones (dataset, taxonomía, modelo, resolución, optimización).
* Frase explícita: entrenamiento e inferencia medidos en **GTX 1650 Laptop**; el tamaño de red se eligió pensando en un hipotético despliegue edge **no validado**.

Historia técnica que debe poder contarse en una entrevista:

```text
Dataset español incompleto
    → taxonomía DGT 2025 (25–40 clases)
    → mapeo / fusión de fuentes
    → fine-grained detection (y/o detector + clasificador)
    → comparación de modelos ligeros
    → objetos pequeños / resolución
    → tracking temporal
    → ONNX/FP16 en GTX 1650
    → vídeo real
```

---

## 10. Post de LinkedIn

Material final, no una fase del mismo tamaño que el modelo. Vídeo corto (aprox. 30–45 s):

* Carretera española (o europea claramente presentada si no hay grabación propia).
* Cajas, nombre de señal, confianza.
* Varias señales si es posible; una escena difícil (lejana / lluvia / oclusión).
* FPS/latencia **de la 1650**, si aporta.
* No fingir un Jetson en pantalla.

El post: problema, tecnologías, dataset, arquitectura y por qué, resultados, optimizaciones reales, limitaciones, trabajo futuro (incluido “no se desplegó aún en placa edge”).

---

## 11. Criterio general de decisión

No elijas una tecnología solo porque sea popular.

Para cada decisión importante:

**valor técnico + rendimiento en GTX 1650 + VRAM + dificultad + mantenibilidad + tamaño de red compatible con un hipotético edge + valor para portfolio.**

Demostrar: Computer Vision, Deep Learning, data engineering (taxonomía y splits), experimentación, optimización de inferencia, software engineering. **Embedded AI se demuestra eligiendo un modelo desplegable, no pasando por una placa que no existe.**

---

## 12. Entregables finales

1. Repositorio completo.
2. Datasets utilizados y procedimiento reproducible para obtenerlos (más mapa de clases).
3. Código de entrenamiento.
4. Código de evaluación.
5. Modelo entrenado.
6. Modelo exportado para inferencia (ONNX y/o FP16) cuando sea posible.
7. Inferencia sobre vídeo con tracking.
8. Métricas y resultados (incluyendo FPS en GTX 1650).
9. Comparación de experimentos.
10. README profesional.
11. Vídeo demostrativo.
12. Borrador del post de LinkedIn.
13. Conclusiones: qué funcionó, qué no, qué haría una v2 (dataset propio, placa edge, más clases, INT8, etc.).

---

## 13. Regla importante durante todo el desarrollo

No ejecutes este documento como una checklist ciega.

Hay **decisiones ya tomadas** (hardware real = GTX 1650; no placa edge; no red desde cero; v1 de 25–40 clases; tracking; no dataset masivo propio como bloqueo). Hay **hipótesis a validar** (qué dataset Roboflow es usable, A vs B, 640 vs 960, YOLO11n vs YOLO26n).

Si descubres una fuente, mapeo o modelo mejor, puedes sustituir la propuesta **siempre que lo documentes y lo midas**. No sustituyas el alcance: no conviertas v1 en “anotar 8.000 imágenes” ni en “comprar un Jetson”.

El objetivo final no es solo “hacer un detector de señales”, sino un proyecto completo de Computer Vision que demuestre capacidades de **AI/ML + Software Engineering**, ejecutable y medible en el hardware que realmente tenemos.
