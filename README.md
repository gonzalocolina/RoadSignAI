# RoadSignAI

Detector y clasificador de señales de tráfico **alineado con el catálogo oficial DGT 2025** (Real Decreto 465/2025). Diseñado para procesar secuencias de vídeo de *dashcam* o imágenes estáticas, generando detecciones con recuadros delimitadores (*bounding boxes*), código oficial DGT, denominación en español, nivel de confianza y seguimiento temporal de identificadores estables.

> **Aviso de alcance:** Este es un proyecto de visión por computador y percepción para portfolio técnico y experimentación. **No es un sistema ADAS** ni está validado para control vehicular o conducción autónoma crítica.

El proyecto nació evaluando arquitecturas YOLO compactas en una GPU modesta (**NVIDIA GeForce GTX 1650 Laptop, ~4 GB VRAM**) para demostrar viabilidad en hardware restringido. La evolución posterior y los modelos aumentados actuales (`yolo11s_mc_aug*`) se desarrollaron y entrenaron sobre una **iGPU AMD Radeon 680M con ROCm**, donde los pesos v1 (`yolo11s_mc_640`) dan exactamente el mismo mAP en test que en CUDA (ver [docs/results.md](docs/results.md#verificación-en-rocm-radeon-680m)).

---

## Resultados Destacados

El mejor detector actual es **`yolo11s_mc_aug_dfg`** (YOLO11s a 640 px, 40 clases), y el mejor resultado se obtiene añadiéndole el **lector de límites de velocidad** (`--speed-reader`): un MobileNetV3-Small a 96 px que vuelve a leer el número de cada caja R-301. Métricas mAP50 con intervalos de confianza al 95 % obtenidos mediante 1.000 remuestreos bootstrap a nivel de imagen:

| Conjunto de Test | v1 `yolo11s_mc_640` (36 clases) | `yolo11s_mc_aug` (40 clases) | `yolo11s_mc_aug_dfg` (40 clases) | **`yolo11s_mc_aug_dfg` + lector** |
|---|---:|---:|---:|---:|
| **GTSDB** (Alemania, 300 img, 349 cajas) | 0.626 [0.598, 0.709] | 0.828 [0.792, 0.895] | 0.884 [0.859, 0.950] | **0.897** [0.873, 0.964] |
| **UAH** (España real, 221 img, 329 cajas) | 0.298\* [0.270, 0.380] | 0.740 [0.691, 0.813] | 0.795 [0.747, 0.847] | **0.899** [0.859, 0.947] |

\* v1 no tiene R-301 90/40, S-13 ni R-303: se evalúa sobre 299 de las 329 cajas.

- **mAP50-95:** `yolo11s_mc_aug_dfg` 0.768 en GTSDB y 0.639 en UAH; con el lector, 0.780 y 0.727.
- **Diferencias pareadas:** DFG frente a `yolo11s_mc_aug`: +0.061 [+0.021, +0.106] en GTSDB y +0.047 [−0.002, +0.094] en UAH. Lector frente al detector solo: +0.013 [+0.002, +0.027] en GTSDB y +0.104 [+0.077, +0.135] en UAH. *(Los pesos con DFG, incluido el lector, que usa recortes DFG, son solo para uso no comercial: CC BY-NC-SA 4.0.)*
- **Vídeo de extremo a extremo (AMD Radeon 680M, inferencia a 960 px):** tracking BoT-SORT + ReID y overlay a **13–19 FPS en 1080p** y **17–23 FPS en 480p** (varía entre sesiones). El lector añade ~6 ms por fotograma con algún R-301.
- **Comparativa v1 en GTX 1650 (GTSDB, 36 clases):** YOLO11s (0.626 mAP50 / 73 FPS FP32) superó holgadamente a YOLO11n (0.417 / 117 FPS) y a YOLO26n (0.406 / 110 FPS). La resolución a 960 px (`yolo11n_mc_960`, 0.454 / 81 FPS) mejoró el AP de objetos pequeños (de 0.331 a 0.407), aunque sin alcanzar la precisión global de `yolo11s`.

Más detalles de benchmarking y análisis en [docs/results.md](docs/results.md) y [docs/decisions.md](docs/decisions.md).

---

## Evolución e Hitos Técnicos

```text
Fase 1: Baseline v1 (36 clases, GTX 1650)
  ├── Adopción de códigos DGT 2025 y mapeo reproducible desde GTSDB / GTSRB
  ├── Benchmarking: YOLO11n vs YOLO11s vs YOLO26n vs resolución 960 px
  ├── Evaluación de arquitectura en dos etapas (detector genérico + clasificador MobileNetV3)
  └── ByteTrack + overlay, export ONNX, FP32 vs FP16

Fase 2: Auditoría profunda de datos
  ├── Detección de fuga de datos (data leakage): GTSRB comparte fotogramas con el test de GTSDB
  ├── Detección de falsos negativos en train: 40 señales descartadas sin etiquetar enseñaban fondo
  └── Corrección de códigos y pictogramas mal asignados (R-402, R-502, P-14b, P-17a)

Fase 3: Expansión de catálogo (40 clases) y aumento de datos
  ├── Inpainting de señales de clases descartadas en train/val de GTSDB
  ├── Etiquetado manual de 580 fotografías españolas de la UAH (primer test español)
  ├── Incorporación de DFG (Eslovenia, fotos reales) con mapeo normativo
  ├── Generación sintética realista: SVG vectoriales de Commons con postes, perspectiva y fondos viales
  └── Inclusión de clases críticas españolas: R-301 90, R-301 40, S-13 y R-303

Fase 4: Pipeline de vídeo robusto
  ├── Seguimiento multiobjeto con BoT-SORT y embeddings ReID
  ├── Suavizado temporal inteligente: votación ponderada por confianza en la trayectoria
  ├── Progresión jerárquica de etiquetas: familia funcional → código DGT → clase específica
  └── Sin estelas fantasma ni cajas duplicadas; el HUD muestra solo el FPS

Fase 5: Lector de límites de velocidad
  └── MobileNetV3-Small re-lee el número de cada R-301 (UAH mAP50 0.795 → 0.899)
```

Para consultar el registro completo de la auditoría y cambios aplicados, ver [docs/dataset_audit.md](docs/dataset_audit.md).

---

## Taxonomía DGT 2025 (40 Clases)

El proyecto utiliza la nomenclatura oficial actualizada por el **Real Decreto 465/2025** (por ejemplo, prohibición de adelantar como **R-305**, sustituyendo la antigua referencia R-302, y glorieta como **R-402**).

Las clases están estructuradas en familias funcionales:
- **Prioridad:** R-1 (Ceda el paso), R-2 (Stop), R-3 (Calzada con prioridad).
- **Prohibición y restricción:** R-100, R-101, R-301 (límites de 20 a 120 km/h, incluyendo 40 y 90), R-303 (giro izquierda prohibido), R-305, R-306.
- **Peligro:** P-1 (Intersección con prioridad), P-3 (Semáforos), P-13a/b (Curvas peligrosas), P-14b, P-15, P-17a, P-18 (Obras), P-19, P-20a (Peatones), P-21a (Niños), P-22b (Ciclistas), P-50 (Otros peligros).
- **Obligación:** R-400 (sentido obligatorio: derecha, izquierda, frente), R-401 (paso obligatorio derecha), R-402 (sentido obligatorio glorieta).
- **Indicación:** S-13 (Paso para peatones).
- **Fin de prohibición:** R-500 (Fin de prohibiciones), R-501 80, R-502 (Fin de prohibición de adelantar).

> **Compatibilidad de identificadores:** Los IDs 0 a 35 conservan estricta retrocompatibilidad con los modelos iniciales de v1. Las clases añadidas posteriormente ocupan los IDs 36 (`R-301_90`), 37 (`R-301_40`), 38 (`S-13`) y 39 (`R-303`).

Tabla completa y mapeos en [docs/taxonomy.md](docs/taxonomy.md) y [configs/taxonomy.yaml](configs/taxonomy.yaml).

---

## Datasets y Auditoría

Las imágenes originales y datasets no se almacenan en el repositorio Git. Las descargas y conversiones se gestionan de forma reproducible mediante el CLI de la herramienta (ver [docs/datasets.md](docs/datasets.md)).

| Dataset | Rol en el Proyecto | Imágenes / Instancias | Licencia / Observaciones |
|---|---|---|---|
| **GTSDB** (Alemania) | Detección (Train / Val / Test oficial) | 900 imágenes | Benchmark académico. Split por bloques contiguos (train 0–499, val 500–599, test 600–899), nunca aleatorio |
| **GTSRB** (Alemania) | Clasificador de recortes (arquitectura 2-stage) | ~36.000 recortes (~1.200 señales físicas) | Benchmark académico. **Contaminado** con el test de GTSDB |
| **UAH** (España) | Train y **Test español de referencia** | 580 imágenes (742 cajas) | GRAM Traffic Signs (Universidad de Alcalá), publicado sin anotaciones; etiquetado a mano en este proyecto. Sin licencia publicada: uso académico, citar |
| **DFG** (Eslovenia) | Train y ampliación de validación (DFG test entra en val) | 6.957 imágenes | 30 clases mapeadas a mano; licencia CC BY-NC-SA 4.0 (solo uso no comercial) |
| **Sintéticos SVG** | Train (balanceo de clases raras) | 1.363 imágenes (3.724 cajas, incluidas las reales del fondo GTSDB) | SVG de Commons pegados sobre fotos de GTSDB train con perspectiva y poste; cada clase se completa hasta 60 instancias |

### Lecciones clave de la auditoría de datos:
1. **Fuga de datos (Data Leakage) en dos etapas:** El clasificador MobileNetV3 entrenado con GTSRB clasificó bien el 99.1 % de los recortes emparejados de GTSDB test, con un recall de extremo a extremo de 0.951. Sin embargo, la auditoría demostró que GTSRB contiene las mismas señales físicas que el test de GTSDB (mismo poste, iluminación y fondo). El resultado está inflado y no debe compararse directamente con los modelos de detección de un solo paso ([detalles en auditoría](docs/dataset_audit.md#gtsrb-y-gtsdb-test-comparten-señales)).
2. **Eliminación de falsos negativos en entrenamiento:** 40 señales de GTSDB de clases excluidas de la taxonomía (hielo, animales, paso obligatorio a la izquierda, etc.) estaban sin etiquetar y enseñaban al modelo que esos objetos eran fondo. Se borraron mediante *inpainting* en train/val (el test no se toca).

---

## Instalación y Entorno

### Requisitos
- Python 3.10 o superior.
- Aceleración por hardware: GPU NVIDIA con CUDA o APU/GPU AMD con ROCm.
- Espacio en disco aproximado: ~8 GB para datasets procesados base (~9 GB adicionales si se usa el entorno ROCm).

### 1. Clonar e instalar en modo editable

```bash
git clone https://github.com/gonzalocolina/RoadSignAI.git
cd RoadSignAI

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

### 2. Dependencias según el hardware

#### Opción A: AMD ROCm (ej. Radeon 680M / RDNA2)
```bash
# La rueda ROCm ocupa varios GB: si /tmp es tmpfs, descomprime en disco
TMPDIR=$HOME/.cache/pip-tmp pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.2
pip install -e ".[dev]"

# El usuario debe pertenecer al grupo 'render' para acceder a /dev/kfd:
# sudo usermod -aG render $USER (requiere reiniciar sesión o ejecutar con: sg render -c "...")
```
> **Ajustes automáticos para AMD:** `roadsignai` fija `HSA_OVERRIDE_GFX_VERSION=10.3.0` en GPUs RDNA2 gfx1031–gfx1036 (la 680M es gfx1035; sin él, torch hace segfault), desactiva SDMA en APUs (`HSA_ENABLE_SDMA=0`: el anillo sdma0 se colgaba y el reset de la GPU mataba el proceso) y arranca los workers del dataloader con `forkserver` (con `fork` tras iniciar HIP, el primer batch tarda 2–4 min). PyTorch ROCm usa la API `torch.cuda`, así que `device: 0` no cambia. Guía completa en [docs/rocm.md](docs/rocm.md).

#### Opción B: NVIDIA CUDA (ej. GTX 1650)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"
```

---

## Guía Rápida de Uso

El paquete expone el comando de consola `roadsignai` (equivalente a `python -m roadsignai.cli`).

### 1. Inferencia rápida

Los pesos de 40 clases y el lector no se versionan (ver [Modelos y Pesos](#modelos-y-pesos-disponibles)); sin entrenarlos, usar `weights/yolo11s_mc_640.pt` (v1, 36 clases).

#### En vídeo con tracking y suavizado temporal:
```bash
roadsignai infer-video \
  --source ruta/al/video.mp4 \
  --weights weights/yolo11s_mc_aug_dfg_640.pt \
  --speed-reader weights/speed_reader.pt \
  --imgsz 960 \
  --output outputs/videos/salida_trackeada.mp4
```

#### En imagen estática:
```bash
roadsignai infer-image \
  --source ruta/a/la/imagen.jpg \
  --weights weights/yolo11s_mc_aug_640.pt \
  --imgsz 960 \
  --output outputs/deteccion.jpg
```

### 2. Flujo de datos y preparación

```bash
# 1. Descargar datasets públicos principales y UAH español
roadsignai download gtsdb gtsrb uah

# 2. Procesar etiquetas, aplicar inpainting y generar splits normalizados
roadsignai prepare

# 3. Generar instancias sintéticas de clases minoritarias con SVG de DGT
roadsignai synthesize --target-per-class 60

# (Opcional) Si se dispone de DFG (CC BY-NC-SA):
roadsignai download dfg
roadsignai prepare --dfg
```

### 3. Entrenamiento y validación

```bash
# (Opcional, en AMD ROCm) Calibrar kernels de convolución con MIOpen (+16 % velocidad):
roadsignai tune-gpu --exp yolo11s_mc_aug

# Entrenar modelo aumentado (40 clases DGT):
roadsignai train --exp yolo11s_mc_aug
roadsignai train --exp yolo11s_mc_aug_dfg   # requiere DFG (CC BY-NC-SA)

# Lector de límites de velocidad (recortes R-301 + renders del catálogo):
roadsignai train --exp speed_reader

# Validación cruzada por bloques (6 folds en GTSDB):
roadsignai train --exp yolo11s_mc_aug --folds all
```

### 4. Evaluación y benchmarking

```bash
# Evaluación con bootstrap de 1.000 remuestreos (reporta mAP50 y mAP50-95 con IC 95 %):
roadsignai eval \
  --weights runs/detect/yolo11s_mc_aug/weights/best.pt \
  --split test \
  --bootstrap 1000

# Con el lector de velocidad:
roadsignai eval --weights weights/yolo11s_mc_aug_dfg_640.pt --speed-reader weights/speed_reader.pt --split test

# Medir latencia, FPS y consumo de VRAM en hardware local:
roadsignai bench --weights weights/yolo11s_mc_640.pt --imgsz 640 --fp16

# Exportar modelo a formato ONNX optimizado:
roadsignai export --weights weights/yolo11s_mc_aug_640.pt --imgsz 640
```

---

## Modelos y Pesos Disponibles

Los pesos v1 (`.pt`, `.onnx`) se versionan en [`weights/`](weights/). Los de 40 clases y el lector **no se versionan** (`*.pt` está en `.gitignore`); se regeneran con `roadsignai train`.

| Archivo | Clases | Descripción | mAP50 (GTSDB / UAH) |
|---|---:|---|---:|
| `yolo11s_mc_aug_dfg_640.pt` | 40 | Mejor detector (GTSDB + UAH + Sintéticos + DFG). *Uso no comercial*. No versionado. | **0.884** / **0.795** |
| `speed_reader.pt` | 10 velocidades | Lector de R-301 (MobileNetV3-Small, 96 px) para `--speed-reader`. *Uso no comercial*. No versionado. | con el anterior: **0.897** / **0.899** |
| `yolo11s_mc_aug_640.pt` | 40 | Modelo aumentado sin DFG (GTSDB + UAH + Sintéticos). No versionado. | 0.828 / 0.740 |
| `yolo11s_mc_640.pt` | 36 | Baseline v1 entrenado en GTSDB. | 0.626 / 0.298\* |
| `yolo11n_mc_640.pt` | 36 | Versión nano v1 para alta velocidad (117 FPS en GTX 1650). | 0.417 / — |
| `yolo11n_mc_960.pt` | 36 | Versión nano v1 a 960 px (mayor resolución para señales lejanas). | 0.454 / — |
| `yolo26n_mc_640.pt` | 36 | Experimento de arquitectura YOLO26n. | 0.406 / — |
| `yolo11n_generic_640.pt` | 1 | Detector de señal genérica (`traffic_sign`). | 0.974 (localización, GTSDB) |
| `classifier_mnv3.pt` | 36 | Clasificador de recortes MobileNetV3-Small. | 98.0 % acc en GTSRB |

Para más detalles sobre los pesos y las versiones exportadas a ONNX, consultar [weights/README.md](weights/README.md).

---

## Estructura del Repositorio

```text
RoadSignAI/
├── configs/               # Especificaciones YAML de taxonomía, datos, trackers y experimentos
│   ├── data/              # Fuentes, correcciones de etiquetas y yaml de datasets
│   ├── experiments/       # Hiperparámetros de cada experimento de entrenamiento
│   ├── trackers/          # Parámetros de BoT-SORT con ReID
│   └── taxonomy.yaml      # Mapeo normativo oficial de las 40 clases DGT 2025
├── docs/                  # Documentación técnica en profundidad
│   ├── dataset_audit.md   # Auditoría de fuentes, correcciones e investigación de fuga
│   ├── datasets.md        # Guía paso a paso de descarga y procesado de datos
│   ├── decisions.md       # Justificación de decisiones de diseño y arquitectura
│   ├── results.md         # Tablas exhaustivas de métricas, benchmarks e intervalos
│   ├── rocm.md            # Guía de configuración y optimización para AMD ROCm
│   └── taxonomy.md        # Catálogo detallado de clases y códigos DGT
├── outputs/               # Salidas de evaluación, métricas (JSON), vídeos y figuras
├── scripts/               # Scripts auxiliares para pipelines no interactivos y auditoría
├── src/roadsignai/        # Código fuente modular del paquete Python
│   ├── data/              # Ingesta, inpainting, parsing, síntesis vectorial y conversiones
│   ├── eval/              # Evaluación con bootstrap de remuestreo e intervalos al 95 %
│   ├── infer/             # Inferencia sobre imagen/vídeo, lector de velocidad, suavizado temporal y overlay
│   ├── training/          # Entrenamiento de detectores, clasificador y lector; validación cruzada
│   └── cli.py             # Interfaz de línea de comandos unificada
├── tests/                 # Tests (calidad del dataset, taxonomía, sintéticos, tracking, lector, ROCm); corren sin torch
└── weights/               # Pesos v1 y exportaciones ONNX
```

---

## Limitaciones y Trabajo Futuro

- **Números en señales R-301:** Sin el lector, el detector confundía números incluso en señales grandes (80→60, 30→50, 90→50; en UAH 30, 80, 90 y 100 quedaban por debajo de 0.5 AP50). Con el lector, el número es correcto en el 94 % de las cajas R-301 de UAH test (98 % en GTSDB). R-301 90 tiene **una** caja real en train; el resto son renders del catálogo. El detector se entrenó con un 90 de catálogo dibujado con otra tipografía y aún llama 60 (o R-305 de lejos) a los 90 reales; el lector lo corrige. En vídeo de 480p, las señales de menos de 30 px (en 1080p, de menos de 20 px) siguen siendo poco fiables.
- **Señales lejanas:** a 640 px, las señales muy pequeñas fallan; el vídeo infiere a 960 px por eso.
- **Tamaño del conjunto de test español:** El conjunto UAH (221 imágenes, 329 instancias) es valioso para validar la adaptación a entorno nacional, pero su volumen es moderado y comparte condiciones de captura entre train y test. Un paso futuro natural consiste en etiquetar secuencias independientes de dashcam en autopista y entorno urbano nacional.
- **Test pequeño:** 14 de 31 clases con ≤ 5 instancias en GTSDB test y 16 de 35 en UAH. Usar `--bootstrap` antes de comparar modelos.
- **Cobertura del catálogo:** Las 40 clases son señales frecuentes compatibles con la Convención de Viena, no el catálogo DGT completo. Las señales fuera de la taxonomía (p. ej. glorieta P-4) se fuerzan a la clase más parecida.
- **Sin hardware embebido:** el tamaño de red se eligió pensando en un despliegue edge, pero no hay mediciones en Jetson, Raspberry Pi ni Hailo.
- **Condiciones adversas:** No se ha medido por separado con lluvia, niebla ni de noche.

---

## Licencia y Agradecimientos

- El código y la lógica de este repositorio se distribuyen bajo licencia **MIT** (ver [LICENSE](LICENSE)).
- Los modelos que incorporan datos del dataset DFG (`*dfg*`) están sujetos a la licencia **CC BY-NC-SA 4.0** (estrictamente no comercial).
- Los pictogramas SVG proceden de Wikimedia Commons bajo licencias libres y de dominio público. Atribuciones detalladas en [CREDITS.md](CREDITS.md).
