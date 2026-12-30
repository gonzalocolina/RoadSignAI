# RoadSignAI

**RoadSignAI** es una herramienta de visión por computador para detectar y seguir señales de tráfico en vídeos e imágenes grabados desde un coche, identificándolas con su **código oficial de la DGT (catálogo 2025, Real Decreto 465/2025)** y su **nombre en español**.

<p align="center">
  <img src="docs/demo.gif" alt="Dos trozos de una autovía al atardecer, con las señales recuadradas" width="100%">
</p>

> En [docs/demo.mp4](docs/demo.mp4) tienes el clip completo con más calidad. Son dos tramos de autovía al atardecer (1080p, inferencia a 1280 px) procesados a unos 20 FPS en una GPU integrada Radeon 680M: el sistema detecta cada señal, mantiene su etiqueta estable entre fotogramas para evitar parpadeos y usa un segundo modelo especializado para leer el número de los límites de velocidad.

---

## ¿Qué problema resuelve y para qué sirve?

Si alguna vez has intentado entrenar o probar un detector de señales pensado para España, te encuentras con el mismo muro: casi todos los datasets públicos usan códigos alemanes (GTSDB/GTSRB), eslovenos (DFG) o una única etiqueta genérica (`traffic_sign`), y no hay un conjunto de datos grande, público y bien anotado con el catálogo vigente de la DGT (donde, por ejemplo, el adelantamiento prohibido es `R-305`, no el `R-302` antiguo).

RoadSignAI nace para cubrir ese hueco y sirve principalmente para tres cosas:

- **Analizar grabaciones de carretera (dashcam) y fotografías:** pasas un vídeo o una imagen y obtienes las señales recuadradas con su código DGT (`R-301 80`, `P-18`, `R-1`...), su significado en español, su nivel de confianza y un seguimiento temporal que estabiliza la lectura mientras avanzas.
- **Tener un banco de pruebas reproducible en hardware normal:** todo el flujo —descarga y conversión de datasets, generación de señales sintéticas, entrenamiento, evaluación con intervalos de confianza y exportación a ONNX— está pensado y medido para funcionar en GPUs domésticas de portátil (probado en una **NVIDIA GTX 1650 de 4 GB** y en una **AMD Radeon 680M** integrada), sin depender de servidores ni placas dedicadas.
- **Construir y depurar datasets propios de señales españolas:** incluye utilidades para generar ejemplos sintéticos realistas a partir de los pictogramas SVG oficiales, extraer fotogramas de tus propios vídeos para etiquetar casos difíciles y minar detecciones fiables en carretera.

> **Importante:** este proyecto es una herramienta de análisis offline, experimentación y aprendizaje. **No es un sistema ADAS** ni está pensado o validado para asistir en la conducción real.

---

## Cómo funciona por dentro

El proyecto combina varias piezas diseñadas para compensar la falta de datos españoles reales:

1. **Taxonomía DGT 2025 (41 clases):** un mapeo reproducible (`configs/taxonomy.yaml`) que traduce señales europeas compatibles con la Convención de Viena a 41 clases frecuentes en España: límites de velocidad (`R-301` de 20 a 120), prioridad (`R-1`, `R-2`, `R-3`), prohibiciones (`R-100`, `R-101`, `R-303`, `R-305`, `R-306`), advertencias de peligro (`P-1`, `P-3`, `P-4`, `P-13a/b`, `P-14b`, `P-15`, `P-17a`, `P-18`, `P-19`, `P-20a`, `P-21a`, `P-22b`, `P-50`), obligaciones (`R-400`, `R-401`, `R-402`), fin de prohibición (`R-500`, `R-501_80`, `R-502`) e indicación (`S-13`).
2. **Detector principal (`YOLO11s`):** localiza las señales en la escena y asigna su clase DGT. En el repositorio también se comparan alternativas más ligeras (`YOLO11n`, `YOLO26n`) y un enfoque en dos etapas.
3. **Lector específico de límites de velocidad (`--speed-reader`):** en carreteras españolas el detector suele encontrar bien las señales `R-301`, pero la tipografía más redonda o el fondo amarillo de las señales de obras hacen que confunda números parecidos (por ejemplo `80` con `60` o `30` con `50`). Para resolverlo, un segundo modelo ligero (`MobileNetV3-Small` a 96 px) relee el número directamente sobre el recorte original de alta resolución.
4. **Seguimiento temporal en vídeo:** usa **BoT-SORT** junto con una votación ponderada por confianza a lo largo del recorrido de cada señal, reduciendo falsos parpadeos y cambios bruscos de etiqueta.
5. **Datos reales + sintéticos:** además de GTSDB y de las fotos españolas de la Universidad de Alcalá (UAH, etiquetadas dentro de este proyecto), genera imágenes sintéticas pegando los SVG reales del catálogo español sobre fotos de carretera con perspectiva, poste, sombras, desenfoque y tamaños realistas. Tienen un peso muy importante en el entrenamiento: suponen el **61 % de las imágenes** del conjunto base aumentado (1363 de 2222, clave para cubrir clases raras o señales como `R-301 90`).

---

## Probarlo en tu equipo

Necesitas **Python 3.10 o superior** y una GPU **NVIDIA** (si usas una gráfica **AMD con ROCm**, revisa primero las indicaciones de [docs/rocm.md](docs/rocm.md)).

### 1. Instalación

```bash
git clone https://github.com/gonzalocolina/RoadSignAI.git
cd RoadSignAI
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

### 2. Ejecutar sobre un vídeo o una imagen

El repositorio ya incluye directamente el mejor modelo del proyecto (el mismo que ves en el vídeo de arriba), listo para usar nada más clonar sin tener que descargar datasets ni entrenar nada. El detector y el lector quedan aquí:

- [weights/yolo11s_mc_aug_dfg_640.pt](weights/yolo11s_mc_aug_dfg_640.pt) (19 MB)
- [weights/speed_reader.pt](weights/speed_reader.pt) (6 MB)

El repositorio se publica bajo **AGPL-3.0** ([LICENSE](LICENSE)): el detector es un fine-tuning de YOLO11 y el paquete depende de Ultralytics. Esos dos pesos llevan además **CC BY-NC-SA 4.0** por el dataset DFG (atribución obligatoria, sin uso comercial). El aviso está en [weights/LICENCIA-DFG.md](weights/LICENCIA-DFG.md).

Para analizar un vídeo con seguimiento temporal y lectura reforzada de límites de velocidad:

```bash
roadsignai infer-video \
  --source tu_video.mp4 \
  --weights weights/yolo11s_mc_aug_dfg_640.pt \
  --speed-reader weights/speed_reader.pt \
  --imgsz 1280
```

Por defecto, el vídeo anotado se guarda en `outputs/videos/`. Si quieres probarlo sobre una fotografía suelta, puedes usar el detector directamente con:

```bash
roadsignai infer-image \
  --source foto.jpg \
  --weights weights/yolo11s_mc_aug_dfg_640.pt
```

La imagen resultante se guarda en `outputs/figures/`.

### ¿Qué diferencia hay respecto al resto de pesos de `weights/`?

- **`weights/yolo11s_mc_aug_dfg_640.pt` + `weights/speed_reader.pt` (recomendado, el de la demo):** cubre las **41 clases** DGT 2025, combina GTSDB, las fotos españolas de UAH, datos sintéticos, el dataset DFG y el lector específico de velocidades. Alcanza **0,914 mAP50** en el test alemán (GTSDB) y **0,896 mAP50** en el español (UAH). Uso no comercial: [weights/LICENCIA-DFG.md](weights/LICENCIA-DFG.md).
- **`weights/yolo11s_mc_640.pt` y los demás pesos v1:** son los modelos iniciales de **36 clases** entrenados solo con GTSDB (sin DFG, ni UAH, ni sintéticos). Se conservan en el repo para reproducir la comparativa histórica de [docs/results.md](docs/results.md); en carreteras españolas se quedan en ~0,30 mAP50 y no incluyen clases como `R-301 40`, `R-301 90`, `S-13`, `R-303` o `P-4`.

Si quieres reentrenar cualquiera de ellos por tu cuenta, tienes los pasos completos en [docs/datasets.md](docs/datasets.md).

---

## Limitaciones conocidas

Prefiero dejar claro dónde falla el sistema antes que vender métricas infladas:

- **Señales muy lejanas o pequeñas:** cuando una señal mide menos de ~25 px de alto en el fotograma original, tanto el detector como el lector de velocidad pierden fiabilidad con rapidez.
- **Confusiones puntuales con el asfalto o carteles:** en vídeo, elementos como un `40` pintado sobre el carril pueden llegar a confundirse con una señal circular de límite.
- **Catálogo parcial:** reconoce 41 de las señales más habituales, no todo el catálogo completo de la DGT.
- **Uso no apto para conducción:** no sustituye la atención humana ni cumple los requisitos de fiabilidad ni latencia de un sistema embarcado en vehículo.

---

## Documentación del proyecto

Si quieres entrar en el detalle técnico, las pruebas de rendimiento o cómo se prepararon los datos:

| Documento | Qué encontrarás |
|---|---|
| [docs/taxonomy.md](docs/taxonomy.md) | Lista de las 41 clases DGT 2025, códigos y mapeo desde GTSDB |
| [docs/datasets.md](docs/datasets.md) | Origen de las fotos, descarga, generación sintética y entrenamiento |
| [docs/results.md](docs/results.md) | Métricas completas, intervalos de confianza y benchmarks en GTX 1650 y Radeon 680M |
| [docs/dataset_audit.md](docs/dataset_audit.md) | Auditoría de errores en los datos originales, correcciones y contaminación GTSRB/GTSDB |
| [docs/decisions.md](docs/decisions.md) | Decisiones de diseño y por qué se descartaron ciertas arquitecturas o datasets |
| [docs/rocm.md](docs/rocm.md) | Notas prácticas para entrenar e inferir en GPUs AMD integradas (ROCm) |
| [weights/README.md](weights/README.md) | Detalle de cada archivo de pesos incluido o entrenable |

---

## Licencias y créditos

- **Código y pesos YOLO:** AGPL-3.0 ([LICENSE](LICENSE)), copyright (c) 2026 RoadSignAI. Los `.pt` y `.onnx` de detección son fine-tuning de checkpoints de Ultralytics (YOLO11, YOLO26), publicados bajo AGPL-3.0 o licencia Enterprise.
- **Pesos con DFG:** `weights/yolo11s_mc_aug_dfg_640.pt` y `weights/speed_reader.pt` incorporan el dataset DFG y quedan sujetos además a **CC BY-NC-SA 4.0** (solo uso no comercial, con atribución). `speed_reader.pt` parte de MobileNetV3-Small (torchvision, BSD-3-Clause); la restricción no comercial viene de los recortes de DFG. Ver [weights/LICENCIA-DFG.md](weights/LICENCIA-DFG.md).
- **Pictogramas, fotos de fondo y citas:** detallados con sus autores y licencias en [CREDITS.md](CREDITS.md).
