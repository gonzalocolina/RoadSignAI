# RoadSignAI

Detector de señales de tráfico **alineado al catálogo DGT 2025**. Entrada: vídeo de dashcam o imágenes. Salida: bounding box + nombre en español + código DGT + confianza, con tracking temporal.

**No es un ADAS.** Es un proyecto de percepción / Computer Vision para portfolio.

Entrenamiento e inferencia se miden en una **NVIDIA GeForce GTX 1650 Laptop (~4 GB)**. El tamaño de red (YOLO nano/small) se eligió pensando en un hipotético despliegue edge **no validado**: no hay Jetson, Raspberry Pi ni Hailo en este trabajo.

## Historia técnica

```text
Dataset español incompleto
    → taxonomía DGT 2025 (36 clases)
    → mapeo GTSDB / GTSRB → códigos 2025
    → detector multiclass vs detector + clasificador
    → YOLO11n / YOLO11s / YOLO26n
    → 640 vs 960 (objetos pequeños)
    → ByteTrack + overlay
    → ONNX / FP16 en GTX 1650
    → vídeo
```

## Resultado rápido

Tras entrenar, el overlay muestra por ejemplo `R-301 50 — Velocidad máxima` con la caja, la confianza y el FPS real de esta GPU.

Métricas y comparación: [`docs/results.md`](docs/results.md) y [`outputs/metrics/`](outputs/metrics/). Decisiones: [`docs/decisions.md`](docs/decisions.md).

**Medido en GTX 1650, test GTSDB, 640:** YOLO11n mAP50 **0.417** / **117 FPS**; YOLO11s **0.626** / **73 FPS**; YOLO26n **0.406** / **110 FPS**. Detector genérico (1 clase) mAP50 **0.974**; dos etapas recall **0.95**. FP16 no acelera en esta Turing.

## Taxonomía (36 clases)

No se cubre el catálogo entero. v1 se centra en señales frecuentes Vienna-compatibles con códigos **DGT 2025** (p. ej. adelantamiento prohibido = **R-305**, no el R-302 del catálogo anterior).

Lista completa: [`docs/taxonomy.md`](docs/taxonomy.md) y [`configs/taxonomy.yaml`](configs/taxonomy.yaml).

## Datasets

Las imágenes **no** están en Git. Procedimiento: [`docs/datasets.md`](docs/datasets.md).

| fuente | papel | licencia / nota |
|---|---|---|
| GTSDB | detección fine-grained (train/val/test) | benchmark académico INI / ERDA |
| GTSRB | clasificador de recortes (arquitectura B) | idem |
| DORIE (opcional) | A2 España, superclase, objetos pequeños | Zenodo; 5.5 GB |
| Roboflow “Spanish 25 clases” | **no localizado** en auditoría | no se usa |
| Ceit-TSR | validación difícil española | repo citado = 404 |
| Mapillary MTSD | pretraining | CC BY-NC-SA, fuera de v1 |

Split GTSDB: bloques contiguos por nombre de fichero, **nunca** un split aleatorio de frames del mismo tramo.

```text
train 00000–00499 | val 00500–00599 | test 00600–00899 (oficial)
```

No se entrena una CNN desde cero: fine-tuning de detectores YOLO existentes.

## Requisitos

- Python 3.10+
- GPU: GTX 1650 Laptop 4 GB (CPU solo para pruebas unitarias)
- ~8 GB de disco para GTSDB + GTSRB procesados

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

## Reproducir (subset = GTSDB)

```bash
python -m roadsignai.cli download gtsdb gtsrb
python -m roadsignai.cli prepare
python -m roadsignai.cli train --exp yolo11n_mc_640
python -m roadsignai.cli eval --weights runs/detect/yolo11n_mc_640/weights/best.pt --split test
python -m roadsignai.cli bench --weights runs/detect/yolo11n_mc_640/weights/best.pt --imgsz 640 --fp16
python -m roadsignai.cli export --weights runs/detect/yolo11n_mc_640/weights/best.pt
python -m roadsignai.cli make-demo
python -m roadsignai.cli infer-video \
  --source outputs/videos/gtsdb_test_sequence.mp4 \
  --weights runs/detect/yolo11n_mc_640/weights/best.pt
```

Pipeline completo de los 3–5 experimentos de v1:

```bash
bash scripts/run_v1.sh
```

## Experimentos v1

| id | qué |
|---|---|
| `yolo11n_mc_640` | baseline multiclass nano @ 640 |
| `yolo11s_mc_640` | capacidad small @ 640 |
| `yolo26n_mc_640` | YOLO26n si Ultralytics lo ofrece; si no, fallback documentado |
| `yolo11n_generic_640` + `classifier_mnv3` | detector `traffic_sign` + MobileNetV3-Small |
| `yolo11n_mc_960` | ablation de resolución (batch 2, 4 GB) |

## Estructura

```text
configs/     taxonomía, fuentes, experimentos
src/roadsignai/  train, eval, infer, export
scripts/     pipeline no interactivo
docs/        decisiones, datasets, LinkedIn, conclusiones
tests/       taxonomía, splits, overlay
```

## Limitaciones

- Train principal europeo (pictogramas compatibles), no un dataset masivo propio español.
- Señales lejanas a 640 px: fallo esperado.
- 36 clases, no el catálogo DGT completo.
- Sin mediciones en hardware embebido.

v2 razonable: grabar carretera española, reintentar Ceit-TSR, más clases, INT8 solo si se calibra en esta GPU.
