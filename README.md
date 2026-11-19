# RoadSignAI

Detector de señales de tráfico **alineado al catálogo DGT 2025**. Entrada: vídeo de dashcam o imágenes. Salida: bounding box + nombre en español + código DGT + confianza, con tracking temporal.

**No es un ADAS.** Es un proyecto de percepción / Computer Vision para portfolio.

Los resultados v1 se entrenaron y midieron en una **NVIDIA GeForce GTX 1650 Laptop (~4 GB)**. El entorno actual es una **AMD Radeon 680M integrada con ROCm**; en ella se ha verificado que los pesos v1 dan exactamente las mismas métricas (ver [`docs/results.md`](docs/results.md#verificación-en-rocm-radeon-680m)). El tamaño de red (YOLO nano/small) se eligió pensando en un hipotético despliegue edge **no validado**: no hay Jetson, Raspberry Pi ni Hailo en este trabajo.

## Historia técnica

```text
Dataset español incompleto
    → taxonomía DGT 2025 (36 clases en v1, 38 con R-301 90 y 40)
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

**Medido en GTX 1650, test GTSDB:** YOLO11s @ 640 es el mejor detector plano (**mAP50 0.626**, 73 FPS). YOLO11n 0.417 / 117 FPS; @ 960 sube a 0.454 / 81 FPS (mejor en cajas pequeñas). YOLO26n no gana. Dos etapas: recall 0.95, pero **contaminado**: GTSRB, con el que se entrenó el clasificador, contiene las señales del test de GTSDB ([auditoría](docs/dataset_audit.md#gtsrb-y-gtsdb-test-comparten-señales)).

## Taxonomía (40 clases)

Los pesos v1 son de 36 clases; R-301 90 (id 36), R-301 40 (id 37), S-13 paso de peatones (id 38) y R-303 giro a la izquierda prohibido (id 39) se añadieron después porque GTSDB no los tiene y en vía española son comunes. No se cubre el catálogo entero. v1 se centra en señales frecuentes Vienna-compatibles con códigos **DGT 2025** (p. ej. adelantamiento prohibido = **R-305**, no el R-302 del catálogo anterior).

Lista completa: [`docs/taxonomy.md`](docs/taxonomy.md) y [`configs/taxonomy.yaml`](configs/taxonomy.yaml).

## Datasets

Las imágenes **no** están en Git. Procedimiento: [`docs/datasets.md`](docs/datasets.md). Licencias de pictogramas, fondos y modelos base: [`CREDITS.md`](CREDITS.md).

| fuente | papel | licencia / nota |
|---|---|---|
| GTSDB | detección fine-grained (train/val/test) | benchmark académico INI / ERDA |
| GTSRB | clasificador de recortes (arquitectura B) | idem |
| DORIE (opcional) | A2 España, superclase, objetos pequeños | Zenodo; 5.5 GB |
| UAH (Alcalá) | 580 fotos españolas, etiquetadas a mano en este proyecto (649 cajas, 33 clases). Train + **test español** por categoría | sin licencia publicada; académico, citar |
| DFG (opcional) | 6957 fotos reales (Eslovenia), 30 clases mapeadas a mano al catálogo español; DFG test amplía val | CC BY-NC-SA 4.0: modelos entrenados con él, solo uso no comercial |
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
- GPU NVIDIA (CUDA) o AMD (ROCm). Los tests unitarios corren sin torch.
- ~8 GB de disco para GTSDB + GTSRB procesados (+ ~9 GB el venv con ROCm)

### AMD / ROCm (Radeon 680M, entorno actual)

```bash
python3 -m venv .venv
source .venv/bin/activate
# La rueda ROCm ocupa varios GB: si /tmp es tmpfs, descomprime en disco.
TMPDIR=$HOME/.cache/pip-tmp pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.2
pip install -e ".[dev]"

# El usuario debe estar en el grupo `render` (acceso a /dev/kfd).
# Sin reiniciar sesión tras `usermod -aG render $USER`, usar `sg render -c "..."`.
# La 680M (gfx1035) no está en la lista oficial: se presenta como gfx1030.
export HSA_OVERRIDE_GFX_VERSION=10.3.0
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

PyTorch ROCm expone la GPU por la API `torch.cuda`, así que `device: 0` en las configs no cambia. La iGPU usa memoria compartida (GTT): torch ve ~7 GiB.

`roadsignai` ya fija el override y arranca los workers con `forkserver` por sí solo. Antes de entrenar un experimento por primera vez, `roadsignai tune-gpu --exp <exp>` (+16 % de velocidad). Más detalles en [`docs/rocm.md`](docs/rocm.md).

### NVIDIA / CUDA (GTX 1650, donde se hizo v1)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"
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
  --weights weights/yolo11s_mc_640.pt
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

### Después de v1 (pendiente de entrenar)

| id | qué |
|---|---|
| `yolo11s_mc_aug` | YOLO11s con GTSDB corregido + señales DGT sintéticas (+ vídeo minado y *hard cases* si están las grabaciones). Val y test = solo GTSDB. Ver [`docs/datasets.md`](docs/datasets.md#datos-aumentados-después-de-v1). |
| `yolo11s_mc_aug_dfg` | lo anterior + DFG (fotos reales). Val = GTSDB val + DFG test (986 cajas en vez de 70). Licencia NC. |

```bash
python -m roadsignai.cli prepare                         # aplica correcciones y borra señales descartadas
python -m roadsignai.cli synthesize                      # completa cada clase hasta 60 instancias; regenera los yaml
python -m roadsignai.cli train --exp yolo11s_mc_aug
python -m roadsignai.cli eval --weights runs/detect/yolo11s_mc_aug/weights/best.pt --split test --bootstrap 1000

# opcional, licencia CC BY-NC-SA
python -m roadsignai.cli download dfg && python -m roadsignai.cli prepare --dfg
python -m roadsignai.cli train --exp yolo11s_mc_aug_dfg

# validación cruzada por bloques (6 entrenamientos)
python -m roadsignai.cli train --exp yolo11s_mc_aug --folds all
```

Auditoría del dataset y qué se cambió: [`docs/dataset_audit.md`](docs/dataset_audit.md).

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
- 40 clases, no el catálogo DGT completo.
- Sin mediciones en hardware embebido.
- R-301 90 solo tiene ejemplos sintéticos/dashcam; los pesos v1 no lo predicen.
- El test oficial (GTSDB) es alemán. Hay un test español (UAH, 221 fotos, 282 cajas) pero es pequeño y de fotos, no de vídeo: `extract-frames` prepara fotogramas de dashcam propia para ampliarlo.
- Test pequeño: 14 de 31 clases con ≤ 5 instancias. Usar `--bootstrap` antes de comparar modelos.

v2 razonable: grabar carretera española, reintentar Ceit-TSR, más clases, INT8 solo si se calibra en esta GPU.
