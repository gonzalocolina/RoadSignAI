# Datasets y licencias

Procedimiento reproducible. Las imágenes **no** viven en Git.

## Qué se usa en v1

| fuente | papel | cómo obtenerla |
|---|---|---|
| GTSDB FullIJCNN2013 | detección fine-grained | `python -m roadsignai.cli download gtsdb` |
| GTSRB train + test + GT | clasificador (arquitectura B) | `python -m roadsignai.cli download gtsrb` |
| DORIE (opcional) | superclase / señales pequeñas en A2 | `python -m roadsignai.cli download dorie` (~5.5 GB) |
| DFG (opcional) | detección real, 30 clases mapeadas; CC BY-NC-SA 4.0 | `python -m roadsignai.cli download dfg` (~7.5 GB) |
| UAH | fotos españolas, cajas propias; train + test español | `python -m roadsignai.cli download uah` (~400 MB) |

Después:

```bash
python -m roadsignai.cli prepare
```

Genera:

- `data/processed/gtsdb_dgt` — 40 clases DGT, YOLO (GTSDB no tiene R-301 90, 40 ni R-303; S-13 añadida a mano en train/val)
- `data/processed/uah_dgt` — si existe `data/raw/uah` (`download uah`)
- `data/processed/gtsdb_generic` — una clase `traffic_sign`
- `data/processed/dfg_dgt` — con `prepare --dfg`
- `data/processed/gtsrb_dgt` — ImageFolder por clave DGT
- `configs/data/gtsdb_dgt.yaml` y `gtsdb_generic.yaml`

## Datos aumentados (después de v1)

Fuentes extra, solo para **train** salvo DFG test, que también entra en val. Se combinan en `configs/data/dgt_augmented.yaml` (experimento `yolo11s_mc_aug`) y, con DFG, en `dgt_augmented_dfg.yaml` (`yolo11s_mc_aug_dfg`). Auditoría y cifras: [`dataset_audit.md`](dataset_audit.md).

| fuente | carpeta | cómo se etiqueta | comando |
|---|---|---|---|
| sintéticas | `data/processed/synthetic` | SVG reales de Commons (catálogo español, varias variantes por clase) pegados sobre GTSDB-train y 4 fotos de carretera. Tamaño y posición se muestrean de las cajas reales de GTSDB (mediana ≈ 38 px de 1360); poste bajo la señal, perspectiva, tinte de escena, sombra, blur y ruido. Caja exacta por construcción. Cada clase se completa hasta 60 instancias (reales + sintéticas, mínimo 10 sintéticas) | `roadsignai synthesize` |
| UAH (España) | `data/processed/uah_dgt` | 580 fotos de la Universidad de Alcalá publicadas sin cajas; etiquetadas aquí revisando a ojo cada candidato (detector v1 a 1280 px + propuestas por color y forma). Categorías enteras a train o a test (`configs/data/uah_labels.json`). Señales fuera de la taxonomía o ilegibles: borradas | `roadsignai download uah && roadsignai prepare` |
| DFG (opcional, CC BY-NC-SA) | `data/processed/dfg_dgt` | ~7000 fotos reales de Eslovenia etiquetadas a mano; 30 categorías mapeadas a mano contra los SVG españoles (`DFG_TO_DGT` en `src/roadsignai/data/dfg.py`). Las señales parecidas que no están en la taxonomía se borran de la imagen | `roadsignai download dfg && roadsignai prepare --dfg` |
| dashcam España | `data/processed/spain_dashcam` | fotogramas propios para **etiquetar a mano**; opcionalmente con `*.prelabel.txt` del detector para corregir. Un vídeo entero va a un solo split | `roadsignai extract-frames --source <mp4> --split test` |
| vídeo minado | `data/processed/video_mine` | **pseudo-etiquetas** del detector, solo si el clasificador coincide y el track sobrevive al filtro temporal | `roadsignai mine-videos --source <mp4>` |
| *hard cases* | `data/processed/hard_cases` | fallos del detector en dashcam: buscador de círculos rojos + plantillas para límites de velocidad (incluido R-301 90 lejano); los R-401 fantasma quedan como negativos | `roadsignai label-hard-cases --source <mp4>` |

Reglas:

- **Validación = solo datos etiquetados a mano**: GTSDB val (+ DFG test si se usa DFG). Las pseudo-etiquetas y las plantillas no entran en val: si entraran, el early stopping premiaría parecerse a esas etiquetas, no acertar.
- **Test = solo GTSDB test oficial**, igual que en v1, para que la comparación sea 1:1. Las correcciones y el borrado de señales descartadas nunca tocan test.
- Las sintéticas usan como fondo **solo GTSDB-train** (nunca val/test), conservando sus cajas reales; una señal pegada nunca tapa una real (IoU 0). `synthetic/manifest.csv` guarda el fondo de cada imagen para que la validación cruzada descarte las que filtrarían su bloque de val.
- Los vídeos de dashcam son grabaciones propias y no están en el repo. Sin ellos, `dgt_augmented.yaml` se queda en GTSDB + sintéticas.

### Correcciones de GTSDB

`configs/data/gtsdb_corrections.yaml`, aplicado por `prepare`:

- 4 señales que faltaban en train/val (encontradas pasando el detector y el clasificador por todas las imágenes y revisando cada caso a ojo) y una caja duplicada.
- Las señales de las 7 clases de GTSDB que no entran en la taxonomía (hielo, animales, >3,5 t, frente o derecha/izquierda, paso obligatorio izquierda, fin de adelantamiento camiones: 40 cajas en train, 2 en val) se **borran con inpainting** de las imágenes de train/val. Antes quedaban sin etiqueta y le enseñaban al detector que un triángulo de hielo o un «paso obligatorio» es fondo.

### Medir con menos ruido

- `roadsignai eval --weights <pt> --split test --bootstrap 1000` añade un intervalo de confianza del 95 % para mAP50 y mAP50-95 remuestreando imágenes del test.
- `roadsignai train --exp <exp> --folds all` entrena 6 modelos con validación cruzada por bloques de 100 imágenes sobre GTSDB 00000–00599 (el bloque 5 es el val de siempre) y guarda media ± desviación en `outputs/metrics/<exp>_cv.json`.

Licencias de los pictogramas, los fondos y DFG: [`CREDITS.md`](../CREDITS.md).

## Splits GTSDB

No se barajan frames del mismo tramo:

- train: `00000.ppm`–`00499.ppm`
- val: `00500.ppm`–`00599.ppm` (bloque contiguo del train oficial)
- test: `00600.ppm`–`00899.ppm` (test oficial IJCNN 2013)

## Auditoría de fuentes descartadas

- **Roboflow Spanish 25 clases:** no localizado con las clases y la licencia citadas. No se construye el producto sobre él.
- **Ceit-TSR:** GitHub `oipa/CITS-traffic-alerts` = 404 (2026-09-17).
- **Mapillary MTSD:** CC BY-NC-SA, fuera de v1.
- **Open Data Santander:** inventario geográfico, no fotos de detección.
- **Mixset:** clasificación; GTSRB cubre ese rol.

## Citación

Houben et al., *Detection of Traffic Signs in Real-World Images: The German Traffic Sign Detection Benchmark*, IJCNN 2013.

Stallkamp et al., *Man vs. Computer: Benchmarking Machine Learning Algorithms for Traffic Sign Recognition*, Neural Networks 2012.

Tabernik y Skočaj, *Deep Learning for Large-Scale Traffic-Sign Detection and Recognition*, IEEE T-ITS 2019 (DFG).

DORIE: *Dataset of Road Infrastructure Elements*, Sensors 2025, https://doi.org/10.3390/s25216653
