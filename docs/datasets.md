# Datasets y licencias

Procedimiento reproducible. Las imágenes **no** viven en Git.

## Qué se usa en v1

| fuente | papel | cómo obtenerla |
|---|---|---|
| GTSDB FullIJCNN2013 | detección fine-grained | `python -m roadsignai.cli download gtsdb` |
| GTSRB train + test + GT | clasificador (arquitectura B) | `python -m roadsignai.cli download gtsrb` |
| DORIE (opcional) | superclase / señales pequeñas en A2 | `python -m roadsignai.cli download dorie` (~5.5 GB) |

Después:

```bash
python -m roadsignai.cli prepare
```

Genera:

- `data/processed/gtsdb_dgt` — 37 clases DGT, YOLO (GTSDB no tiene R-301 90)
- `data/processed/gtsdb_generic` — una clase `traffic_sign`
- `data/processed/gtsrb_dgt` — ImageFolder por clave DGT
- `configs/data/gtsdb_dgt.yaml` y `gtsdb_generic.yaml`

## Datos aumentados (después de v1)

Tres fuentes extra, solo para **train**. Se combinan en `configs/data/dgt_augmented.yaml` (experimento `yolo11s_mc_aug`).

| fuente | carpeta | cómo se etiqueta | comando |
|---|---|---|---|
| sintéticas | `data/processed/synthetic` | pictograma DGT de Commons pegado sobre fondos GTSDB-train y fotos de carretera, con perspectiva, tinte de escena, sombra, blur y ruido; caja exacta por construcción | `roadsignai synthesize --n-per-class 200` |
| vídeo minado | `data/processed/video_mine` | **pseudo-etiquetas** del detector, solo si el clasificador coincide y el track sobrevive al filtro temporal | `roadsignai mine-videos --source <mp4>` |
| *hard cases* | `data/processed/hard_cases` | fallos del detector en dashcam: buscador de círculos rojos + plantillas para límites de velocidad (incluido R-301 90 lejano); los R-401 fantasma quedan como negativos | `roadsignai label-hard-cases --source <mp4>` |

Reglas:

- **Validación = solo GTSDB val etiquetado a mano.** Las pseudo-etiquetas y las plantillas no entran en val: si entraran, el early stopping premiaría parecerse a esas etiquetas, no acertar.
- **Test = solo GTSDB test oficial**, igual que en v1, para que la comparación sea 1:1.
- Las sintéticas usan como fondo **solo GTSDB-train** (nunca val/test), conservando sus cajas reales.
- Los vídeos de dashcam son grabaciones propias y no están en el repo. Sin ellos, `dgt_augmented.yaml` se queda en GTSDB + sintéticas.

Licencias de los pictogramas y de los fondos: [`CREDITS.md`](../CREDITS.md).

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

DORIE: *Dataset of Road Infrastructure Elements*, Sensors 2025, https://doi.org/10.3390/s25216653
