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

- `data/processed/gtsdb_dgt` — 36 clases DGT, YOLO
- `data/processed/gtsdb_generic` — una clase `traffic_sign`
- `data/processed/gtsrb_dgt` — ImageFolder por clave DGT
- `configs/data/gtsdb_dgt.yaml` y `gtsdb_generic.yaml`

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
