# Conclusiones

La demo que se publica es el detector de 41 clases entrenado con DFG (incluyendo `P-4` glorieta) y el lector de velocidad: mAP50 **0.914** en GTSDB y **0.896** en UAH (0.906 en las 40 clases anteriores), seguimiento con **BoT-SORT**, unos 20 FPS a 1280 px en la Radeon 680M del vídeo. Esos dos pesos son de uso no comercial. El detalle está en [results.md](results.md).

Lo que sigue es el cierre de la v1, medida en la GTX 1650 con 36 clases y solo GTSDB. Esas cifras describen esa comparativa, no el modelo de la demo.

## Qué funcionó en la v1

- Taxonomía DGT 2025 de 36 clases y mapeo GTSDB reproducible.
- YOLO11n @ 640: mAP50 0.417 / mAP50-95 0.337 en test, **117 FPS** PyTorch en la 1650.
- YOLO11s @ 640: mAP50 0.626 / mAP50-95 0.501, **73 FPS**. Más precisión, sigue ≥25 FPS en FP32.
- YOLO26n @ 640: mAP50 0.406 / mAP50-95 0.314, **110 FPS**. Disponible en Ultralytics 8.4; no mejora a YOLO11n en este split.
- Detector genérico 1 clase: mAP50 0.974. Localizar es fácil; clasificar el recorte es el otro cuello de botella.
- MobileNetV3-Small en GTSRB: **98.0%** test. Pipeline de dos etapas: recall end-to-end 0.95 en GTSDB (IoU≥0.5), **contaminado**: GTSRB comparte señales físicas con GTSDB test (ver `dataset_audit.md`).
- Ablation 960: mAP50 0.454 y AP small 0.407 (vs 0.331 @ 640), 81 FPS. Ayuda a lo pequeño; no sustituye a YOLO11s.
- Overlay en español. La secuencia de test de esta v1 iba con ByteTrack; el vídeo público usa BoT-SORT.
- Export ONNX 10 MB. FP16 medido y más lento aquí: se publica así.

## Qué no funcionó (todavía / de verdad)

- AMP de entrenamiento: Ultralytics lo desactiva en la 1650.
- FP16 de inferencia: no gana FPS en Turing.
- ONNX Runtime GPU: exige CUDA 13; el número ONNX es CPU (~22 FPS).
- Clases raras de peligro: AP cercano a 0 (pocos ejemplos, no un fallo de software).
- Ceit-TSR y el Roboflow español de 25 clases: no disponibles.

## v2

Dataset propio en carretera española, reintentar Ceit-TSR, más clases, INT8 solo si se calibra en esta GPU, placa edge real si existe.

## Qué se espera que falle

Las señales lejanas (20–40 px) a 640. Eso no es una sorpresa: DORIE lo cuantificó. El ablation 960 existe para medirlo, no para esconderlo.

Condiciones difíciles (lluvia, suciedad, noche): Ceit-TSR habría sido el test externo; no está disponible. Se documenta como hueco.

Confusiones entre R-301 parecidos (70/80, 100/120) y entre curvas P-13a/P-13b.

## v2 (explícitamente fuera de este repo)

- Dataset propio 3k–8k en carreteras españolas.
- Placa edge real (Jetson / Pi + acelerador).
- Catálogo DGT más cubierto.
- INT8 calibrado.
- Datos sintéticos 3D solo con eval aislada.
