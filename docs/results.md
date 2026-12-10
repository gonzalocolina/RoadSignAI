# Resultados v1 (GTX 1650 Laptop)

> Nota (2026-11-18): en estas tablas de v1, `R-403` = **R-402** (glorieta), `R-506` = **R-502** (fin de adelantamiento prohibido), `P-14` = **P-14b** y `P-17` = **P-17a**. Mismos ids; solo se corrigió el código. Ver [`taxonomy.md`](taxonomy.md#códigos-corregidos-2026-11-18).

Hardware de medida: **NVIDIA GeForce GTX 1650 Laptop, 3707 MiB visibles**. No es un ADAS. No hay placa edge.

## YOLO11s @ 640 con el dataset revisado (`yolo11s_mc_aug`, 40 clases, ROCm 680M)

Train: GTSDB train + UAH train revisado + sintéticos SVG (2222 imágenes). Parada temprana en la época 58; mejor época 22. Intervalos al 95 % por bootstrap de imágenes (`eval --bootstrap 1000`).

| test | modelo | mAP50 [IC95] | mAP50-95 [IC95] | cajas |
|---|---|---|---|---:|
| GTSDB (300 img) | v1 `yolo11s_mc_640` | 0.626 [0.598, 0.709] | 0.501 [0.481, 0.575] | 349 |
| GTSDB (300 img) | `yolo11s_mc_aug` | 0.828 [0.792, 0.895] | 0.718 [0.686, 0.782] | 349 |
| GTSDB (300 img) | `yolo11s_mc_aug_dfg` (41 cl., +P-4) | **0.892** [0.863, 0.949] | **0.775** [0.750, 0.831] | 349 |
| UAH España (221 img) | v1 `yolo11s_mc_640` | 0.298 [0.270, 0.380] | 0.245 [0.218, 0.313] | 299* |
| UAH España (221 img) | `yolo11s_mc_aug` | 0.740 [0.691, 0.813] | 0.595 [0.553, 0.659] | 329 |
| UAH España (221 img) | `yolo11s_mc_aug_dfg` (41 cl., +P-4) | **0.804** [0.756, 0.857] | **0.647** [0.599, 0.696] | 335 |

\* v1 no predice R-301 90/40, S-13 ni R-303: Ultralytics ignora esas cajas para v1. El test UAH es de las mismas campañas de fotos que el train UAH (categorías distintas), así que no es un test de otra cámara. Clases más flojas en UAH: límites R-301 (los números se confunden), P-20a y P-17a (1 caja cada una).

`yolo11s_mc_aug_dfg` añade DFG train (5254 imágenes, CC BY-NC-SA: pesos no comerciales); 80 épocas, mejor época 61, seguido de un ajuste fino de 12 épocas (AdamW, lr 1e-4) tras ampliar la cabeza a 41 clases con `P-4` (glorieta: 31 cajas DFG, 5 UAH train y 55 sintéticas SVG; 6 cajas en UAH test con AP50 0.572, 12 en DFG val con AP50 0.995). Sin regresión en las 40 clases previas (bootstrap pareado frente al modelo de 40 clases: GTSDB +0.008 [−0.028, +0.039], UAH 40 clases +0.019 [−0.007, +0.047]). Siguen flojos los números de R-301 solo con el detector.

## Lector de límites de velocidad (`--speed-reader`)

En UAH el detector encontraba los R-301 pero leía mal el número (80→60, 30→50, 90→50), también en señales de más de 100 px: los números españoles son más redondos que los alemanes y las de obras tienen fondo amarillo. Un MobileNetV3-Small (96 px) vuelve a leer el número de cada caja que el detector llama R-301, sobre el recorte de la imagen original; confianza final = detector × lector. Se entrena con recortes reales de train (GTSDB, UAH, DFG; sin GTSRB, que contiene el test GTSDB) y señales del catálogo generadas al vuelo (fondo amarillo, grosor de trazo, neblina). Al 60 % de las muestras se les reduce la señal a 7–48 px antes de recortar, como llega una señal lejana, y al 30 % se les pinta un número del catálogo dentro del disco de una señal real: los 80 reales de train son 41 y casi todos alemanes, y sin ese trasplante el lector aprendía «número redondo real → 60». Los recortes pequeños se amplían a 96 px con interpolación bilineal, igual que en entrenamiento (antes INTER_AREA, que al ampliar deja los dígitos en bloques). R-301 90 tiene una sola caja real: el `R-301_90.svg` del catálogo era un texto en DejaVu Sans y el lector leía 30/80 en 90 reales de 60+ px; ahora es el 6 del R-301 60 girado 180° (UAH AP50 de R-301 90: 0.60 → 0.99).

| test | `yolo11s_mc_aug_dfg` | + lector |
|---|---:|---:|
| GTSDB mAP50 | 0.892 | **0.914** [0.890, 0.970] |
| UAH mAP50 (41 cl.) | 0.804 | **0.896** [0.857, 0.944] |

Acierto del número sobre las cajas reales de test: UAH 97 % (93 cajas), GTSDB 99 % (129). Con las mismas cajas reducidas a 13 / 16 / 20 px de alto: 70 / 80 / 89 % (antes 60 / 71 / 84 %). Coste: ~6 ms por fotograma con algún R-301 (680M).

Resolución del vídeo: mismo clip de autopista (todos los límites son 90) en 1080p y reducido a 480p a 3.2 Mbps. Acierto del lector por fotograma según el alto de la señal medido en 1080p: 30–50 px 92 % frente a 30 %, ≥ 50 px 93 % frente a 92 %, 20–30 px 28 % frente a 0 %. El lector recorta del fotograma original, así que la resolución de la cámara le llega aunque el detector infiera a 960 px. Por debajo de ~25 px reales en el fotograma, sea cual sea la resolución, el número deja de ser fiable; en el vídeo el lector no sustituye la clase: reparte el voto del track entre velocidades según su probabilidad, y la etiqueta solo muestra el número cuando alguna lectura con la señal ya legible supera la confianza mínima. Hasta entonces se queda en «R-301 — Velocidad máxima».

## Comparación (test GTSDB, 36 clases salvo nota)

| experimento | mAP50 | mAP50-95 | AP small | FPS FP32 | tamaño |
|---|---:|---:|---:|---:|---:|
| YOLO11n @ 640 | 0.417 | 0.337 | 0.331 | **117** | 5.2 MB |
| YOLO11s @ 640 | **0.626** | **0.501** | **0.493** | 73 | 18.3 MB |
| YOLO26n @ 640 | 0.406 | 0.314 | 0.274 | 110 | 5.2 MB |
| YOLO11n @ 960 | 0.454 | 0.368 | 0.407 | 81 | 5.3 MB |
| YOLO11n genérico (1 clase) | 0.974* | 0.797* | 0.703* | 119 | 5.2 MB |
| dos etapas (IoU≥0.5, no mAP) | recall e2e 0.951 (contaminado, ver abajo) | — | — | — | 5.2+6.1 MB |

\*mAP de localización, no de código DGT. Clasificador GTSRB: **98.0%** test.

Lectura: más capacidad (s) gana más que más resolución (960) o YOLO26n. 960 sí ayuda a cajas pequeñas (0.331→0.407). El detector plano de 36 clases se hunde en clases raras; localizar y clasificar el recorte no.

## Detector multiclass YOLO11n @ 640

Entrenamiento: 80 epochs, early stopping (mejor epoch 60), AMP desactivado por Ultralytics en esta GPU. 2.6 M parámetros, 6.4 GFLOPs, 5.2 MB.

| split | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| val (100 img, 69 boxes) | — | — | 0.491 | 0.396 |
| **test oficial (300 img, 349 boxes)** | **0.392** | **0.542** | **0.417** | **0.337** |

AP COCO por tamaño (test, mAP50-95): small 0.331 · medium 0.418 · large 0.724.

Clases frecuentes en test (mAP50): R-1 Ceda 0.938 · R-3 prioridad 0.888 · R-401 0.823 · R-2 Stop 0.775 · R-301 30 0.710. Las advertencias raras (P-15, P-17, P-21a, R-506) quedan cerca de 0: pocos ejemplos, no un bug de overlay.

## Detector multiclass YOLO11s @ 640

Entrenamiento: 80 epochs, early stopping (mejor epoch 29). 9.4 M parámetros, 21.5 GFLOPs, 18.3 MB.

| split | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| val (100 img, 69 boxes) | — | — | 0.800 | 0.630 |
| **test oficial (300 img, 349 boxes)** | **0.630** | **0.539** | **0.626** | **0.501** |

AP COCO por tamaño (test, mAP50-95): small 0.493 · medium 0.606 · large 0.787.

Gana +0.21 mAP50 respecto a nano. Las clases frecuentes suben (R-1 0.968, R-2 0.962, R-3 0.949, R-401 0.939). Las raras siguen flojas (P-17 0.067, P-22b 0.030, R-506 0.071): más capacidad no inventa ejemplos.

## Detector multiclass YOLO26n @ 640

Ultralytics 8.4 sirvió `yolo26n.pt` (no hizo falta el fallback a YOLO11n). 2.5 M parámetros, 6.0 GFLOPs, 5.2 MB. Early stopping, mejor epoch 64/80.

| split | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| val (100 img, 69 boxes) | — | — | 0.591 | 0.453 |
| **test oficial (300 img, 349 boxes)** | **0.385** | **0.507** | **0.406** | **0.314** |

AP COCO por tamaño (test, mAP50-95): small 0.274 · medium 0.395 · large 0.764.

En este split YOLO26n **no** supera a YOLO11n (0.417 / 0.337). Es más ligero (6.0 vs 6.4 GFLOPs) y casi igual de rápido; el salto de precisión sigue siendo YOLO11s.

## Detector genérico YOLO11n (`traffic_sign`) @ 640

Una sola clase. Localizar la señal es fácil; el problema fino es el pictograma.

| split | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| val (100 img) | 0.911 | 0.863 | 0.916 | 0.737 |
| **test (300 img, 361 boxes)** | **0.965** | **0.928** | **0.974** | **0.797** |

AP COCO: small 0.703 · medium 0.840 · large 0.888. **119 FPS** PyTorch FP32.

## Clasificador MobileNetV3-Small (GTSRB → DGT)

25 epochs, early stopping en epoch 20. Recortes 224 px. Val acc **0.987**, test GTSRB **0.980** (11700 imágenes).

Clases débiles en test: R-403 0.34 · P-15 0.79. El resto de frecuentes está por encima de 0.93 (R-1/R-2/R-305 = 1.0).

## Dos etapas (detector genérico + clasificador) en test GTSDB

> **Contaminado (2026-11-19).** El clasificador se entrenó con GTSRB, y GTSRB contiene las mismas señales físicas que GTSDB test (mismo poste, misma luz, mismo fondo: ver [`dataset_audit.md`](dataset_audit.md#gtsrb-y-gtsdb-test-comparten-señales)). La accuracy del recorte (0.991) y el recall end-to-end (0.951) están inflados y **no** se pueden comparar con el mAP de los detectores, que no vieron esas señales. La localización (P/R del detector genérico, entrenado solo con GTSDB train) sí es válida.

No es mAP COCO: matching greedy IoU≥0.5 sobre las 349 cajas DGT.

| | valor |
|---|---:|
| localización P / R | 0.866 / 0.960 |
| accuracy del recorte (cajas emparejadas) | **0.991** |
| recall end-to-end (clase correcta / GT) | **0.951** |

Localizar + clasificar el crop gana al YOLO11n plano (mAP50 0.417) en esta métrica de “caja buena y código correcto”. El mAP multiclass sigue siendo la cifra comparable entre detectores de 36 clases; no se mezclan.

## Ablation YOLO11n @ 960

Batch 2, 60 epochs, mejor epoch 50. Misma red que el baseline, más píxeles.

| split | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| val (100 img) | — | — | 0.586 | 0.463 |
| **test @ 960** | **0.512** | **0.410** | **0.454** | **0.368** |

AP COCO: small **0.407** (vs 0.331 @ 640) · medium 0.443 · large 0.800. **80.5 FPS** en la 1650.

+0.037 mAP50 y mejor AP small, a costa de ~31% de FPS. No alcanza a YOLO11s (0.626 / 73 FPS). En 4 GB, subir resolución ayuda menos que subir capacidad.

## Inferencia medida (640, batch 1, GTX 1650)

| modelo | backend | FPS | latencia | VRAM | tamaño |
|---|---|---:|---:|---:|---:|
| YOLO11n | PyTorch FP32 | **117.5** | 8.5 ms | 56 MB | 5.2 MB |
| YOLO11n | PyTorch FP16 | 55.8 | 17.9 ms | 44 MB | 5.2 MB |
| YOLO11n | ONNX (CPU fallback) | 21.9 | 45.7 ms | — | 10.1 MB |
| YOLO11s | PyTorch FP32 | **72.6** | 13.8 ms | 94 MB | 18.3 MB |
| YOLO11s | PyTorch FP16 | 22.6 | 44.3 ms | 64 MB | 18.3 MB |
| YOLO26n | PyTorch FP32 | **109.5** | 9.1 ms | 55 MB | 5.2 MB |
| YOLO26n | PyTorch FP16 | 59.9 | 16.7 ms | 44 MB | 5.2 MB |
| YOLO11n genérico | PyTorch FP32 | **119.4** | 8.4 ms | 56 MB | 5.2 MB |
| YOLO11n @ 960 | PyTorch FP32 | **80.5** | 12.4 ms | 74 MB | 5.3 MB |

FP16 **no** acelera en esta 1650 Turing; los tensor cores son débiles y Ultralytics marca `half` como deprecado. ONNX Runtime GPU pidió CUDA 13 + cuDNN 9 incompatibles con el stack PyTorch cu124, así que el número ONNX es CPU. No se finge TensorRT.

Objetivo de producto (≥25 FPS a 640 con nano): **cumplido en PyTorch FP32** (117 FPS nano, 73 FPS small; el pipeline de vídeo con tracking/overlay es más lento y se reporta en el demo). YOLO11s en FP16 baja a 23 FPS: en esta GPU hay que quedarse en FP32.

## Verificación en ROCm (Radeon 680M)

Comprobación de que el código y los pesos v1 funcionan igual en el entorno actual: **AMD Radeon 680M integrada** (Ryzen, RDNA2 gfx1035 presentada como gfx1030), PyTorch 2.14.1 + ROCm 7.2, Ultralytics 8.4. No se ha reentrenado nada.

| prueba | resultado |
|---|---|
| `yolo11s_mc_640.pt` en test GTSDB | mAP50 **0.626**, mAP50-95 **0.501**, idéntico a la 1650 |
| clasificador v1 (36 salidas) con la taxonomía de 37 | carga y clasifica (0.989 en 94 recortes GT de test) |
| vídeo con BoT-SORT + overlay | OK, ~16 FPS de extremo a extremo con YOLO11s |
| export ONNX opset 12 | OK, 10.1 MB (nano) |
| generador sintético | OK |

Velocidad (`roadsignai bench`, 640, batch 1; ficheros `speed_*_amd-radeon-graphics-rocm.json`):

| modelo | FP32 | FP16 |
|---|---:|---:|
| YOLO11n | 77 FPS | **98 FPS** |
| YOLO11s | 36 FPS | **52 FPS** |

Al revés que en la 1650, en RDNA2 FP16 **sí** acelera (~1.3–1.4×). La primera pasada es varias veces más lenta porque MIOpen compila kernels; luego quedan en caché. Para entrenar, la iGPU da ~0.5 TFLOPS FP32 / ~1.2 FP16 en matmul: bastante menos que la 1650, así que conviene AMP y paciencia.

## Artefactos

- Pesos: `weights/yolo11n_mc_640.pt` / `.onnx`, `weights/yolo11s_mc_640.pt` / `.onnx`, `weights/yolo26n_mc_640.pt` / `.onnx`, `weights/yolo11n_generic_640.pt` / `.onnx`, `weights/classifier_mnv3.pt`, `weights/yolo11n_mc_960.pt` / `.onnx`
- Vídeo de la secuencia de test GTSDB con ByteTrack: no se versiona, porque esas imágenes no se redistribuyen. La demo pública es `docs/demo.mp4`, con BoT-SORT.
- Figuras: `outputs/figures/`
