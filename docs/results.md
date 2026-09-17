# Resultados v1 (GTX 1650 Laptop)

Hardware de medida: **NVIDIA GeForce GTX 1650 Laptop, 3707 MiB visibles**. No es un ADAS. No hay placa edge.

## Detector multiclass YOLO11n @ 640

Entrenamiento: 80 epochs, early stopping (mejor epoch 60), AMP desactivado por Ultralytics en esta GPU. 2.6 M parámetros, 6.4 GFLOPs, 5.2 MB.

| split | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| val (100 img, 69 boxes) | — | — | 0.491 | 0.396 |
| **test oficial (300 img, 349 boxes)** | **0.392** | **0.542** | **0.417** | **0.337** |

AP COCO por tamaño (test, mAP50-95):

| tamaño | AP |
|---|---:|
| small | 0.331 |
| medium | 0.418 |
| large | 0.724 |

Clases frecuentes en test (mAP50, tabla Ultralytics): R-1 Ceda 0.938 · R-3 prioridad 0.888 · R-401 0.823 · R-2 Stop 0.775 · R-301 30 0.710. Las advertencias raras (P-15, P-17, P-21a, R-506) quedan cerca de 0: pocos ejemplos, no un bug de overlay.

## Inferencia medida (640, batch 1, GTX 1650)

| backend | FPS | latencia | VRAM | tamaño |
|---|---:|---:|---:|---:|
| PyTorch FP32 | **117.5** | 8.5 ms | 56 MB | 5.2 MB |
| PyTorch FP16 | 55.8 | 17.9 ms | 44 MB | 5.2 MB |
| ONNX (CPU fallback) | 21.9 | 45.7 ms | — | 10.1 MB |

FP16 **no** acelera en esta 1650 Turing; los tensor cores son débiles y Ultralytics marca `half` como deprecado. ONNX Runtime GPU pidió CUDA 13 + cuDNN 9 incompatibles con el stack PyTorch cu124, así que el número ONNX es CPU. No se finge TensorRT.

Objetivo de producto (≥25 FPS a 640 con nano): **cumplido en PyTorch FP32** (117 FPS detector; el pipeline de vídeo con tracking/overlay es más lento y se reporta en el demo).

## Artefactos

- Pesos: `weights/yolo11n_mc_640.pt` y `.onnx`
- Vídeo: `outputs/videos/gtsdb_test_sequence_pred.mp4` (secuencia de test GTSDB + ByteTrack)
- Figuras: `outputs/figures/`
