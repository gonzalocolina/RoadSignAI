# Borrador de post LinkedIn (~30–45 s de vídeo)

**Gancho**
He construido un detector de señales de tráfico **alineado al catálogo DGT 2025**, medido de verdad en una **GTX 1650 Laptop (4 GB)** — no en una placa edge que no tengo.

**Problema**
En España no hay un dataset fine-grained grande y limpio. El trabajo de verdad es taxonomía + mapeo, no “entrenar YOLO y ya”.

**Qué hice**
- 36 clases frecuentes (R-1, R-2, R-301 30/50/80/120, R-305, P-18, …) con nombre en español en el overlay.
- Mapeo GTSDB/GTSRB → códigos DGT 2025 (el adelantamiento prohibido es R-305, no el R-302 antiguo).
- Comparé detector plano YOLO11n/s (y YOLO26n si el stack lo permite) contra detector genérico + MobileNetV3-Small.
- Ablation 640 vs 960: las señales lejanas son el cuello de botella.
- ByteTrack para IDs estables y menos parpadeo de etiqueta.
- Export ONNX + FP16 medidos en la 1650.

**Resultados**
YOLO11s @ 640 es el mejor detector plano: mAP50 **0.63**, **73 FPS**. YOLO11n 0.42 / 117 FPS; a 960 sube a 0.45 y mejora cajas pequeñas, no alcanza a small. YOLO26n no gana. Detector genérico + MobileNetV3: localizar es fácil y el recorte se clasifica al **98%** en GTSRB; recall end-to-end **0.95** en GTSDB (no es mAP). FP16 no acelera en Turing.

**Límites (honestos)**
No es un ADAS. No cubre el catálogo entero. El train principal es europeo Vienna-compatible, no un dataset masivo propio español. No hay Jetson ni Raspberry en este repo.

**v2**
Dataset propio en carretera española, Ceit-TSR si reaparece, más clases, INT8 solo si se puede calibrar en este hardware.

Vídeo: bounding boxes + `R-301 50 — Velocidad máxima` + confianza + FPS.
