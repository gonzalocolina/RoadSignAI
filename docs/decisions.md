# Decisiones de diseño (v1)

Las cinco decisiones que pide `guide.md`, más el contexto necesario para no reabrirlas.

## 1. Dataset

**Decisión:** GTSDB (detección fine-grained) + GTSRB (clasificador de recortes) como train principal. DORIE queda como fuente española opcional de superclase / objetos pequeños. Ceit-TSR y el Roboflow “Spanish traffic signs” de 25 clases **no entran** en v1.

**Por qué:**

- No existe un dataset grande, bien documentado y exclusivamente español con clases finas y licencia clara (esto ya estaba contrastado en la guía).
- GTSDB es Vienna Convention, pictogramas compatibles con DGT, 900 escenas reales, split oficial no aleatorio.
- GTSRB da decenas de miles de crops para la arquitectura B.
- El dataset Roboflow citado (~1.110 imágenes, 25 clases, Public Domain) **no se localizó**. Los proyectos Roboflow con códigos `R-*` encontrados eran de Brasil/Colombia, no del catálogo DGT.
- Ceit-TSR está citado en `oipa/CITS-traffic-alerts`; el repo devolvía 404 el 2026-09-17.
- Mapillary MTSD es CC BY-NC-SA: se excluye de un portfolio público.
- Mixset (DAUS-Lab) es clasificación, no detección en escena.

**Licencias:** GTSDB/GTSRB se usan como benchmarks académicos. Los pesos entrenados y el código sí pueden ir al repo; las imágenes crudas no se suben a GitHub.

## 2. Taxonomía

**Decisión:** 36 clases DGT 2025 (`configs/taxonomy.yaml`). Nombres en pantalla: código + nombre en español.

Incluye los R-301 más frecuentes (20–120), prioridad (R-1, R-2, R-3), prohibiciones (R-100, R-101, R-305, R-306), peligros habituales (P-13 a P-22, P-3, P-17a, P-18, P-19, P-50) y obligaciones (R-400, R-401, R-402).

Códigos **2025**, no los del catálogo anterior: adelantamiento prohibido es **R-305** (antes R-302). El mapeo GTSDB→DGT está en el YAML.

Clases GTSDB 16, 30, 31, 36, 37, 39 y 42 se descartan por rareza o por ser combinaciones cubiertas por clases atómicas.

## 3. Modelo

**Decisión:** no se entrena una CNN desde cero. Familia YOLO nano/small (YOLO11n baseline, YOLO11s capacidad, YOLO26n si Ultralytics lo sirve; si no, se documenta el fallback). Arquitectura B: YOLO11n genérico `traffic_sign` + MobileNetV3-Small.

**Por qué:** 4 GB VRAM; ecosistema de tracking/export; tamaño compatible con un hipotético edge **no validado**. RT-DETR y medium/large quedan fuera.

## 4. Resolución

**Decisión:** train/infer por defecto **640**. Ablation **960** con YOLO11n y batch 2. 1280 no es el camino crítico en 4 GB.

DORIE ya mostró que 640 pierde señales lejanas; 960 es el compromiso medible aquí.

## 5. Optimización de inferencia

**Decisión:** PyTorch FP16 + exportación ONNX en la GTX 1650 Laptop. Sin TensorRT-Jetson, sin Hailo, sin INT8 fingido.

Ultralytics desactiva AMP en esta 1650 (Turing, 4 GB) porque sus checks de AMP fallan. El **entrenamiento** v1 corre en FP32. En inferencia, PyTorch FP32 (~118 FPS) es más rápido que FP16 (~56 FPS) en esta GPU; se publica el número real, no un FP16 de marketing. ONNX se exporta; ORT-GPU exigió CUDA 13 y cayó a CPU aquí.

## Splits

GTSDB: train `00000–00499`, val `00500–00599` (bloque contiguo), test oficial `00600–00899`. Nunca split aleatorio de frames del mismo tramo.

GTSRB: val = tracks cuyo id numérico es múltiplo de 5, para no mezclar el mismo track en train y val.

## Hardware

Único target real: **NVIDIA GeForce GTX 1650 Laptop (~4 GB)**. El tamaño de red se eligió pensando en un despliegue edge hipotético **no experimentado**.

## Qué se midió (cierra las decisiones)

- Capacidad: YOLO11s gana a nano (+0.21 mAP50) y sigue ≥25 FPS.
- Familia: YOLO26n está en Ultralytics 8.4 y **no** supera a YOLO11n en GTSDB.
- Resolución: 960 mejora AP small (0.331→0.407) y mAP50 (0.417→0.454); no alcanza a YOLO11s.
- Arquitectura B: localizar es fácil (mAP50 0.974); el recorte se clasifica al 98% en GTSRB; recall e2e 0.95 (métrica distinta del mAP de 36 clases).
