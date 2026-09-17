# Conclusiones (v1)

Se actualiza con números reales en `outputs/metrics/` tras los experimentos. Esta página fija el marco.

## Qué tiene que funcionar

- Overlay con bbox + código DGT + nombre en español + confianza.
- Tracking temporal (ByteTrack) y suavizado de clase por ID.
- Métricas de detección (P, R, mAP50, mAP50-95), no “accuracy 95%”.
- FPS / latencia / VRAM en **GTX 1650 Laptop**.
- ONNX y/o FP16 comparados con PyTorch cuando existan artefactos.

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
