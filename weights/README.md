# Pesos

Los `.pt` / `.onnx` de v1 se versionan aquí cuando caben en GitHub (~5–10 MB).

| archivo | qué |
|---|---|
| `yolo11n_mc_640.pt` | YOLO11n fine-tuned, 36 clases DGT, 640, GTX 1650 |
| `yolo11n_mc_640.onnx` | mismo modelo exportado (opset 12) |

Entrenar de nuevo: `python -m roadsignai.cli train --exp yolo11n_mc_640`.
