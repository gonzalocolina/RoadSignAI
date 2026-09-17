# Pesos

Los `.pt` / `.onnx` de v1 se versionan aquí cuando caben en GitHub (~5–10 MB).

| archivo | qué |
|---|---|
| `yolo11n_mc_640.pt` | YOLO11n fine-tuned, 36 clases DGT, 640, GTX 1650 |
| `yolo11n_mc_640.onnx` | mismo modelo exportado (opset 12) |
| `yolo11s_mc_640.pt` | YOLO11s fine-tuned, 18.3 MB, mAP50 test 0.626 |
| `yolo11s_mc_640.onnx` | export opset 12, 36.2 MB |

Entrenar de nuevo: `python -m roadsignai.cli train --exp yolo11n_mc_640` o `yolo11s_mc_640`.
