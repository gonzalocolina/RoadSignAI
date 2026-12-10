# Pesos

Los `.pt` / `.onnx` de v1 se versionan aquí. Son de **36 clases**: se entrenaron antes de añadir R-301 90 (id 36), así que nunca predicen ese id; los ids 0–35 coinciden con la taxonomía actual cuando caben en GitHub (~5–10 MB).

Los detectores YOLO (`.pt` y `.onnx` de YOLO11 y YOLO26) son fine-tuning de checkpoints de Ultralytics y se publican bajo **AGPL-3.0**, igual que el código del repositorio. `classifier_mnv3.pt` y la red de partida de `speed_reader.pt` son MobileNetV3-Small (torchvision, BSD-3-Clause).

También están versionados los pesos de la demo, `yolo11s_mc_aug_dfg_640.pt` y `speed_reader.pt`. Se entrenaron con DFG y, además de lo anterior, no admiten uso comercial: [LICENCIA-DFG.md](LICENCIA-DFG.md).

| archivo | qué |
|---|---|
| `yolo11n_mc_640.pt` | YOLO11n fine-tuned, 36 clases DGT, 640, GTX 1650 |
| `yolo11n_mc_640.onnx` | mismo modelo exportado (opset 12) |
| `yolo11s_mc_640.pt` | YOLO11s fine-tuned, 18.3 MB, mAP50 test 0.626 |
| `yolo11s_mc_640.onnx` | export opset 12, 36.2 MB |
| `yolo26n_mc_640.pt` | YOLO26n fine-tuned, 5.2 MB, mAP50 test 0.406 |
| `yolo26n_mc_640.onnx` | export opset 12, 9.4 MB |
| `yolo11n_generic_640.pt` | detector 1 clase `traffic_sign`, mAP50 test 0.974 |
| `classifier_mnv3.pt` | MobileNetV3-Small, 36 clases DGT, 98.0% test GTSRB |
| `yolo11n_mc_960.pt` | ablation 960 px, mAP50 test 0.454 |
| `yolo11s_mc_aug_640.pt` | 40 clases, GTSDB + UAH + sintéticos; mAP50 GTSDB 0.828 / UAH 0.740. **No versionado** |
| `yolo11s_mc_aug_dfg_640.pt` | 41 clases (+ DFG y `P-4` glorieta); mAP50 GTSDB 0.892 / UAH 0.804. CC BY-NC-SA. **Versionado** ([LICENCIA-DFG.md](LICENCIA-DFG.md)) |
| `speed_reader.pt` | lector de R-301 (MobileNetV3-Small, 96 px, 10 velocidades) para `--speed-reader`; con el anterior, mAP50 GTSDB 0.914 / UAH 0.896. CC BY-NC-SA (recortes DFG). **Versionado** ([LICENCIA-DFG.md](LICENCIA-DFG.md)) |

Entrenar de nuevo: `python -m roadsignai.cli train --exp yolo11n_mc_640` o `yolo11s_mc_640`.
