# Pesos entrenados con DFG

El repositorio se publica bajo **AGPL-3.0** ([LICENSE](../LICENSE)): el código depende de Ultralytics y los detectores YOLO son fine-tuning de sus checkpoints.

Estos dos archivos añaden la licencia **CC BY-NC-SA 4.0** del dataset DFG. Se pueden redistribuir con atribución y la misma licencia, y no se pueden usar comercialmente:

- `yolo11s_mc_aug_dfg_640.pt`
- `speed_reader.pt`

**DFG (CC BY-NC-SA 4.0).** El detector y el lector se entrenaron con el [DFG Traffic Sign Dataset](https://www.vicos.si/resources/dfg/) (ViCoS, Universidad de Liubliana; imágenes de DFG Consulting d.o.o.). El uso es no comercial. Quien los redistribuya tiene que atribuir a DFG/ViCoS y mantener esta misma licencia.

Cita: D. Tabernik y D. Skočaj, *Deep Learning for Large-Scale Traffic-Sign Detection and Recognition*, IEEE T-ITS, 2019, doi:10.1109/TITS.2019.2913588.

**Ultralytics (AGPL-3.0).** `yolo11s_mc_aug_dfg_640.pt` es un fine-tuning de YOLO11s. Esos pesos quedan sujetos a la licencia de Ultralytics (AGPL-3.0 o Enterprise) y, por DFG, también a CC BY-NC-SA 4.0: el uso comercial no está permitido. `speed_reader.pt` parte de MobileNetV3-Small de torchvision (BSD-3-Clause) y, por los recortes de DFG, queda bajo CC BY-NC-SA 4.0.

El resto de los pesos YOLO del repositorio son AGPL-3.0 y no llevan la cláusula no comercial de DFG. `classifier_mnv3.pt` parte de MobileNetV3-Small (BSD-3-Clause) y no se entrenó con DFG.
