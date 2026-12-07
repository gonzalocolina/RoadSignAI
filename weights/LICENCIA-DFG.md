# Pesos entrenados con DFG

Estos dos archivos van en el repositorio con una licencia distinta de la MIT del código:

- `yolo11s_mc_aug_dfg_640.pt`
- `speed_reader.pt`

**DFG (CC BY-NC-SA 4.0).** El detector y el lector se entrenaron con el [DFG Traffic Sign Dataset](https://www.vicos.si/resources/dfg/) (ViCoS, Universidad de Liubliana; imágenes de DFG Consulting d.o.o.). El uso es no comercial. Quien los redistribuya tiene que atribuir a DFG/ViCoS y mantener esta misma licencia.

Cita: D. Tabernik y D. Skočaj, *Deep Learning for Large-Scale Traffic-Sign Detection and Recognition*, IEEE T-ITS, 2019, doi:10.1109/TITS.2019.2913588.

**Ultralytics (AGPL-3.0).** `yolo11s_mc_aug_dfg_640.pt` es un fine-tuning de YOLO11s. Esos pesos quedan sujetos a la licencia de Ultralytics (AGPL-3.0 o Enterprise). `speed_reader.pt` parte de MobileNetV3-Small de torchvision (BSD-3-Clause) y, por los recortes de DFG, queda además bajo CC BY-NC-SA 4.0.

El resto del repositorio sigue bajo MIT. Estos dos archivos no.
