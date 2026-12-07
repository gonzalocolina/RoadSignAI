# RoadSignAI

Detecta señales de tráfico en un vídeo grabado desde el coche y les pone el código de la DGT y el nombre en español.

<p align="center">
  <img src="docs/demo.gif" alt="Dos trozos de una autovía al atardecer, con las señales recuadradas">
</p>

Lo mismo, con más detalle, en [docs/demo.mp4](docs/demo.mp4). Son dos trozos del mismo vídeo, a unos 17 FPS en una Radeon 680M. El número del límite lo lee un segundo modelo, sobre el recorte de la señal. De lejos se equivoca, y un 40 pintado en el asfalto lo puede tomar por una señal.

No sirve para conducir.

## Probarlo

Python 3.10 y una GPU NVIDIA:

```bash
git clone https://github.com/gonzalocolina/RoadSignAI.git
cd RoadSignAI
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e .

roadsignai infer-video \
  --source tu_video.mp4 \
  --weights weights/yolo11s_mc_640.pt \
  --imgsz 960
```

Ese peso está en el repo. Tiene 36 clases y en fotos de España se queda en 0,30 mAP50. Sirve para probar el programa sin entrenar.

El vídeo de arriba es otro modelo: 40 clases, más el lector del número. En fotos españolas (UAH) y en el test alemán GTSDB anda por 0,90 mAP50. No está subido, porque parte de los datos (DFG) no permite uso comercial. Cómo bajarlos y entrenarlo está en [docs/datasets.md](docs/datasets.md). El comando es el mismo, con `--weights weights/yolo11s_mc_aug_dfg_640.pt` y `--speed-reader weights/speed_reader.pt`.

En AMD la instalación cambia: [docs/rocm.md](docs/rocm.md).

## El resto

Las medidas, las clases y de dónde sale cada foto: [docs/results.md](docs/results.md), [docs/taxonomy.md](docs/taxonomy.md), [docs/datasets.md](docs/datasets.md).

El código es MIT. Los pesos entrenados con DFG quedan en CC BY-NC-SA, solo para uso no comercial. Los dibujos de las señales están en [CREDITS.md](CREDITS.md).
