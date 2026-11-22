# Entrenar en la Radeon 680M (ROCm)

Ryzen 5 6600H + Radeon 680M (gfx1035, sin soporte oficial en ROCm), 16 GB compartidos, Debian 13. Versión elegida: **torch 2.14.1+rocm7.2**, entrenando en GPU con `amp: true` (unas 3 veces más rápido que la CPU).

## Lo que ya hace `roadsignai`

- Fija `HSA_OVERRIDE_GFX_VERSION=10.3.0`. Sin esa variable, la GPU se cierra con un *segmentation fault*.
- En APUs fija `HSA_ENABLE_SDMA=0`. El motor de copias SDMA se colgaba de vez en cuando (`ring sdma0 timeout` en `dmesg`). El driver reiniciaba la GPU y el proceso moría con `hipErrorLaunchFailure`. Sin SDMA, las copias CPU↔GPU las hacen kernels de la propia GPU. Como la memoria es compartida, no se pierde ancho de banda.
- Arranca los workers con `forkserver`. Con `fork`, cada dataloader se quedaba bloqueado 2–4 min (3 épocas: de 736 s con `fork` a 101 s).

## `tune-gpu`

```bash
roadsignai tune-gpu --exp yolo11n_mc_640   # una vez, ~6 min
```

Entrena una época con `MIOPEN_FIND_MODE=NORMAL` y guarda en `~/.config/miopen` las convoluciones más rápidas para ese experimento. Después se entrena un 16 % más rápido (de 22,1 a 25,6 img/s). Repítelo si cambias `imgsz`, `batch` o el dataset.

## Memoria

torch no usa el GiB de VRAM fija de la BIOS: toda su memoria sale de la RAM normal (GTT), con un tope de 7,2 GiB. Entrenar usa además ~5,5 GB de RAM (proceso principal y 4 workers) y el sistema ~2 GB, así que la GPU no puede pasar de ~6,5 GB de forma realista. En la BIOS conviene poner la VRAM fija al mínimo, y no hace falta cambiar el tope de la GTT. Los experimentos del proyecto usan menos de 1,3 GB de GPU, y con un batch mayor que 8 no se entrena más rápido.

## Descartado

`cudnn.benchmark` (tarda horas), `channels_last`, `torch.compile`, batch 16, 8 workers y `cache: ram` no aceleran. Con rocm7.14 va un 7 % más lento. torch 2.15 no tiene torchvision.

## Permisos

El usuario tiene que estar en el grupo `render`. Hasta que vuelva a iniciar sesión: `sg render -c "roadsignai ..."`.
