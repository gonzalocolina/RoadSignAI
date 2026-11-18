# Entrenar en la Radeon 680M (ROCm)

Máquina: Ryzen 5 6600H (6C/12T, AVX2) + Radeon 680M integrada (RDNA2, **gfx1035**, 1 GiB de carve-out + ~7 GiB GTT), 14 GiB de RAM, Debian 13, kernel 6.12. Todas las cifras son YOLO11n @ 640, 37 clases, medidas el 2026-11-18/19.

## Qué hace el código por sí solo

`roadsignai` llama a `roadsignai.rocm.configure()` antes de importar torch:

- **`HSA_OVERRIDE_GFX_VERSION=10.3.0`** si la GPU es gfx1031–gfx1036. Las wheels de torch ROCm solo traen kernels RDNA2 para gfx1030; sin el override la 680M se cierra con *segmentation fault* al usarla, sin un error legible. Si la variable ya está definida, se respeta.
- **Workers del dataloader con `forkserver`** en lugar de `fork`. Con `fork` después de inicializar HIP, el primer batch se quedaba bloqueado 2–4 min (y otra vez en cada dataloader de validación). Con `forkserver` las pérdidas son idénticas.

| arranque de workers | 1ª época | 3 épocas completas |
|---|---:|---:|
| `fork` | 157 s | 736 s |
| `forkserver` | 41 s | 101 s |

## Una vez por experimento: `tune-gpu`

```bash
roadsignai tune-gpu --exp yolo11n_mc_640   # ~6 min; luego entrenar normal
roadsignai train --exp yolo11n_mc_640
```

Entrena una época desechable (`runs/miopen_tune/`) con `MIOPEN_FIND_MODE=NORMAL`: MIOpen mide todos los solvers de cada convolución y guarda el ganador en `~/.config/miopen`. Las ejecuciones normales lo reutilizan. Repetir al cambiar `imgsz`, `batch` o el dataset (cambian las formas).

| entrenamiento real (Ultralytics, batch 8) | época | img/s |
|---|---:|---:|
| sin tune | 21–24 s | 22.1 |
| tras `tune-gpu` | 19.6 s | 25.6 |

No dejar `MIOPEN_FIND_MODE=NORMAL` puesto siempre: repite la búsqueda en cada proceso (+2 min de arranque) sin ganar nada más.

## CPU vs GPU

Paso de entrenamiento sintético (forward + loss + backward + optimizador), batch 8:

| dispositivo | img/s |
|---|---:|
| CPU FP32 | 7.4 |
| CPU FP32 + channels_last | 9.7 |
| GPU FP32 | 14.5 |
| GPU AMP | 22.2 |
| GPU AMP, MIOpen tuneado | **28.2** |

En el entrenamiento real la CPU además tiene que hacer las aumentaciones, así que la diferencia es mayor. **Entrenar en GPU, con `amp: true`.**

## Versión de PyTorch

| build | AMP img/s | FP32 img/s | nota |
|---|---:|---:|---|
| **torch 2.14.1+rocm7.2** | **28.2** | 14.5 | la del README; elegida |
| torch 2.14.1+rocm7.14 (TheRock) | 26.3 | 13.6 | MIOpen 3.5.2; los kernels de torch tampoco incluyen gfx1035, sigue necesitando el override |
| torch 2.15.0+rocm10.0 | — | — | sin torchvision publicado ni el triton 3.9 que exige: no sirve para Ultralytics |

## Probado y descartado

| ajuste | resultado |
|---|---|
| `cudnn.benchmark=True` (búsqueda exhaustiva MIOpen) | horas de tuning por forma; validación con formas variables lo repite |
| `MIOPEN_FIND_MODE=FAST` | +1 % |
| `channels_last` | 0 % una vez tuneado |
| batch 16 | mismo img/s que batch 8, el doble de memoria |
| `torch.compile` | 30.5 o 25.7 img/s según la ejecución; recompila en validación |
| 8 workers | más lento que 2–4 (CPU e iGPU comparten consumo y memoria) |
| `cache: ram` | sin efecto apreciable en GTSDB |
| `deterministic` (por defecto en Ultralytics) | −5 %; se mantiene por reproducibilidad |

## Permisos

El usuario debe estar en el grupo `render` (`/dev/kfd`). Tras `usermod -aG render $USER` hay que cerrar sesión; mientras tanto, `sg render -c "roadsignai ..."`.
