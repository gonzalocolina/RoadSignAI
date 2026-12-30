"""ROCm runtime setup for AMD GPUs. Call configure() before torch is imported.

Measured on the Radeon 680M iGPU (gfx1035, RDNA2), torch 2.14.1+rocm7.2; see docs/rocm.md.

* The ROCm torch wheels ship RDNA2 kernels only for gfx1030. Without
  HSA_OVERRIDE_GFX_VERSION=10.3.0 a gfx1031-gfx1036 card segfaults on first use
  instead of raising a readable error.
* The SDMA copy engine hangs now and then on the 680M (`ring sdma0 timeout` in
  dmesg, 2026-11-22, during video inference); the driver resets the GPU and the
  process dies with hipErrorLaunchFailure. HSA_ENABLE_SDMA=0 moves host<->device
  copies to blit kernels. An APU shares system RAM, so SDMA buys no bandwidth.
* Dataloader workers forked after HIP is initialised stall the first batch for
  2-4 minutes, and again for every validation loader. forkserver workers start in
  seconds and give identical losses.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
from pathlib import Path

KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")
RDNA2_OVERRIDE = "10.3.0"


def parse_property(properties: str, name: str) -> int | None:
    for line in properties.splitlines():
        key, _, value = line.partition(" ")
        if key == name:
            return int(value)
    return None


def parse_gfx_target(properties: str) -> int:
    """gfx_target_version from a KFD node properties file; 0 for CPU nodes."""
    return parse_property(properties, "gfx_target_version") or 0


def gfx_name(target: int) -> str:
    """100305 -> 'gfx1035'."""
    major, minor, step = target // 10000, target // 100 % 100, target % 100
    return f"gfx{major}{minor}{step:x}"


def amd_gpu_nodes(nodes: Path = KFD_NODES) -> list[tuple[int, bool]]:
    """(gfx target, is_apu) per GPU node. An APU reports no local memory."""
    found = []
    for props in sorted(nodes.glob("*/properties")):
        try:
            text = props.read_text()
        except OSError:
            continue
        target = parse_gfx_target(text)
        if target:
            found.append((target, parse_property(text, "local_mem_size") == 0))
    return found


def amd_gpu_targets(nodes: Path = KFD_NODES) -> list[int]:
    return [target for target, _ in amd_gpu_nodes(nodes)]


def needs_rdna2_override(target: int) -> bool:
    """gfx1031..gfx1036 run the gfx1030 kernels; gfx1030 itself does not need it."""
    return target // 100 == 1003 and target % 100 != 0


def tune_miopen(exp_path: Path) -> Path:
    """Train one throwaway epoch with MIOPEN_FIND_MODE=NORMAL.

    NORMAL times every applicable convolution solver and stores the winner in
    ~/.config/miopen; later runs in the default mode reuse it (YOLO11n @ 640:
    22 -> 25.6 img/s). Shapes depend on imgsz, batch and dataset size, so tune
    each experiment once and again after changing any of them.
    """
    os.environ["MIOPEN_FIND_MODE"] = "NORMAL"  # read when torch creates the MIOpen handle
    from ultralytics import YOLO

    from roadsignai import REPO_ROOT
    from roadsignai.io import load_yaml, resolve_data_yaml

    cfg = load_yaml(exp_path)
    if cfg.get("task") == "classify":
        raise SystemExit("tune-gpu tunes detector experiments; the classifier trains fast enough untuned")
    model = YOLO(str(cfg["model"]))
    results = model.train(
        data=str(resolve_data_yaml(cfg["data"])),
        imgsz=int(cfg["imgsz"]),
        batch=int(cfg["batch"]),
        epochs=1,
        device=cfg.get("device", 0),
        amp=bool(cfg.get("amp", True)),
        workers=int(cfg.get("workers", 4)),
        project=str(REPO_ROOT / "runs" / "miopen_tune"),
        name=cfg["name"],
        exist_ok=True,
        plots=False,
    )
    return Path(results.save_dir)


def tune_miopen_infer(weights: Path, imgsz: int = 1280, fp16: bool = True) -> dict[str, float]:
    """Run one MIOPEN_FIND_MODE=NORMAL pass for 16:9 video inference shapes and cache winners.

    Populates ~/.config/miopen so later video inference runs reuse the fastest convolution
    solvers (~18% faster on RDNA2, e.g. YOLO11s FP16 @ 1280x736: 18.3 -> 21.6 FPS).
    """
    os.environ["MIOPEN_FIND_MODE"] = "NORMAL"
    import time
    import torch
    from ultralytics import YOLO

    yolo = YOLO(str(weights))
    net = yolo.model.fuse().to(0).eval()
    if fp16:
        net = net.half()
    stride = int(max(net.stride.max(), 32)) if hasattr(net, "stride") else 32
    h_raw = int(round(imgsz * 9 / 16))
    h_pad = ((h_raw + stride - 1) // stride) * stride
    dtype = torch.float16 if fp16 else torch.float32
    x = torch.randn(1, 3, h_pad, imgsz, device=0, dtype=dtype)
    with torch.inference_mode():
        _ = net(x)
        torch.cuda.synchronize()
        for _ in range(5):
            _ = net(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _ = net(x)
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 20 * 1000
    return {"imgsz": imgsz, "height": h_pad, "fp16": fp16, "ms": round(ms, 2), "fps": round(1000.0 / ms, 2)}


def configure(nodes: Path = KFD_NODES) -> dict[str, str]:
    """Apply the ROCm settings this machine needs. Returns what was changed."""
    gpus = amd_gpu_nodes(nodes)
    if not gpus:
        return {}
    targets = [target for target, _ in gpus]
    changed: dict[str, str] = {}
    if "HSA_OVERRIDE_GFX_VERSION" not in os.environ and any(needs_rdna2_override(t) for t in targets):
        os.environ["HSA_OVERRIDE_GFX_VERSION"] = RDNA2_OVERRIDE
        changed["HSA_OVERRIDE_GFX_VERSION"] = f"{RDNA2_OVERRIDE} ({gfx_name(targets[0])} -> gfx1030)"
    if "HSA_ENABLE_SDMA" not in os.environ and any(apu for _, apu in gpus):
        os.environ["HSA_ENABLE_SDMA"] = "0"
        changed["HSA_ENABLE_SDMA"] = "0 (APU: blit-kernel copies, SDMA ring hangs)"
    if sys.platform.startswith("linux") and multiprocessing.get_start_method(allow_none=True) is None:
        multiprocessing.set_start_method("forkserver")
        changed["multiprocessing"] = "forkserver"
    return changed
