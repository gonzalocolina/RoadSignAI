"""ROCm runtime setup for AMD GPUs. Call configure() before torch is imported.

Measured on the Radeon 680M iGPU (gfx1035, RDNA2), torch 2.14.1+rocm7.2; see docs/rocm.md.

* The ROCm torch wheels ship RDNA2 kernels only for gfx1030. Without
  HSA_OVERRIDE_GFX_VERSION=10.3.0 a gfx1031-gfx1036 card segfaults on first use
  instead of raising a readable error.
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


def parse_gfx_target(properties: str) -> int:
    """gfx_target_version from a KFD node properties file; 0 for CPU nodes."""
    for line in properties.splitlines():
        key, _, value = line.partition(" ")
        if key == "gfx_target_version":
            return int(value)
    return 0


def gfx_name(target: int) -> str:
    """100305 -> 'gfx1035'."""
    major, minor, step = target // 10000, target // 100 % 100, target % 100
    return f"gfx{major}{minor}{step:x}"


def amd_gpu_targets(nodes: Path = KFD_NODES) -> list[int]:
    targets = []
    for props in sorted(nodes.glob("*/properties")):
        try:
            target = parse_gfx_target(props.read_text())
        except OSError:
            continue
        if target:
            targets.append(target)
    return targets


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


def configure(nodes: Path = KFD_NODES) -> dict[str, str]:
    """Apply the ROCm settings this machine needs. Returns what was changed."""
    targets = amd_gpu_targets(nodes)
    if not targets:
        return {}
    changed: dict[str, str] = {}
    if "HSA_OVERRIDE_GFX_VERSION" not in os.environ and any(needs_rdna2_override(t) for t in targets):
        os.environ["HSA_OVERRIDE_GFX_VERSION"] = RDNA2_OVERRIDE
        changed["HSA_OVERRIDE_GFX_VERSION"] = f"{RDNA2_OVERRIDE} ({gfx_name(targets[0])} -> gfx1030)"
    if sys.platform.startswith("linux") and multiprocessing.get_start_method(allow_none=True) is None:
        multiprocessing.set_start_method("forkserver")
        changed["multiprocessing"] = "forkserver"
    return changed
