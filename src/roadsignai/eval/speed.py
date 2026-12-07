from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json, repo_relative


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def measure_detector(
    weights: Path,
    imgsz: int = 640,
    n_warmup: int = 10,
    n_iters: int = 50,
    source_dir: Path | None = None,
    fp16: bool = False,
    backend: str = "pytorch",
) -> dict:
    from ultralytics import YOLO

    source_dir = source_dir or (REPO_ROOT / "data" / "processed" / "gtsdb_dgt" / "images" / "test")
    images = sorted(source_dir.glob("*.jpg"))[: max(n_warmup + n_iters, 1)]
    if not images:
        raise FileNotFoundError(f"No images in {source_dir}")

    model = YOLO(str(weights))
    device = 0 if _cuda_available() else "cpu"
    frames = [cv2.imread(str(p)) for p in images]
    frames = [f for f in frames if f is not None]
    if not frames:
        raise RuntimeError("Failed to read benchmark frames")

    def run(frame: np.ndarray) -> None:
        kwargs = {"imgsz": imgsz, "device": device, "verbose": False}
        if backend == "pytorch" and fp16 and device != "cpu":
            kwargs["half"] = True
        model.predict(frame, **kwargs)

    for frame in frames[:n_warmup]:
        run(frame)

    vram_mb = None
    if _cuda_available():
        import torch

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    times = []
    bench_frames = frames[:n_iters] if len(frames) >= n_iters else frames * ((n_iters // len(frames)) + 1)
    bench_frames = bench_frames[:n_iters]
    for frame in bench_frames:
        if _cuda_available():
            import torch

            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run(frame)
        if _cuda_available():
            import torch

            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    if _cuda_available():
        import torch

        vram_mb = float(torch.cuda.max_memory_allocated() / (1024**2))

    mean = float(np.mean(times))
    fps = 1.0 / mean if mean > 0 else 0.0
    from roadsignai.hw import device_label, device_suffix

    label = device_label()
    report = {
        "weights": repo_relative(weights),
        "backend": backend,
        "fp16": fp16,
        "imgsz": imgsz,
        "device": label,
        "n_iters": n_iters,
        "latency_ms": round(mean * 1000, 2),
        "fps": round(fps, 2),
        "vram_mb": round(vram_mb, 1) if vram_mb is not None else None,
        "model_size_mb": round(weights.stat().st_size / (1024**2), 2) if weights.exists() else None,
    }
    # Other GPUs get a suffix so they never overwrite the published GTX 1650 numbers.
    stem = weights.stem + ("_fp16" if fp16 else "") + f"_{backend}_{imgsz}" + device_suffix(label)
    dump_json(REPO_ROOT / "outputs" / "metrics" / f"speed_{stem}.json", report)
    return report
