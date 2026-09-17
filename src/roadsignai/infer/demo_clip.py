from __future__ import annotations

from pathlib import Path

import cv2

from roadsignai import REPO_ROOT


def make_still_clip(output: Path | None = None, fps: int = 8, n_frames: int = 120) -> Path:
    """Build a short clip from sequential GTSDB test frames (official test block)."""
    src = REPO_ROOT / "data" / "processed" / "gtsdb_dgt" / "images" / "test"
    frames = sorted(src.glob("*.jpg"))[:n_frames]
    if not frames:
        raise FileNotFoundError("No processed test images. Run prepare first.")
    first = cv2.imread(str(frames[0]))
    h, w = first.shape[:2]
    output = output or (REPO_ROOT / "outputs" / "videos" / "gtsdb_test_sequence.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for path in frames:
        image = cv2.imread(str(path))
        if image is None:
            continue
        if image.shape[0] != h or image.shape[1] != w:
            image = cv2.resize(image, (w, h))
        writer.write(image)
    writer.release()
    return output
