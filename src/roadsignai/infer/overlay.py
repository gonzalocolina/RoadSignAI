from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from roadsignai.taxonomy import Taxonomy, load_taxonomy

# BGR
FAMILY_COLOR = {
    "prohibitory": (36, 36, 220),
    "warning": (0, 180, 255),
    "mandatory": (220, 120, 40),
    "priority": (40, 180, 40),
    "restriction_end": (180, 180, 180),
    "generic": (0, 200, 255),
}


@dataclass
class OverlayDet:
    xyxy: tuple[float, float, float, float]
    class_id: int
    conf: float
    track_id: int | None = None
    label: str | None = None
    # Speed limits re-read by the speed reader: its probability for each R-301 class.
    # `class_id` is then the most likely number and `conf` stays the detector's.
    class_probs: dict[int, float] | None = None


def draw_detections(
    frame: np.ndarray,
    dets: list[OverlayDet],
    taxonomy: Taxonomy | None = None,
    fps: float | None = None,
) -> np.ndarray:
    taxonomy = taxonomy or load_taxonomy()
    out = frame.copy()
    h, w = out.shape[:2]
    scale = max(h, w) / 1080.0
    thickness = max(2, int(2 * scale))
    font_scale = max(0.45, 0.5 * scale)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in dets:
        x1, y1, x2, y2 = [int(v) for v in det.xyxy]
        sign = taxonomy.by_id(det.class_id) if det.class_id < taxonomy.n_classes else None
        color = FAMILY_COLOR.get(sign.family if sign else "generic", (0, 200, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        text = det.label or (sign.display if sign else f"id {det.class_id}")
        text = f"{text}  {det.conf:.2f}"
        if det.track_id is not None:
            text = f"#{det.track_id}  {text}"
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        ty = max(0, y1 - th - 8)
        cv2.rectangle(out, (x1, ty), (x1 + tw + 8, ty + th + baseline + 8), color, -1)
        cv2.putText(
            out,
            text,
            (x1 + 4, ty + th + 2),
            font,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    if fps is not None:
        banner = f"{fps:.1f} FPS"
        (bw, bh), base = cv2.getTextSize(banner, font, 0.7, 2)
        cv2.rectangle(out, (8, 8), (20 + bw, 20 + bh + base), (0, 0, 0), -1)
        cv2.putText(out, banner, (14, 14 + bh), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out
