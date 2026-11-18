"""Inference helpers.

`overlay` and `tracking` only need NumPy/OpenCV. `video` pulls in torch and
Ultralytics, so it is imported on first use: tests and data tools that only
draw boxes or smooth tracks must not require a GPU stack.
"""

from roadsignai.infer.overlay import OverlayDet, draw_detections

__all__ = ["OverlayDet", "draw_detections", "infer_image", "infer_video"]


def __getattr__(name: str):
    if name in {"infer_image", "infer_video"}:
        from roadsignai.infer import video

        return getattr(video, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
