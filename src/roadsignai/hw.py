"""Name the device numbers are measured on, so a ROCm run is never labelled GTX 1650."""

from __future__ import annotations

import re

# v1 metrics files (speed_*.json) were measured here and carry no device suffix.
REFERENCE_GPU = "GTX 1650"


def device_label() -> str:
    try:
        import torch
    except Exception:
        return "CPU"
    if not torch.cuda.is_available():
        return "CPU"
    name = torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "")
    if getattr(torch.version, "hip", None):
        return f"{name} (ROCm)"
    return name


def device_suffix(label: str | None = None) -> str:
    """'' on the reference GPU, else e.g. '_amd-radeon-graphics-rocm'."""
    label = label or device_label()
    if REFERENCE_GPU in label:
        return ""
    return "_" + re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
