"""Give a trained YOLO detector one more class without touching what it already knows.

    python scripts/widen_detector.py weights/yolo11s_mc_aug_dfg_640.pt runs/init/yolo11s_mc_aug_dfg_p4.pt

Ultralytics re-initialises the whole class head when `nc` changes, which throws
away the calibration of the 40 classes. Here the 1x1 class convs get one more
output: rows 0..n-1 are copied, the new row starts at zero weight and the
detector's prior bias, so the widened model scores the old classes exactly as
before and the fine-tune only has to learn the new one.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roadsignai.taxonomy import load_taxonomy  # noqa: E402


def widen(src: Path, dst: Path) -> None:
    tax = load_taxonomy()
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    model = ckpt["model"].float()
    head = model.model[-1]
    old, new = head.nc, tax.n_classes
    if new <= old:
        raise SystemExit(f"{src} already has {old} classes; the taxonomy has {new}")
    for stride, branch in zip(head.stride.tolist(), head.cv3):
        conv = branch[-1]
        wider = torch.nn.Conv2d(conv.in_channels, new, 1)
        with torch.no_grad():
            wider.weight.zero_()
            wider.weight[:old] = conv.weight
            wider.bias.fill_(math.log(5 / new / (640 / stride) ** 2))
            wider.bias[:old] = conv.bias
        branch[-1] = wider
    head.nc, head.no = new, new + head.reg_max * 4
    model.nc = new
    model.yaml["nc"] = new
    model.names = {c.id: c.key for c in tax.classes}
    out = {
        "model": model.half(),
        "ema": None,
        "optimizer": None,
        "epoch": -1,
        "train_args": ckpt.get("train_args", {}),
        "date": ckpt.get("date"),
        "version": ckpt.get("version"),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    print(f"{src} ({old} classes) -> {dst} ({new} classes)")


if __name__ == "__main__":
    widen(Path(sys.argv[1]), Path(sys.argv[2]))
