from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json, repo_relative
from roadsignai.taxonomy import load_taxonomy


def eval_by_size(weights: Path, data_yaml: Path | None = None, split: str = "test") -> dict:
    """Approximate AP by bbox area using Ultralytics predictions vs YOLO labels."""
    from ultralytics import YOLO

    data_yaml = data_yaml or (REPO_ROOT / "configs" / "data" / "gtsdb_dgt.yaml")
    model = YOLO(str(weights))
    images = REPO_ROOT / "data" / "processed" / "gtsdb_dgt" / "images" / split
    labels = REPO_ROOT / "data" / "processed" / "gtsdb_dgt" / "labels" / split
    tax = load_taxonomy()

    hits = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for img_path in sorted(images.glob("*.jpg")):
        pred = model.predict(str(img_path), verbose=False, imgsz=640)[0]
        h, w = pred.orig_shape
        gt = []
        lp = labels / f"{img_path.stem}.txt"
        if lp.exists():
            for line in lp.read_text().splitlines():
                if not line.strip():
                    continue
                cid, xc, yc, bw, bh = line.split()
                px = float(bw) * w * float(bh) * h
                size = "small" if px < 32 * 32 else "medium" if px < 96 * 96 else "large"
                gt.append((int(cid), size))
        pred_sizes = []
        if pred.boxes is not None:
            for box, cid in zip(pred.boxes.xywh.cpu().numpy(), pred.boxes.cls.cpu().numpy().astype(int)):
                px = float(box[2] * box[3])
                size = "small" if px < 32 * 32 else "medium" if px < 96 * 96 else "large"
                pred_sizes.append((int(cid), size))
        # greedy match by class+size count (diagnostic, not COCO AP)
        gt_count = defaultdict(int)
        for item in gt:
            gt_count[item] += 1
        pred_count = defaultdict(int)
        for item in pred_sizes:
            pred_count[item] += 1
        keys = set(gt_count) | set(pred_count)
        for key in keys:
            g, p = gt_count[key], pred_count[key]
            tp = min(g, p)
            hits[key[1]]["tp"] += tp
            hits[key[1]]["fp"] += max(0, p - g)
            hits[key[1]]["fn"] += max(0, g - p)

    report = {"weights": repo_relative(weights), "split": split, "bins": {}}
    for size in ("small", "medium", "large"):
        tp, fp, fn = hits[size]["tp"], hits[size]["fp"], hits[size]["fn"]
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        report["bins"][size] = {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec}
    name = Path(weights).stem
    if name in {"best", "last"}:
        name = Path(weights).resolve().parent.parent.name
    dump_json(REPO_ROOT / "outputs" / "metrics" / f"{name}_sizebins.json", report)
    return report
