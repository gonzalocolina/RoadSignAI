"""Frames from your own Spanish dashcam videos, ready for hand labelling.

GTSDB test is German, so it never measures the real goal (Spanish roads). This
samples frames from a recording into data/processed/spain_dashcam/images/<split>,
optionally with detector pre-labels in YOLO format so a labelling tool (CVAT,
Label Studio, labelImg) only needs corrections, not boxes from scratch.

Split by whole video, never by frame: consecutive frames are near-duplicates.
Keep one or two complete drives as `test` and only use the rest for `train`.
Pre-labels are a starting point; the files must be checked by a person before
they count as ground truth (see docs/datasets.md).
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2

from roadsignai import REPO_ROOT
from roadsignai.io import dump_yaml
from roadsignai.taxonomy import Taxonomy, load_taxonomy

OUT_ROOT = REPO_ROOT / "data" / "processed" / "spain_dashcam"


def extract_frames(
    source: Path,
    split: str = "test",
    every_s: float = 1.0,
    prelabel_weights: Path | None = None,
    conf: float = 0.25,
    imgsz: int = 960,
    out_root: Path | None = None,
) -> Path:
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test' (one whole video per split)")
    out_root = out_root or OUT_ROOT
    image_dir = out_root / "images" / split
    label_dir = out_root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    other = "train" if split == "test" else "test"
    if any((out_root / "images" / other).glob(f"{source.stem}_*.jpg")):
        raise ValueError(f"{source.name} already has frames in {other}: keep each video in one split")

    model = None
    if prelabel_weights is not None:
        from ultralytics import YOLO

        model = YOLO(str(prelabel_weights))

    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * every_s)))
    index = written = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % step == 0:
            stem = f"{source.stem}_{index:06d}"
            cv2.imwrite(str(image_dir / f"{stem}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if model is not None:
                res = model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
                lines = [
                    f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                    for c, (x, y, w, h) in zip(res.boxes.cls.tolist(), res.boxes.xywhn.tolist())
                ]
                # Pre-labels go next to the real labels with a suffix so they are never
                # mistaken for checked ground truth.
                (label_dir / f"{stem}.prelabel.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            written += 1
        index += 1
    cap.release()
    write_spain_yaml(out_root=out_root)
    print(f"[spain] {written} frames from {source.name} -> {image_dir}")
    return image_dir


def write_spain_yaml(taxonomy: Taxonomy | None = None, out_root: Path | None = None) -> Path:
    taxonomy = taxonomy or load_taxonomy()
    out_root = out_root or OUT_ROOT
    yaml_path = REPO_ROOT / "configs" / "data" / "spain_dashcam.yaml"
    rel = Path(os.path.relpath(out_root.resolve(), yaml_path.parent.resolve()))
    dump_yaml(
        yaml_path,
        {
            "path": str(rel).replace("\\", "/"),
            "train": "images/train",
            "val": "images/test",
            "test": "images/test",
            "names": taxonomy.ultralytics_names(),
            "nc": taxonomy.n_classes,
        },
    )
    return yaml_path
