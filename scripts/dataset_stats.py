"""Per-source, per-split class counts and box sizes for every prepared dataset.

Writes outputs/metrics/dataset_stats.{json,yaml}. Sizes are measured as the box
width after letterboxing the image to 640 px, which is what the detector sees.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json, dump_yaml
from roadsignai.taxonomy import load_taxonomy

PROCESSED = REPO_ROOT / "data" / "processed"
SOURCES = {
    "gtsdb": ("gtsdb_dgt", ("train", "val", "test")),
    "dfg": ("dfg_dgt", ("train", "val")),
    "uah": ("uah_dgt", ("train", "test")),
    "synthetic": ("synthetic", ("train",)),
    "hard_cases": ("hard_cases", ("train",)),
    "video_mine": ("video_mine", ("train",)),
}


def size_bin_640(box_w_rel: float, img_w: int, img_h: int) -> str:
    px = box_w_rel * img_w * 640.0 / max(img_w, img_h)
    if px < 16:
        return "<16px"
    if px < 32:
        return "16-32px"
    if px < 64:
        return "32-64px"
    return ">=64px"


def _image_size(image_dir: Path, stem: str, cache: dict[Path, tuple[int, int]]) -> tuple[int, int]:
    path = image_dir / f"{stem}.jpg"
    if image_dir not in cache:
        img = cv2.imread(str(path))
        cache[image_dir] = (img.shape[1], img.shape[0]) if img is not None else (1360, 800)
    return cache[image_dir]  # one size per folder: every source has a fixed resolution


def collect() -> dict:
    tax = load_taxonomy()
    summary: dict = {}
    sizes: dict[Path, tuple[int, int]] = {}
    for source, (folder, splits) in SOURCES.items():
        for split in splits:
            label_dir = PROCESSED / folder / "labels" / split
            image_dir = PROCESSED / folder / "images" / split
            if not label_dir.exists():
                continue
            classes: Counter[str] = Counter()
            bins: Counter[str] = Counter()
            n_images = n_empty = 0
            for path in sorted(label_dir.glob("*.txt")):
                lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                n_images += 1
                if not lines:
                    n_empty += 1
                    continue
                img_w, img_h = _image_size(image_dir, path.stem, sizes)
                for line in lines:
                    cls_id, _x, _y, w, _h = line.split()
                    classes[tax.by_id(int(cls_id)).key] += 1
                    bins[size_bin_640(float(w), img_w, img_h)] += 1
            summary[f"{source}/{split}"] = {
                "images": n_images,
                "empty": n_empty,
                "boxes": sum(classes.values()),
                "size_at_640": dict(sorted(bins.items())),
                "classes_present": len(classes),
                "by_class": {c.key: classes.get(c.key, 0) for c in tax.classes},
            }
    dump_json(REPO_ROOT / "outputs" / "metrics" / "dataset_stats.json", summary)
    dump_yaml(REPO_ROOT / "outputs" / "metrics" / "dataset_stats.yaml", summary)
    return summary


if __name__ == "__main__":
    for name, stats in collect().items():
        print(f"{name:22s} images={stats['images']:5d} boxes={stats['boxes']:5d} classes={stats['classes_present']:2d} {stats['size_at_640']}")
