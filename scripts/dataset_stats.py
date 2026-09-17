from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json, dump_yaml
from roadsignai.taxonomy import load_taxonomy


def _iter_labels(split: str):
    label_dir = REPO_ROOT / "data" / "processed" / "gtsdb_dgt" / "labels" / split
    for path in sorted(label_dir.glob("*.txt")):
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        yield path.stem, lines


def box_area_bin(w: float, h: float, img_w: int = 1360, img_h: int = 800) -> str:
    px = (w * img_w) * (h * img_h)
    # COCO-like thresholds on original GTSDB resolution.
    if px < 32 * 32:
        return "small"
    if px < 96 * 96:
        return "medium"
    return "large"


def collect() -> dict:
    tax = load_taxonomy()
    summary: dict = {"splits": {}, "by_class": {}, "by_size": {}}
    for split in ("train", "val", "test"):
        class_counts: Counter[str] = Counter()
        size_counts: Counter[str] = Counter()
        n_images = 0
        n_empty = 0
        n_boxes = 0
        for _, lines in _iter_labels(split):
            n_images += 1
            if not lines:
                n_empty += 1
                continue
            for line in lines:
                cls_id, x, y, w, h = line.split()
                key = tax.by_id(int(cls_id)).key
                class_counts[key] += 1
                size_counts[box_area_bin(float(w), float(h))] += 1
                n_boxes += 1
        summary["splits"][split] = {
            "images": n_images,
            "empty": n_empty,
            "boxes": n_boxes,
            "size": dict(size_counts),
        }
        summary["by_class"][split] = dict(class_counts)
        summary["by_size"][split] = dict(size_counts)
    dump_json(REPO_ROOT / "outputs" / "metrics" / "dataset_stats.json", summary)
    dump_yaml(REPO_ROOT / "outputs" / "metrics" / "dataset_stats.yaml", summary)
    return summary


if __name__ == "__main__":
    stats = collect()
    print(stats["splits"])
