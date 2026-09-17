from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

import cv2

from roadsignai import REPO_ROOT
from roadsignai.io import dump_yaml
from roadsignai.taxonomy import Taxonomy, load_taxonomy

GTSDB_W = 1360
GTSDB_H = 800
TRAIN_LAST = 499
VAL_LAST = 599
TEST_LAST = 899


def parse_gt_line(line: str) -> tuple[str, int, int, int, int, int]:
    filename, left, top, right, bottom, class_id = line.strip().split(";")
    return filename, int(left), int(top), int(right), int(bottom), int(class_id)


def split_for_index(index: int) -> str:
    if index <= TRAIN_LAST:
        return "train"
    if index <= VAL_LAST:
        return "val"
    if index <= TEST_LAST:
        return "test"
    raise ValueError(f"Unexpected GTSDB index {index}")


def box_to_yolo(
    left: int, top: int, right: int, bottom: int, width: int, height: int
) -> tuple[float, float, float, float]:
    x = ((left + right) / 2.0) / width
    y = ((top + bottom) / 2.0) / height
    w = (right - left) / width
    h = (bottom - top) / height
    return (
        min(max(x, 0.0), 1.0),
        min(max(y, 0.0), 1.0),
        min(max(w, 0.0), 1.0),
        min(max(h, 0.0), 1.0),
    )


def _find_gtsdb_root(raw_dir: Path) -> Path:
    direct = raw_dir / "FullIJCNN2013"
    if (direct / "gt.txt").exists():
        return direct
    if (raw_dir / "gt.txt").exists():
        return raw_dir
    matches = list(raw_dir.rglob("gt.txt"))
    if matches:
        return matches[0].parent
    raise FileNotFoundError("GTSDB gt.txt not found. Run download first.")


def convert_gtsdb(
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    taxonomy: Taxonomy | None = None,
    generic: bool = False,
) -> Path:
    raw_dir = raw_dir or (REPO_ROOT / "data" / "raw")
    taxonomy = taxonomy or load_taxonomy()
    dataset_name = "gtsdb_generic" if generic else "gtsdb_dgt"
    out_dir = out_dir or (REPO_ROOT / "data" / "processed" / dataset_name)
    root = _find_gtsdb_root(raw_dir)

    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    boxes_by_file: dict[str, list[tuple[int, int, int, int, int]]] = defaultdict(list)
    with (root / "gt.txt").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            filename, left, top, right, bottom, gtsdb_id = parse_gt_line(line)
            mapped = 0 if generic else taxonomy.map_gtsdb(gtsdb_id)
            if mapped is None:
                continue
            boxes_by_file[filename].append((mapped, left, top, right, bottom))

    ppm_files = sorted(root.glob("*.ppm"))
    if not ppm_files:
        ppm_files = sorted(p for p in root.glob("*") if p.suffix.lower() == ".ppm")

    kept = 0
    for ppm in ppm_files:
        stem = ppm.stem
        try:
            index = int(stem)
        except ValueError:
            continue
        split = split_for_index(index)
        image = cv2.imread(str(ppm))
        if image is None:
            raise RuntimeError(f"Failed to read {ppm}")
        h, w = image.shape[:2]
        jpg = out_dir / "images" / split / f"{stem}.jpg"
        cv2.imwrite(str(jpg), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        label_path = out_dir / "labels" / split / f"{stem}.txt"
        lines: list[str] = []
        for class_id, left, top, right, bottom in boxes_by_file.get(ppm.name, []):
            x, y, bw, bh = box_to_yolo(left, top, right, bottom, w, h)
            lines.append(f"{class_id} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        kept += 1

    names = {0: "traffic_sign"} if generic else taxonomy.ultralytics_names()
    yaml_path = REPO_ROOT / "configs" / "data" / f"{dataset_name}.yaml"
    rel_path = Path(os.path.relpath(out_dir.resolve(), yaml_path.parent))
    dump_yaml(
        yaml_path,
        {
            "path": str(rel_path).replace("\\", "/"),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": names,
            "nc": len(names),
        },
    )
    print(f"[gtsdb] converted {kept} images -> {out_dir} ({'generic' if generic else 'DGT'})")
    return out_dir


if __name__ == "__main__":
    convert_gtsdb(generic=False)
    convert_gtsdb(generic=True)
