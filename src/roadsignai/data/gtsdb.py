from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.io import dump_yaml, load_yaml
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


CORRECTIONS_PATH = REPO_ROOT / "configs" / "data" / "gtsdb_corrections.yaml"


def load_corrections(path: Path | None = None) -> dict:
    path = path or CORRECTIONS_PATH
    if not path.exists():
        return {"add": [], "add_taxonomy": [], "erase_dropped_in": []}
    raw = load_yaml(path) or {}
    return {
        "add": list(raw.get("add") or []),
        "add_taxonomy": list(raw.get("add_taxonomy") or []),
        "erase_dropped_in": list(raw.get("erase_dropped_in") or []),
    }


def read_gt_rows(root: Path, corrections: dict | None = None) -> dict[str, list[tuple[int, int, int, int, int]]]:
    """gt.txt + manual additions, exact duplicates removed. Values: (gtsdb_id, l, t, r, b)."""
    corrections = corrections if corrections is not None else load_corrections()
    rows: dict[str, list[tuple[int, int, int, int, int]]] = defaultdict(list)
    with (root / "gt.txt").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            filename, left, top, right, bottom, gtsdb_id = parse_gt_line(line)
            rows[filename].append((gtsdb_id, left, top, right, bottom))
    for item in corrections["add"]:
        left, top, right, bottom = (int(v) for v in item["box"])
        index = int(Path(item["file"]).stem)
        if split_for_index(index) == "test":
            raise ValueError(f"corrections must not touch the official test split: {item}")
        rows[str(item["file"])].append((int(item["gtsdb"]), left, top, right, bottom))
    for filename, boxes in rows.items():
        rows[filename] = list(dict.fromkeys(boxes))
    return rows


def erase_boxes(
    image,
    boxes: list[tuple[int, int, int, int]],
    keep: list[tuple[int, int, int, int]] | None = None,
    pad: float = 0.25,
):
    """Inpaint signs we do not want the detector to learn as background.

    Pixels inside `keep` (labelled signs, often on the same pole) are never touched.
    """
    if not boxes:
        return image
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for left, top, right, bottom in boxes:
        px = int(round((right - left) * pad))
        py = int(round((bottom - top) * pad))
        cv2.rectangle(mask, (max(0, left - px), max(0, top - py)), (min(w - 1, right + px), min(h - 1, bottom + py)), 255, -1)
    for left, top, right, bottom in keep or []:
        cv2.rectangle(mask, (left, top), (right, bottom), 0, -1)
    return cv2.inpaint(image, mask, 7, cv2.INPAINT_TELEA)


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

    corrections = load_corrections()
    erase_in = set() if generic else set(corrections["erase_dropped_in"])
    boxes_by_file: dict[str, list[tuple[int, int, int, int, int]]] = defaultdict(list)
    dropped_by_file: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    for filename, rows in read_gt_rows(root, corrections).items():
        for gtsdb_id, left, top, right, bottom in rows:
            mapped = 0 if generic else taxonomy.map_gtsdb(gtsdb_id)
            if mapped is None:
                dropped_by_file[filename].append((left, top, right, bottom))
                continue
            boxes_by_file[filename].append((mapped, left, top, right, bottom))
    # Taxonomy classes GTSDB never labelled (e.g. S-13), added by hand to train/val.
    for item in corrections.get("add_taxonomy", []):
        if split_for_index(int(Path(item["file"]).stem)) == "test":
            raise ValueError(f"corrections must not touch the official test split: {item}")
        left, top, right, bottom = (int(v) for v in item["box"])
        mapped = 0 if generic else taxonomy.by_key(str(item["key"])).id
        boxes_by_file[str(item["file"])].append((mapped, left, top, right, bottom))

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
        if split in erase_in:
            keep = [box[1:] for box in boxes_by_file.get(ppm.name, [])]
            image = erase_boxes(image, dropped_by_file.get(ppm.name, []), keep=keep)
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
