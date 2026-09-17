from __future__ import annotations

import csv
from pathlib import Path

import cv2

from roadsignai import REPO_ROOT
from roadsignai.taxonomy import Taxonomy, load_taxonomy


def _gtsrb_root(raw_dir: Path) -> Path:
    candidates = [
        raw_dir / "GTSRB",
        raw_dir / "GTSRB" / "Final_Training" / "Images",
    ]
    for candidate in candidates:
        if candidate.exists():
            if candidate.name == "Images" or (candidate / "Final_Training").exists():
                return raw_dir / "GTSRB"
    matches = list(raw_dir.rglob("GT-*.csv"))
    if matches:
        return matches[0].parents[3] if "Final_Training" in str(matches[0]) else raw_dir / "GTSRB"
    raise FileNotFoundError("GTSRB not found. Run download gtsrb first.")


def _iter_training_rows(gtsrb_root: Path):
    images_root = gtsrb_root / "Final_Training" / "Images"
    if not images_root.exists():
        images_root = gtsrb_root / "Training"
    for class_dir in sorted(images_root.glob("*")):
        if not class_dir.is_dir():
            continue
        csv_files = list(class_dir.glob("GT-*.csv"))
        if not csv_files:
            continue
        with csv_files[0].open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter=";")
            for row in reader:
                yield class_dir / row["Filename"], int(row["ClassId"])


def _iter_test_rows(gtsrb_root: Path):
    test_images = gtsrb_root / "Final_Test" / "Images"
    gt_csv = gtsrb_root / "GT-final_test.csv"
    if not gt_csv.exists():
        alt = list(gtsrb_root.rglob("GT-final_test.csv")) + list(
            (gtsrb_root.parent).glob("GT-final_test.csv")
        )
        if alt:
            gt_csv = alt[0]
    if not test_images.exists():
        found = list(gtsrb_root.rglob("00000.ppm"))
        for path in found:
            if "Final_Test" in str(path) or "test" in str(path).lower():
                test_images = path.parent
                break
    if not gt_csv.exists():
        return
    with gt_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            yield test_images / row["Filename"], int(row["ClassId"])


def convert_gtsrb(
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    taxonomy: Taxonomy | None = None,
) -> Path:
    raw_dir = raw_dir or (REPO_ROOT / "data" / "raw")
    taxonomy = taxonomy or load_taxonomy()
    out_dir = out_dir or (REPO_ROOT / "data" / "processed" / "gtsrb_dgt")
    root = _gtsrb_root(raw_dir)

    for split in ("train", "val", "test"):
        for cls in taxonomy.classes:
            (out_dir / split / cls.key).mkdir(parents=True, exist_ok=True)

    train_count = 0
    val_count = 0
    for path, gtsdb_id in _iter_training_rows(root):
        mapped = taxonomy.map_gtsdb(gtsdb_id)
        if mapped is None:
            continue
        image = cv2.imread(str(path))
        if image is None:
            continue
        key = taxonomy.by_id(mapped).key
        # Track-aware-ish split: GTSRB filenames XXXXX_YYYYY_ZZ.ppm; use last digit of track.
        track = path.stem.split("_")[0]
        split = "val" if int(track) % 5 == 0 else "train"
        dest = out_dir / split / key / f"{path.parent.name}_{path.stem}.jpg"
        cv2.imwrite(str(dest), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if split == "val":
            val_count += 1
        else:
            train_count += 1

    test_count = 0
    for path, gtsdb_id in _iter_test_rows(root):
        mapped = taxonomy.map_gtsdb(gtsdb_id)
        if mapped is None:
            continue
        image = cv2.imread(str(path))
        if image is None:
            continue
        key = taxonomy.by_id(mapped).key
        dest = out_dir / "test" / key / f"test_{path.stem}.jpg"
        cv2.imwrite(str(dest), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        test_count += 1

    print(f"[gtsrb] train={train_count} val={val_count} test={test_count} -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    convert_gtsrb()
