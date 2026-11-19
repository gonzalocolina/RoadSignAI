"""GRAM Traffic Signs UAH Dataset (Universidad de Alcalá) -> YOLO.

615 photos taken on Spanish roads and towns (580 unique), published without boxes.
The boxes in configs/data/uah_labels.json were made for this project: candidates
from the v1 detectors (run at 1280 px) and from red/blue/yellow shape proposals,
each one checked by eye. Signs of classes outside the taxonomy, and signs too
small or blurred to name, are listed under "erase" and inpainted, as for DFG.

It is the only real Spanish data in the pipeline, so it is split by whole
category (the dataset's own folders: Illumination, Shadows, Cluster ...) into a
Spanish test set and a train set. Yellow-background temporary signs (obras) are
here and nowhere else.

The download page gives no license; cite Maldonado Bascón et al., IEEE T-ITS 2007.
"""

from __future__ import annotations

import json
import os
import re
import tarfile
import zipfile
from pathlib import Path

import cv2

from roadsignai import REPO_ROOT
from roadsignai.data.gtsdb import box_to_yolo, erase_boxes
from roadsignai.io import dump_yaml
from roadsignai.taxonomy import Taxonomy, load_taxonomy

UAH_URL = (
    "https://universidaddealcala-my.sharepoint.com/:u:/g/personal/gram_uah_es/"
    "ESwaTq9zRI9Omot12W5SCI4Bwh_RE9oeYAle5BLSgQdCwQ?e=r1mh3z&Download=1"
)
LABELS_PATH = REPO_ROOT / "configs" / "data" / "uah_labels.json"


def category(filename: str) -> str:
    return re.sub(r"\d+\.\w+$", "", filename)


def load_labels(path: Path | None = None) -> dict:
    return json.loads((path or LABELS_PATH).read_text(encoding="utf-8"))


def download_uah(raw_dir: Path | None = None) -> Path:
    """Fetch the archive (SharePoint needs its cookie) and unpack every zip into images/."""
    import http.cookiejar
    import urllib.request

    out = (raw_dir or REPO_ROOT / "data" / "raw") / "uah"
    images = out / "images"
    if images.exists() and any(images.iterdir()):
        return out
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "traffic-sigs-UAH-dataset.tar.gz"
    if not archive.exists():
        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        with opener.open(UAH_URL, timeout=900) as resp, archive.open("wb") as handle:
            while chunk := resp.read(1 << 20):
                handle.write(chunk)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(out, filter="data")
    images.mkdir(exist_ok=True)
    for zpath in sorted(out.rglob("*.zip")):
        with zipfile.ZipFile(zpath) as zf:
            for name in zf.namelist():
                base = os.path.basename(name)
                if base.lower().endswith((".jpg", ".jpeg", ".png")) and ".." not in name:
                    (images / base).write_bytes(zf.read(name))
    return out


def convert_uah(
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    taxonomy: Taxonomy | None = None,
    labels_path: Path | None = None,
) -> Path:
    raw_dir = raw_dir or (REPO_ROOT / "data" / "raw" / "uah")
    out_dir = out_dir or (REPO_ROOT / "data" / "processed" / "uah_dgt")
    taxonomy = taxonomy or load_taxonomy()
    labels = load_labels(labels_path)
    test_categories = set(labels["test_categories"])
    image_dir = raw_dir / "images"
    if not image_dir.exists():
        raise FileNotFoundError(f"{image_dir} missing. Run `python -m roadsignai.cli download uah`.")
    counts = {"train": 0, "test": 0}
    for name, entry in sorted(labels["images"].items()):
        split = "test" if category(name) in test_categories else "train"
        image = cv2.imread(str(image_dir / name))
        if image is None:
            raise FileNotFoundError(image_dir / name)
        keep = [tuple(int(v) for v in item[1:]) for item in entry["labels"]]
        image = erase_boxes(image, [tuple(b) for b in entry["erase"]], keep=keep, pad=0.1)
        h, w = image.shape[:2]
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        stem = f"uah_{Path(name).stem}"
        cv2.imwrite(str(out_dir / "images" / split / f"{stem}.jpg"), image, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
        lines = []
        for key, left, top, right, bottom in entry["labels"]:
            x, y, bw, bh = box_to_yolo(left, top, right, bottom, w, h)
            lines.append(f"{taxonomy.by_key(key).id} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")
        (out_dir / "labels" / split / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        counts[split] += 1
    yaml_path = REPO_ROOT / "configs" / "data" / "uah_dgt.yaml"
    rel = Path(os.path.relpath(out_dir.resolve(), yaml_path.parent.resolve()))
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
    print(f"[uah] train {counts['train']} / test {counts['test']} images -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    convert_uah()
