"""DFG Traffic Sign Dataset (Slovenia) -> YOLO, mapped to the Spanish DGT taxonomy.

Real, hand-annotated photos of Vienna-convention signs: ~7000 images at 1920x1080.
License CC BY-NC-SA 4.0 (non-commercial, share-alike); see CREDITS.md before
publishing weights trained on it. https://www.vicos.si/resources/dfg/

Each DFG category was checked by eye against the Spanish SVGs, not by name:
I-2 is the double curve that starts to the left (P-14b, like GTSDB 21), I-5.1
narrows on the right (P-17a, like GTSDB 24). Signs of DFG categories that look
like ours but are not in the taxonomy (curve to the other side, P-15a hump, keep
left, 40 km/h, no trucks ...) are painted out, so they never teach the detector
that a real sign is background. Small "ignore" instances (<30 px) of mapped
classes become labels when they are at least MIN_SIDE px wide; the rest are
painted out as well.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2

from roadsignai import REPO_ROOT
from roadsignai.data.gtsdb import box_to_yolo, erase_boxes
from roadsignai.io import load_yaml
from roadsignai.taxonomy import Taxonomy, load_taxonomy

CORRECTIONS_PATH = REPO_ROOT / "configs" / "data" / "dfg_corrections.yaml"

DFG_URLS = {
    "annot": "https://data.vicos.si/skokec/villard/DFG-tsd-annot-json.zip",
    "annot_difficult": "https://data.vicos.si/skokec/villard/DFG-tsd-aug-annot-json-with-difficult-samples.zip",
    "images": "https://data.vicos.si/skokec/villard/JPEGImages.tar.bz2",
}

# DFG category -> taxonomy key.
DFG_TO_DGT: dict[str, str] = {
    "II-30-30": "R-301_30",
    "II-30-40": "R-301_40",
    "II-26": "R-303",  # no left turn (II-26.1, no right turn, stays painted out)
    "III-6": "S-13",  # pedestrian crossing, blue square
    "I-30": "P-4",  # roundabout ahead
    "II-30-50": "R-301_50",
    "II-30-60": "R-301_60",
    "II-30-70": "R-301_70",
    "II-28": "R-305",
    "I-27": "P-1",
    "III-3": "R-3",
    "II-1": "R-1",
    "II-2": "R-2",
    "II-3": "R-100",
    "II-4": "R-101",
    "I-25": "P-50",
    # I-1 bends left and I-1.1 bends right (checked against DFG's own reference
    # images and the GTSRB classifier; the opposite mapping was used until 2026-11-19).
    "I-1": "P-13b",
    "I-1.1": "P-13a",
    "I-2": "P-14b",
    "I-8": "P-15",
    "I-11": "P-19",
    "I-5.1": "P-17a",
    "I-19": "P-18",
    "I-20": "P-3",
    "I-15": "P-21a",
    "I-16": "P-22b",
    "III-21": "R-500",
    "II-45.1": "R-400_right",
    "II-45.2": "R-400_left",
    "II-45": "R-400_ahead",
    "II-47": "R-401",
    "II-48": "R-402",
    "III-16": "R-502",
}

MIN_SIDE = 16  # px in the 1920-wide original; smaller ignore-samples are painted out


def _looks_like_ours(name: str) -> bool:
    """Unmapped categories that share shape and colours with taxonomy classes."""
    if name.startswith(("I-", "II-", "X-")):
        return True
    return name.startswith(("III-18-", "III-23", "III-25", "III-27", "III-29-", "III-30-"))


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_corrections(path: Path | None = None) -> dict[str, dict[str, list]]:
    """{file_name: {"add": [(key, box)], "erase": [box]}} from dfg_corrections.yaml."""
    path = path or CORRECTIONS_PATH
    raw = (load_yaml(path) or {}) if path.exists() else {}
    out: dict[str, dict[str, list]] = defaultdict(lambda: {"add": [], "erase": []})
    for item in raw.get("add") or []:
        out[str(item["file"])]["add"].append((str(item["key"]), tuple(int(v) for v in item["box"])))
    for item in raw.get("erase") or []:
        out[str(item["file"])]["erase"].append(tuple(int(v) for v in item["box"]))
    return out


def _load(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def convert_dfg(
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    taxonomy: Taxonomy | None = None,
) -> Path:
    """DFG train -> images/train, DFG test -> images/val (extra hand-labelled validation)."""
    raw_dir = raw_dir or (REPO_ROOT / "data" / "raw" / "dfg")
    out_dir = out_dir or (REPO_ROOT / "data" / "processed" / "dfg_dgt")
    taxonomy = taxonomy or load_taxonomy()
    image_dir = raw_dir / "JPEGImages"
    if not image_dir.exists():
        raise FileNotFoundError(f"{image_dir} missing. Run `python -m roadsignai.cli download dfg`.")

    difficult_path = raw_dir / "annot_aug" / "train-difficult.json"
    small: dict[str, list[tuple[str, list[float]]]] = defaultdict(list)
    if difficult_path.exists():
        difficult = _load(difficult_path)
        dcats = {c["id"]: c["name"] for c in difficult["categories"]}
        dfiles = {i["id"]: i["file_name"] for i in difficult["images"]}
        for ann in difficult["annotations"]:
            if ann.get("ignore"):
                small[dfiles[ann["image_id"]]].append((dcats[ann["category_id"]], ann["bbox"]))

    corrections = load_corrections()
    stats: dict[str, int] = defaultdict(int)
    for split_in, split_out in (("train", "train"), ("test", "val")):
        data = _load(raw_dir / "annot" / f"{split_in}.json")
        cats = {c["id"]: c["name"] for c in data["categories"]}
        anns: dict[int, list[dict]] = defaultdict(list)
        for ann in data["annotations"]:
            anns[ann["image_id"]].append(ann)
        (out_dir / "images" / split_out).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split_out).mkdir(parents=True, exist_ok=True)
        for info in data["images"]:
            image = cv2.imread(str(image_dir / info["file_name"]))
            if image is None:
                stats["unreadable"] += 1
                continue
            h, w = image.shape[:2]
            keep: list[tuple[int, int, int, int, int]] = []
            erase: list[tuple[int, int, int, int]] = []
            items = [(cats[a["category_id"]], a["bbox"], False) for a in anns[info["id"]]]
            if split_in == "train":
                items += [(name, bbox, True) for name, bbox in small.get(info["file_name"], [])]
            for name, (x, y, bw, bh), is_small in items:
                box = (int(x), int(y), int(round(x + bw)), int(round(y + bh)))
                if is_small and any(_iou(box, other) > 0.3 for other in [k[1:] for k in keep] + erase):
                    continue  # the ignore-set repeats some regular annotations
                key = DFG_TO_DGT.get(name)
                if key is not None and (not is_small or max(bw, bh) >= MIN_SIDE):
                    keep.append((taxonomy.by_key(key).id, *box))
                    stats[f"label:{key}"] += 1
                elif key is not None or _looks_like_ours(name):
                    erase.append(box)
                    stats["erased"] += 1
            fix = corrections.get(info["file_name"]) if split_in == "train" else None
            if fix:
                for key, box in fix["add"]:
                    keep.append((taxonomy.by_key(key).id, *box))
                    stats["corrections:added"] += 1
                erase += fix["erase"]
                stats["corrections:erased"] += len(fix["erase"])
            image = erase_boxes(image, erase, keep=[k[1:] for k in keep])
            stem = Path(info["file_name"]).stem
            cv2.imwrite(str(out_dir / "images" / split_out / f"dfg_{stem}.jpg"), image, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
            lines = []
            for class_id, left, top, right, bottom in keep:
                cx, cy, bw, bh = box_to_yolo(left, top, right, bottom, w, h)
                lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (out_dir / "labels" / split_out / f"dfg_{stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            stats[f"images:{split_out}"] += 1
    summary = dict(sorted(stats.items()))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[dfg] {summary.get('images:train', 0)} train / {summary.get('images:val', 0)} val images -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    convert_dfg()
