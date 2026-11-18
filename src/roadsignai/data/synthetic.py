"""Paste official DGT artwork onto road photos with lighting matched to the scene."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.data.gtsdb import box_to_yolo
from roadsignai.data.sign_svg import missing_keys, render_sign
from roadsignai.io import dump_yaml
from roadsignai.taxonomy import Taxonomy, load_taxonomy

SIZE_BINS = ((28, 64), (64, 140), (140, 280))

# Direct Unsplash photos (Unsplash license). Not the user's dashcam clips.
ROAD_PHOTO_URLS = [
    "https://images.unsplash.com/photo-1449824913935-59a10b8d2000?w=1280&q=80",
    "https://images.unsplash.com/photo-1465447142348-e9952c393450?w=1280&q=80",
    "https://images.unsplash.com/photo-1470115636492-6d2b56f9146d?w=1280&q=80",
    "https://images.unsplash.com/photo-1469854523086-cc02fe5d8800?w=1280&q=80",
    "https://images.unsplash.com/photo-1502489597346-dad15683d54a?w=1280&q=80",
    "https://images.unsplash.com/photo-1493238792000-8113da705763?w=1280&q=80",
    "https://images.unsplash.com/photo-1486325212027-8081e485255e?w=1280&q=80",
    "https://images.unsplash.com/photo-1544620341-11cb2cd7c33d?w=1280&q=80",
    "https://images.unsplash.com/photo-1477959858617-67f85cf4f1df?w=1280&q=80",
    "https://images.unsplash.com/photo-1501785888041-af3ef285b470?w=1280&q=80",
    "https://images.unsplash.com/photo-1470770841072-f971786d9a29?w=1280&q=80",
    "https://images.unsplash.com/photo-1514565131-fce0801e5785?w=1280&q=80",
    "https://images.unsplash.com/photo-1482192596544-9eb780fc7f66?w=1280&q=80",
    "https://images.unsplash.com/photo-1500530855697-b586d89ba3ee?w=1280&q=80",
    "https://images.unsplash.com/photo-1550547660-d9450f859349?w=1280&q=80",
    "https://images.unsplash.com/photo-1441974231531-c6227db76b6e?w=1280&q=80",
    "https://images.unsplash.com/photo-1500534314209-a25ddb2bd429?w=1280&q=80",
    "https://images.unsplash.com/photo-1469474968028-56623f02e42e?w=1280&q=80",
    "https://images.unsplash.com/photo-1472214103451-9374bd1c798e?w=1280&q=80",
    "https://images.unsplash.com/photo-1433086966358-54859d0ed716?w=1280&q=80",
    "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=1280&q=80",
    "https://images.unsplash.com/photo-1419242902214-272b3f66ee7a?w=1280&q=80",
    "https://images.unsplash.com/photo-1470770903676-69b98201ea1c?w=1280&q=80",
    "https://images.unsplash.com/photo-1447752875215-b2761acb3c5d?w=1280&q=80",
    "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?w=1280&q=80",
    "https://images.unsplash.com/photo-1519681393784-d120267933ba?w=1280&q=80",
    "https://images.unsplash.com/photo-1475924156734-496f6cac6ec1?w=1280&q=80",
    "https://images.unsplash.com/photo-1418065460487-3e41a6c84dc5?w=1280&q=80",
    "https://images.unsplash.com/photo-1444703686981-a3abbc4d4fe3?w=1280&q=80",
    "https://images.unsplash.com/photo-1483728642387-6c3bdd6c93c5?w=1280&q=80",
]


@dataclass
class Background:
    image: np.ndarray
    labels: list[tuple[int, tuple[int, int, int, int]]] = field(default_factory=list)


def procedural_background(rng: np.random.Generator, width: int = 1280, height: int = 720) -> np.ndarray:
    horizon = int(rng.integers(int(height * 0.38), int(height * 0.58)))
    sky = np.zeros((height, width, 3), dtype=np.float32)
    top = rng.uniform(40, 210, size=3)
    mid = rng.uniform(80, 230, size=3)
    if rng.random() < 0.25:
        top = rng.uniform(8, 40, size=3)
        mid = rng.uniform(20, 70, size=3)
    for y in range(horizon):
        t = y / max(horizon, 1)
        sky[y, :] = top * (1 - t) + mid * t
    asphalt = rng.uniform(25, 90)
    for y in range(horizon, height):
        shade = asphalt + (y - horizon) / max(height - horizon, 1) * 28
        sky[y, :] = shade
    noise = rng.normal(0, 6, size=sky.shape).astype(np.float32)
    return np.clip(sky + noise, 0, 255).astype(np.uint8)


def _warp(rgba: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = rgba.shape[:2]
    jitter = float(min(h, w)) * float(rng.uniform(0.02, 0.10))
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = src + rng.normal(0, jitter / 3, size=src.shape).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(rgba, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def _alpha_bbox(rgba: np.ndarray) -> tuple[int, int, int, int] | None:
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha > 16)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _match_scene(sign: np.ndarray, patch: np.ndarray) -> np.ndarray:
    """Tint and scale the sign so its whites follow the patch, not #ffffff."""
    out = sign.copy()
    alpha = out[:, :, 3]
    opaque = alpha > 16
    if int(opaque.sum()) < 16 or patch.size == 0:
        return out
    weights = np.array([0.114, 0.587, 0.299], dtype=np.float32)
    pixels = out[:, :, :3][opaque].astype(np.float32)
    patch_f = patch.reshape(-1, 3).astype(np.float32)
    sign_lum = pixels @ weights
    patch_lum = patch_f @ weights
    scale = float(np.clip(patch_lum.std() / (sign_lum.std() + 1e-3), 0.55, 1.40))
    shift = float(patch_lum.mean() - sign_lum.mean() * scale)
    tint = np.clip(patch_f.mean(axis=0) / 145.0, 0.62, 1.38)
    matched = pixels * scale * tint + shift * 0.55
    out[:, :, :3][opaque] = np.clip(matched, 0, 255).astype(np.uint8)
    return out


def _contact_shadow(canvas: np.ndarray, x: int, y: int, alpha: np.ndarray, rng: np.random.Generator) -> None:
    sh, sw = alpha.shape
    kernel = max(3, int(min(sh, sw) * 0.08) | 1)
    blur = cv2.GaussianBlur(alpha, (kernel, kernel), 0)
    ox = int(rng.integers(1, max(2, sw // 18)))
    oy = int(rng.integers(1, max(2, sh // 14)))
    bh, bw = canvas.shape[:2]
    y0, x0 = y + oy, x + ox
    y1, x1 = min(bh, y0 + sh), min(bw, x0 + sw)
    if y1 <= y0 or x1 <= x0:
        return
    region = canvas[y0:y1, x0:x1].astype(np.float32)
    shadow = (blur[: y1 - y0, : x1 - x0].astype(np.float32) / 255.0) * 0.35
    region *= 1.0 - shadow[..., None]
    canvas[y0:y1, x0:x1] = np.clip(region, 0, 255).astype(np.uint8)


def paste_sign(
    background: np.ndarray,
    rgba: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    sign = _warp(rgba, rng)
    if rng.random() < 0.4:
        k = int(rng.choice([3, 5]))
        rgb = cv2.GaussianBlur(sign[:, :, :3], (k, k), 0)
        a = cv2.GaussianBlur(sign[:, :, 3], (k, k), 0)
        sign = np.dstack([rgb, a])
    local = _alpha_bbox(sign)
    if local is None:
        return None
    bh, bw = background.shape[:2]
    sh, sw = sign.shape[:2]
    if sw >= bw or sh >= bh:
        return None
    if sw < bw // 3 and rng.random() < 0.8:
        if rng.random() < 0.5:
            x = int(rng.integers(0, max(1, bw // 3 - sw + 1)))
        else:
            x = int(rng.integers(min(bw - sw, (2 * bw) // 3), bw - sw + 1))
    else:
        x = int(rng.integers(0, bw - sw + 1))
    ymin = min(int(bh * 0.30), bh - sh)
    ymax = min(bh - sh, max(ymin, int(bh * 0.72) - sh))
    y = int(rng.integers(ymin, ymax + 1))
    x1, y1, x2, y2 = local
    box = (x + x1, y + y1, x + x2, y + y2)
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        return None
    roi = background[y : y + sh, x : x + sw]
    sign = _match_scene(sign, roi)
    out = background.copy()
    _contact_shadow(out, x, y, sign[:, :, 3], rng)
    roi = out[y : y + sh, x : x + sw]
    alpha = sign[:, :, 3:4].astype(np.float32) / 255.0
    blended = sign[:, :, :3].astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
    out[y : y + sh, x : x + sw] = blended.astype(np.uint8)
    return out, box


def grade_image(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Brightness, contrast, gamma, saturation, noise and blur on the whole frame."""
    out = image.astype(np.float32)
    contrast = float(rng.uniform(0.72, 1.32))
    brightness = float(rng.uniform(-28, 28))
    out = out * contrast + brightness
    gamma = float(rng.uniform(0.72, 1.38))
    out = np.clip(out, 0, 255)
    out = 255.0 * np.power(out / 255.0, gamma)
    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.65, 1.30)), 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * float(rng.uniform(0.80, 1.18)), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    if rng.random() < 0.7:
        out += rng.normal(0, float(rng.uniform(2.0, 9.0)), size=out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / float(area_a + area_b - inter)


def _read_yolo_labels(path: Path, width: int, height: int) -> list[tuple[int, tuple[int, int, int, int]]]:
    if not path.exists():
        return []
    boxes: list[tuple[int, tuple[int, int, int, int]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cid, x, y, w, h = line.split()
        cx, cy, bw, bh = float(x) * width, float(y) * height, float(w) * width, float(h) * height
        x1, y1 = int(cx - bw / 2), int(cy - bh / 2)
        x2, y2 = int(cx + bw / 2), int(cy + bh / 2)
        boxes.append((int(cid), (x1, y1, x2, y2)))
    return boxes


def download_road_backgrounds(out_dir: Path | None = None) -> Path:
    import urllib.request

    out_dir = out_dir or (REPO_ROOT / "data" / "backgrounds" / "roads")
    out_dir.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "RoadSignAI/1.0 (dataset)")]
    for i, url in enumerate(ROAD_PHOTO_URLS):
        dest = out_dir / f"road_{i:02d}.jpg"
        if dest.exists() and dest.stat().st_size > 10_000:
            continue
        try:
            with opener.open(url, timeout=40) as resp:
                data = resp.read()
            if len(data) < 5000:
                continue
            dest.write_bytes(data)
            print(f"[bg] {dest.name} {len(data)}")
        except Exception as exc:
            print(f"[bg] skip {i}: {exc}")
    return out_dir


def load_gtsdb_backgrounds() -> list[Background]:
    image_dir = REPO_ROOT / "data" / "processed" / "gtsdb_dgt" / "images" / "train"
    label_dir = REPO_ROOT / "data" / "processed" / "gtsdb_dgt" / "labels" / "train"
    out: list[Background] = []
    if not image_dir.exists():
        return out
    for path in sorted(image_dir.glob("*.jpg")):
        image = cv2.imread(str(path))
        if image is None:
            continue
        h, w = image.shape[:2]
        labels = _read_yolo_labels(label_dir / f"{path.stem}.txt", w, h)
        out.append(Background(image=image, labels=labels))
    return out


def load_road_photos(directory: Path | None = None) -> list[Background]:
    directory = directory or (REPO_ROOT / "data" / "backgrounds" / "roads")
    out: list[Background] = []
    if not directory.exists():
        return out
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        image = cv2.imread(str(path))
        if image is not None:
            out.append(Background(image=image))
    return out


def collect_backgrounds(extra_dir: Path | None = None) -> list[Background]:
    items = load_gtsdb_backgrounds() + load_road_photos(extra_dir)
    return items


def _cached_render(
    sign,
    side: int,
    catalog_dir: Path | None,
    cache: dict[tuple[str, int], np.ndarray],
) -> np.ndarray:
    bucket = int(max(24, round(side / 8) * 8))
    key = (sign.key, bucket)
    if key not in cache:
        cache[key] = render_sign(sign, bucket, catalog_dir)
    rgba = cache[key]
    if rgba.shape[0] != side:
        rgba = cv2.resize(rgba, (side, side), interpolation=cv2.INTER_AREA)
    return rgba


def _pick_side(
    rng: np.random.Generator,
    frame: np.ndarray,
    copy_i: int,
    bins: tuple[tuple[int, int], ...] | None = None,
) -> int:
    bins = bins or SIZE_BINS
    lo, hi = bins[copy_i % len(bins)]
    cap = max(lo + 1, min(frame.shape[0], frame.shape[1]) // 3)
    hi = min(hi, cap)
    lo = min(lo, hi - 1) if hi > lo else max(8, hi - 8)
    return int(rng.integers(lo, hi))


def synthesize_dataset(
    out_dir: Path | None = None,
    background_dir: Path | None = None,
    svg_dir: Path | None = None,
    n_per_class: int = 200,
    seed: int = 42,
    taxonomy: Taxonomy | None = None,
    only_keys: list[str] | None = None,
    wipe: bool = True,
    size_bins: tuple[tuple[int, int], ...] | None = None,
) -> Path:
    taxonomy = taxonomy or load_taxonomy()
    absent = missing_keys(taxonomy, svg_dir)
    if absent:
        raise FileNotFoundError(f"Missing Commons artwork for {absent}")
    out_dir = out_dir or (REPO_ROOT / "data" / "processed" / "synthetic")
    image_dir = out_dir / "images" / "train"
    label_dir = out_dir / "labels" / "train"
    if wipe:
        if image_dir.exists():
            for old in image_dir.glob("*"):
                old.unlink()
        if label_dir.exists():
            for old in label_dir.glob("*"):
                old.unlink()
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    backgrounds = collect_backgrounds(background_dir)
    rng = np.random.default_rng(seed)
    cache: dict[tuple[str, int], np.ndarray] = {}
    written = 0
    bins = size_bins or SIZE_BINS
    wanted = {key for key in only_keys} if only_keys else None
    for sign in taxonomy.classes:
        if wanted is not None and sign.key not in wanted:
            continue
        for copy_i in range(n_per_class):
            if backgrounds:
                src = backgrounds[int(rng.integers(0, len(backgrounds)))]
                canvas = src.image.copy()
                kept = list(src.labels)
            else:
                canvas = procedural_background(rng)
                kept = []
            pasted = None
            for _ in range(8):
                side = _pick_side(rng, canvas, copy_i, bins)
                pasted = paste_sign(canvas, _cached_render(sign, side, svg_dir, cache), rng)
                if pasted is None:
                    continue
                _, box = pasted
                if any(_iou(box, existing[1]) > 0.15 for existing in kept):
                    continue
                break
            if pasted is None:
                continue
            canvas, box = pasted
            labels = kept + [(sign.id, box)]
            if rng.random() < 0.25:
                other = taxonomy.classes[int(rng.integers(0, taxonomy.n_classes))]
                extra = paste_sign(
                    canvas,
                    _cached_render(other, _pick_side(rng, canvas, copy_i + 1, bins), svg_dir, cache),
                    rng,
                )
                if extra is not None and all(_iou(extra[1], item[1]) < 0.12 for item in labels):
                    canvas, extra_box = extra
                    labels.append((other.id, extra_box))
            canvas = grade_image(canvas, rng)
            stem = f"{sign.key}_{copy_i:03d}"
            cv2.imwrite(str(image_dir / f"{stem}.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            h, w = canvas.shape[:2]
            lines = []
            for class_id, (x1, y1, x2, y2) in labels:
                x, y, bw, bh = box_to_yolo(x1, y1, x2, y2, w, h)
                if bw <= 0 or bh <= 0:
                    continue
                lines.append(f"{class_id} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")
            (label_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            written += 1
        print(f"[synthetic] {sign.key} {n_per_class} done")
    print(f"[synthetic] wrote {written} images -> {out_dir}")
    return out_dir


def write_augmented_yaml(
    yaml_path: Path | None = None,
    taxonomy: Taxonomy | None = None,
) -> Path:
    taxonomy = taxonomy or load_taxonomy()
    yaml_path = yaml_path or (REPO_ROOT / "configs" / "data" / "dgt_augmented.yaml")
    processed = REPO_ROOT / "data" / "processed"
    train = ["gtsdb_dgt/images/train", "synthetic/images/train"]
    # Validation is hand-labelled GTSDB only. video_mine labels come from the
    # detector itself and hard_cases from template matching: putting them in
    # val would make early stopping reward agreeing with those labels.
    val = ["gtsdb_dgt/images/val"]
    extra_train = (
        ("hard_cases/images/train", processed / "hard_cases" / "images" / "train"),
        ("video_mine/images/train", processed / "video_mine" / "images" / "train"),
    )
    for rel, path in extra_train:
        if path.exists() and any(path.glob("*.jpg")):
            train.insert(1, rel)
    rel_root = Path(os.path.relpath(processed.resolve(), yaml_path.parent.resolve()))
    dump_yaml(
        yaml_path,
        {
            "path": str(rel_root).replace("\\", "/"),
            "train": train,
            "val": val,
            "test": "gtsdb_dgt/images/test",
            "names": taxonomy.ultralytics_names(),
            "nc": taxonomy.n_classes,
        },
    )
    print(f"[data] wrote {yaml_path}")
    return yaml_path
