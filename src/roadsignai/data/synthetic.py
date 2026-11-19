"""Paste official DGT artwork onto road photos with lighting matched to the scene."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.data.gtsdb import box_to_yolo
from roadsignai.data.sign_svg import missing_keys, n_variants, render_sign
from roadsignai.io import dump_yaml
from roadsignai.taxonomy import Taxonomy, load_taxonomy

# Fallback size bins (px, longer side) for callers that ask for them explicitly.
SIZE_BINS = ((16, 36), (36, 64), (64, 128))

# Unsplash photos (Unsplash license) that actually show a road. Earlier versions
# also pasted signs onto beaches, galaxies and food; those are gone.
ROAD_PHOTO_URLS = {
    0: "https://images.unsplash.com/photo-1449824913935-59a10b8d2000?w=1280&q=80",
    2: "https://images.unsplash.com/photo-1470115636492-6d2b56f9146d?w=1280&q=80",
    3: "https://images.unsplash.com/photo-1469854523086-cc02fe5d8800?w=1280&q=80",
    13: "https://images.unsplash.com/photo-1500530855697-b586d89ba3ee?w=1280&q=80",
}

GTSDB_W = 1360


@dataclass
class Background:
    image: np.ndarray
    labels: list[tuple[int, tuple[int, int, int, int]]] = field(default_factory=list)
    name: str = "procedural"  # GTSDB stem or road photo stem; lets CV folds drop leaked images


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


def _draw_pole(canvas: np.ndarray, box: tuple[int, int, int, int], rng: np.random.Generator) -> None:
    """Grey post under the sign so it does not float in mid-air like a sticker."""
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1)
    bh, bw = canvas.shape[:2]
    width = max(1, int(round(side * float(rng.uniform(0.05, 0.09)))))
    cx = (x1 + x2) // 2 + int(rng.integers(-1, 2))
    top = y2 - max(1, side // 10)
    bottom = min(bh, y2 + int(side * float(rng.uniform(0.8, 3.0))))
    xa, xb = max(0, cx - width // 2), min(bw, cx - width // 2 + width)
    if bottom <= top or xb <= xa:
        return
    patch = canvas[top:bottom, xa:xb].astype(np.float32)
    grey = float(rng.uniform(70, 170))
    tone = np.array([grey, grey, grey * float(rng.uniform(0.95, 1.05))], dtype=np.float32)
    canvas[top:bottom, xa:xb] = np.clip(patch * 0.25 + tone * 0.75, 0, 255).astype(np.uint8)


def paste_sign(
    background: np.ndarray,
    rgba: np.ndarray,
    rng: np.random.Generator,
    center: tuple[float, float] | None = None,
    pole: bool = False,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Paste one sign. `center` is a relative (x, y) target, e.g. sampled from real boxes."""
    sign = _warp(rgba, rng)
    if rng.random() < 0.4 and min(sign.shape[:2]) >= 24:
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
    if center is not None:
        x = int(round(center[0] * bw - sw / 2))
        y = int(round(center[1] * bh - sh / 2))
        x = int(np.clip(x, 0, bw - sw))
        y = int(np.clip(y, 0, bh - sh))
    else:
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
    if pole:
        _draw_pole(out, box, rng)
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
    for i, url in ROAD_PHOTO_URLS.items():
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
        out.append(Background(image=image, labels=labels, name=f"gtsdb:{path.stem}"))
    return out


def load_road_photos(directory: Path | None = None) -> list[Background]:
    directory = directory or (REPO_ROOT / "data" / "backgrounds" / "roads")
    out: list[Background] = []
    if not directory.exists():
        return out
    keep = {f"road_{i:02d}" for i in ROAD_PHOTO_URLS}
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or path.stem not in keep:
            continue
        image = cv2.imread(str(path))
        if image is not None:
            out.append(Background(image=image, name=f"photo:{path.stem}"))
    return out


def collect_backgrounds(extra_dir: Path | None = None) -> list[Background]:
    items = load_gtsdb_backgrounds() + load_road_photos(extra_dir)
    return items


def _cached_render(
    sign,
    side: int,
    catalog_dir: Path | None,
    cache: dict[tuple[str, int, int], np.ndarray],
    variant: int = 0,
) -> np.ndarray:
    """Render big, then shrink with INTER_AREA: small signs get real anti-aliasing."""
    bucket = int(max(64, round(side * 2 / 32) * 32))
    key = (sign.key, variant, bucket)
    if key not in cache:
        cache[key] = render_sign(sign, bucket, catalog_dir, variant=variant)
    rgba = cache[key]
    h, w = rgba.shape[:2]
    scale = side / float(max(h, w))
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(rgba, size, interpolation=cv2.INTER_AREA)


@dataclass
class RealBoxStats:
    """Relative widths and centres of hand-labelled GTSDB-train boxes."""

    widths: np.ndarray  # box width / image width
    centers: np.ndarray  # (N, 2) relative x, y
    counts: dict[int, int]  # train boxes per class id


def real_box_stats(taxonomy: Taxonomy | None = None) -> RealBoxStats:
    taxonomy = taxonomy or load_taxonomy()
    label_dir = REPO_ROOT / "data" / "processed" / "gtsdb_dgt" / "labels" / "train"
    widths: list[float] = []
    centers: list[tuple[float, float]] = []
    counts = {c.id: 0 for c in taxonomy.classes}
    for path in sorted(label_dir.glob("*.txt")) if label_dir.exists() else []:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cid, x, y, w, _h = line.split()
            widths.append(float(w))
            centers.append((float(x), float(y)))
            counts[int(cid)] = counts.get(int(cid), 0) + 1
    # Other hand-labelled train sources count towards the per-class top-up, but
    # sizes and positions stay GTSDB's (dashcam framing).
    for extra in ("uah_dgt",):
        extra_dir = REPO_ROOT / "data" / "processed" / extra / "labels" / "train"
        for path in sorted(extra_dir.glob("*.txt")) if extra_dir.exists() else []:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    cid = int(line.split()[0])
                    counts[cid] = counts.get(cid, 0) + 1
    if not widths:
        # GTSDB not prepared: log-normal around 38 px of 1360, the real median.
        rng = np.random.default_rng(0)
        widths = list(np.clip(rng.lognormal(np.log(38), 0.45, 2000), 16, 128) / GTSDB_W)
        centers = [(float(rng.choice([0.2, 0.8])), 0.5) for _ in range(2000)]
    return RealBoxStats(np.asarray(widths), np.asarray(centers), counts)


def _pick_side(
    rng: np.random.Generator,
    frame: np.ndarray,
    stats: RealBoxStats,
    bins: tuple[tuple[int, int], ...] | None = None,
    copy_i: int = 0,
) -> int:
    """Longer side in px. Default: a real GTSDB width, rescaled to this frame, ±15 %."""
    if bins:
        lo, hi = bins[copy_i % len(bins)]
        return int(rng.integers(lo, max(lo + 1, hi)))
    rel = float(stats.widths[int(rng.integers(0, len(stats.widths)))])
    side = rel * frame.shape[1] * float(rng.uniform(0.85, 1.15))
    return int(np.clip(round(side), 16, max(17, min(frame.shape[:2]) // 3)))


def _pick_center(rng: np.random.Generator, stats: RealBoxStats) -> tuple[float, float]:
    cx, cy = stats.centers[int(rng.integers(0, len(stats.centers)))]
    return (
        float(np.clip(cx + rng.normal(0, 0.04), 0.02, 0.98)),
        float(np.clip(cy + rng.normal(0, 0.03), 0.05, 0.95)),
    )


def plan_counts(
    taxonomy: Taxonomy,
    stats: RealBoxStats,
    target_per_class: int = 60,
    min_per_class: int = 10,
    n_per_class: int | None = None,
) -> dict[str, int]:
    """Top up each class to `target_per_class` instances; never fewer than `min_per_class`.

    Rare classes (P-13b, P-17a, R-301_90 ...) get most of the synthetic budget and
    frequent ones (R-301_50, R-1, R-3) only a few, so synthetic data fills gaps
    instead of drowning the 741 real GTSDB boxes.
    """
    if n_per_class is not None:
        return {c.key: n_per_class for c in taxonomy.classes}
    return {
        c.key: max(min_per_class, target_per_class - stats.counts.get(c.id, 0))
        for c in taxonomy.classes
    }


def synthesize_dataset(
    out_dir: Path | None = None,
    background_dir: Path | None = None,
    svg_dir: Path | None = None,
    n_per_class: int | None = None,
    seed: int = 42,
    taxonomy: Taxonomy | None = None,
    only_keys: list[str] | None = None,
    wipe: bool = True,
    size_bins: tuple[tuple[int, int], ...] | None = None,
    target_per_class: int = 60,
    min_per_class: int = 10,
    pole_prob: float = 0.6,
) -> Path:
    taxonomy = taxonomy or load_taxonomy()
    absent = missing_keys(taxonomy, svg_dir)
    if absent:
        raise FileNotFoundError(f"Missing Commons SVG for {absent}")
    out_dir = out_dir or (REPO_ROOT / "data" / "processed" / "synthetic")
    image_dir = out_dir / "images" / "train"
    label_dir = out_dir / "labels" / "train"
    if wipe:
        for folder in (image_dir, label_dir):
            if folder.exists():
                for old in folder.glob("*"):
                    old.unlink()
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    backgrounds = collect_backgrounds(background_dir)
    stats = real_box_stats(taxonomy)
    plan = plan_counts(taxonomy, stats, target_per_class, min_per_class, n_per_class)
    rng = np.random.default_rng(seed)
    cache: dict[tuple[str, int, int], np.ndarray] = {}
    n_var = {c.key: n_variants(c, svg_dir) for c in taxonomy.classes}
    written = 0
    manifest_path = out_dir / "manifest.csv"
    manifest: dict[str, str] = {}
    if not wipe and manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines()[1:]:
            stem, _, bg = line.partition(",")
            manifest[stem] = bg
    wanted = set(only_keys) if only_keys else None
    for sign in taxonomy.classes:
        if wanted is not None and sign.key not in wanted:
            continue
        for copy_i in range(plan[sign.key]):
            if backgrounds:
                src = backgrounds[int(rng.integers(0, len(backgrounds)))]
                canvas = src.image.copy()
                kept = list(src.labels)
                bg_name = src.name
            else:
                canvas = procedural_background(rng)
                kept = []
                bg_name = "procedural"
            pasted = None
            for _ in range(12):
                side = _pick_side(rng, canvas, stats, size_bins, copy_i)
                variant = copy_i % max(1, n_var[sign.key])
                candidate = paste_sign(
                    canvas,
                    _cached_render(sign, side, svg_dir, cache, variant),
                    rng,
                    center=_pick_center(rng, stats),
                    pole=rng.random() < pole_prob,
                )
                if candidate is None:
                    continue
                if any(_iou(candidate[1], existing[1]) > 0.0 for existing in kept):
                    continue  # never cover a real, labelled sign
                pasted = candidate
                break
            if pasted is None:
                continue
            canvas, box = pasted
            labels = kept + [(sign.id, box)]
            if rng.random() < 0.25:
                other = taxonomy.classes[int(rng.integers(0, taxonomy.n_classes))]
                extra = paste_sign(
                    canvas,
                    _cached_render(
                        other,
                        _pick_side(rng, canvas, stats, size_bins, copy_i + 1),
                        svg_dir,
                        cache,
                        int(rng.integers(0, max(1, n_var[other.key]))),
                    ),
                    rng,
                    center=_pick_center(rng, stats),
                    pole=rng.random() < pole_prob,
                )
                if extra is not None and all(_iou(extra[1], item[1]) == 0.0 for item in labels):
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
            manifest[stem] = bg_name
            written += 1
        print(f"[synthetic] {sign.key} {plan[sign.key]} done")
    manifest_path.write_text(
        "stem,background\n" + "".join(f"{s},{b}\n" for s, b in sorted(manifest.items())), encoding="utf-8"
    )
    print(f"[synthetic] wrote {written} images -> {out_dir}")
    return out_dir


def _has_images(path: Path) -> bool:
    return path.exists() and any(path.glob("*.jpg"))


def write_augmented_yaml(
    yaml_path: Path | None = None,
    taxonomy: Taxonomy | None = None,
    include_dfg: bool = False,
) -> Path:
    """Merged training yaml. Only folders that exist on disk are listed.

    With `include_dfg`, DFG train joins the training set and DFG test joins
    validation (it is hand-labelled, so it is a fair, much larger val set).
    DFG is CC BY-NC-SA: it gets its own yaml so the default stays license-clean.
    """
    taxonomy = taxonomy or load_taxonomy()
    name = "dgt_augmented_dfg.yaml" if include_dfg else "dgt_augmented.yaml"
    yaml_path = yaml_path or (REPO_ROOT / "configs" / "data" / name)
    processed = REPO_ROOT / "data" / "processed"
    train = ["gtsdb_dgt/images/train"]
    # Validation is hand-labelled data only. video_mine labels come from the
    # detector itself and hard_cases from template matching: putting them in
    # val would make early stopping reward agreeing with those labels.
    val = ["gtsdb_dgt/images/val"]
    for rel in (
        "uah_dgt/images/train",
        "hard_cases/images/train",
        "video_mine/images/train",
        "synthetic/images/train",
    ):
        if _has_images(processed / rel):
            train.append(rel)
    if include_dfg:
        if not _has_images(processed / "dfg_dgt" / "images" / "train"):
            raise FileNotFoundError("DFG not prepared. Run `roadsignai download dfg` and `roadsignai prepare --dfg`.")
        train.append("dfg_dgt/images/train")
        val.append("dfg_dgt/images/val")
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
