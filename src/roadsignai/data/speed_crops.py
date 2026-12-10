"""Crops for the speed-limit reader: real R-301 boxes plus Spanish catalogue renders.

The detector finds speed-limit signs but often reads the wrong number on Spanish
roads (80 as 60, 30 as 50, 90 as 50), even on signs 100+ px tall: its real
training data is German and Slovenian (DIN digits, white plate), while Spanish
signs use rounder digits and road works use a yellow plate. The reader is a
small classifier that only sees the crop and only decides the number.

Real crops come from train splits only (GTSDB, UAH, DFG) and from GTSDB/DFG val.
GTSRB is not used: it holds the GTSDB test signs. The UAH and GTSDB test splits
are never read here.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.taxonomy import Taxonomy, load_taxonomy

PROCESSED = REPO_ROOT / "data" / "processed"
CROP_DIR = PROCESSED / "speed_crops"
# Real crops are saved with this much context around the box so training can
# re-crop with jitter; inference crops use READ_PAD.
SAVE_PAD = 0.35
READ_PAD = 0.15
SOURCES = {
    "train": ("gtsdb_dgt/labels/train", "uah_dgt/labels/train", "dfg_dgt/labels/train"),
    "val": ("gtsdb_dgt/labels/val", "dfg_dgt/labels/val"),
}
MIN_SIDE = 10
# Spanish works signs (TP-301): yellow plate, RAL 1003 in BGR.
WORKS_YELLOW = np.array([0, 181, 247], dtype=np.float32)


def speed_keys(taxonomy: Taxonomy | None = None) -> list[str]:
    """R-301 classes in taxonomy-id order; index i of the reader is speed_keys()[i]."""
    taxonomy = taxonomy or load_taxonomy()
    return [c.key for c in taxonomy.classes if c.key.startswith("R-301_")]


def pad_box(xyxy, width: int, height: int, pad: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    bw, bh = x2 - x1, y2 - y1
    return (
        int(max(0, round(x1 - bw * pad))),
        int(max(0, round(y1 - bh * pad))),
        int(min(width, round(x2 + bw * pad))),
        int(min(height, round(y2 + bh * pad))),
    )


def _label_boxes(label_path: Path, width: int, height: int):
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cid, x, y, w, h = line.split()
        cx, cy, bw, bh = float(x) * width, float(y) * height, float(w) * width, float(h) * height
        yield int(cid), (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)


def extract_real_crops(out_dir: Path | None = None, taxonomy: Taxonomy | None = None) -> dict[str, dict[str, int]]:
    """Write `{split}/{key}/{source}_{stem}_{i}.png` plus the box inside each crop (`.txt`, xyxy px)."""
    taxonomy = taxonomy or load_taxonomy()
    out_dir = out_dir or CROP_DIR
    keys = {taxonomy.by_key(k).id: k for k in speed_keys(taxonomy)}
    counts: dict[str, dict[str, int]] = {}
    for split, sources in SOURCES.items():
        counts[split] = {k: 0 for k in keys.values()}
        for key in keys.values():
            folder = out_dir / split / key
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.glob("*"):
                old.unlink()
        for source in sources:
            label_dir = PROCESSED / source
            image_dir = Path(str(label_dir).replace("/labels/", "/images/"))
            tag = source.split("/")[0].replace("_dgt", "")
            for label_path in sorted(label_dir.glob("*.txt")):
                wanted = [line for line in label_path.read_text().split("\n") if line.split()[:1] and int(line.split()[0]) in keys]
                if not wanted:
                    continue
                image_path = next(iter(image_dir.glob(f"{label_path.stem}.*")), None)
                image = cv2.imread(str(image_path)) if image_path else None
                if image is None:
                    continue
                height, width = image.shape[:2]
                for i, (cid, box) in enumerate(_label_boxes(label_path, width, height)):
                    if cid not in keys or min(box[2] - box[0], box[3] - box[1]) < MIN_SIDE:
                        continue
                    x1, y1, x2, y2 = pad_box(box, width, height, SAVE_PAD)
                    crop = image[y1:y2, x1:x2]
                    name = f"{tag}_{label_path.stem}_{i}"
                    cv2.imwrite(str(out_dir / split / keys[cid] / f"{name}.png"), crop)
                    inner = (box[0] - x1, box[1] - y1, box[2] - x1, box[3] - y1)
                    (out_dir / split / keys[cid] / f"{name}.txt").write_text(" ".join(f"{v:.1f}" for v in inner))
                    counts[split][keys[cid]] += 1
    return counts


def load_real_crops(split: str, keys: list[str], out_dir: Path | None = None) -> list[tuple[np.ndarray, tuple[float, ...], int]]:
    out_dir = out_dir or CROP_DIR
    items = []
    for idx, key in enumerate(keys):
        for png in sorted((out_dir / split / key).glob("*.png")):
            image = cv2.imread(str(png))
            box = tuple(float(v) for v in png.with_suffix(".txt").read_text().split())
            if image is not None and len(box) == 4:
                items.append((image, box, idx))
    return items


def to_works_yellow(rgba: np.ndarray) -> np.ndarray:
    """Recolour the white plate of a rendered sign to works yellow; digits and red ring stay."""
    out = rgba.copy()
    bgr = out[:, :, :3].astype(np.float32)
    whiteness = np.clip((bgr.min(axis=2) - 150.0) / 80.0, 0.0, 1.0)[..., None]
    out[:, :, :3] = np.clip(bgr * (1 - whiteness) + WORKS_YELLOW * whiteness, 0, 255).astype(np.uint8)
    return out


def jitter_crop(image: np.ndarray, box, rng: np.random.Generator, train: bool) -> np.ndarray:
    """Crop `box` with READ_PAD; in training also jitter pad, shift and aspect like a detector box."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    if train:
        bw, bh = x2 - x1, y2 - y1
        dx, dy = rng.normal(0, 0.06, 2) * (bw, bh)
        sx, sy = np.exp(rng.normal(0, 0.08, 2))
        cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
        x1, x2 = cx - bw * sx / 2, cx + bw * sx / 2
        y1, y2 = cy - bh * sy / 2, cy + bh * sy / 2
        pad = float(rng.uniform(0.02, 0.30))
    else:
        pad = READ_PAD
    a, b, c, d = pad_box((x1, y1, x2, y2), width, height, pad)
    crop = image[b:d, a:c]
    return crop if crop.size else image


def shrink(image: np.ndarray, box, sign_px: float) -> tuple[np.ndarray, tuple[float, ...]]:
    """Scale the image down so the sign box is `sign_px` tall, like a far sign in a dashcam frame.

    The reader then gets a genuinely small crop and enlarges it itself, exactly as
    at inference. Shrinking and enlarging back here instead would show it smooth
    blur, never the blocky few-pixel digits of a real far sign.
    """
    x1, y1, x2, y2 = box
    scale = sign_px / max(1e-6, y2 - y1)
    if scale >= 1:
        return image, tuple(box)
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return small, (x1 * scale, y1 * scale, x2 * scale, y2 * scale)


def random_sign_px(rng: np.random.Generator, low: float = 7.0, high: float = 48.0) -> float:
    """Sign height for training, log-uniform: as many 8-16 px signs as 24-48 px ones."""
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def degrade(crop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Blur, haze, exposure, colour cast, noise and JPEG, as on a far or dusk sign."""
    out = crop
    if rng.random() < 0.3:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    if rng.random() < 0.15:  # horizontal motion blur
        k = int(rng.integers(3, 7))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2] = 1.0 / k
        out = cv2.filter2D(out, -1, kernel)
    f = out.astype(np.float32)
    if rng.random() < 0.4:  # haze / washed-out dashcam: blend toward a flat sky-ish colour
        tone = rng.uniform(110, 230) * rng.uniform(0.85, 1.1, 3)
        f = f * (1 - (k := float(rng.uniform(0.15, 0.55)))) + tone.astype(np.float32) * k
    if rng.random() < 0.3:  # faded paint: pull colours toward grey
        grey = f.mean(axis=2, keepdims=True)
        f = grey + (f - grey) * float(rng.uniform(0.3, 0.8))
    f = f * float(rng.uniform(0.55, 1.35)) + float(rng.uniform(-35, 30))
    f *= rng.uniform(0.85, 1.15, 3).astype(np.float32)
    f = 255.0 * np.power(np.clip(f, 0, 255) / 255.0, float(rng.uniform(0.7, 1.5)))
    if rng.random() < 0.5:
        f += rng.normal(0, float(rng.uniform(2, 10)), f.shape)
    out = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 85))])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def stroke_weight(rgba: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Thinner or bolder digits: real Spanish plates mix several typefaces and weights."""
    r = int(rng.integers(-3, 4))
    if r == 0:
        return rgba
    out = rgba.copy()
    bgr = out[:, :, :3]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(r) + 1, 2 * abs(r) + 1))
    # Dark ink grows when the light plate is eroded, and shrinks when it is dilated.
    plate = cv2.dilate(bgr, kernel) if r < 0 else cv2.erode(bgr, kernel)
    inside = cv2.erode((out[:, :, 3] > 200).astype(np.uint8), kernel, iterations=3).astype(bool)
    out[:, :, :3][inside] = plate[inside]
    return out


# Inner white disc of an R-301, as a share of the outer radius (red ring outside it).
DISC_RADIUS = 0.74


def transplant_number(
    image: np.ndarray, box, render: np.ndarray, rng: np.random.Generator
) -> np.ndarray | None:
    """Paint the number of `render` (catalogue R-301, BGRA) into the white disc of a real sign.

    The real crop keeps its red ring, pole, background, light, blur and noise;
    only the inside of the disc changes. Without this the reader's real data has
    rounded (Slovenian/Spanish) digits only on 60s, 40s, 50s and 70s and German
    DIN digits on its 80s, so it learnt "real rounded digits, so not 80" and read
    clear Spanish 80s as 60. The catalogue numbers are recoloured to the real
    plate's white and ink levels and softened to the crop's sharpness. Returns
    None when the disc is too small or washed out to carry a number.
    """
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rx, ry = (x2 - x1) / 2 * DISC_RADIUS, (y2 - y1) / 2 * DISC_RADIUS
    if min(rx, ry) < 3:
        return None
    out = image.astype(np.float32)
    h, w = image.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    inside = dist < 0.9
    if inside.sum() < 9:
        return None
    # Catalogue disc, scaled to the real disc.
    rh, rw = render.shape[:2]
    k = DISC_RADIUS * 0.98
    crop = render[int(rh * (1 - k) / 2) : int(rh * (1 + k) / 2), int(rw * (1 - k) / 2) : int(rw * (1 + k) / 2)]
    dw, dh = max(2, int(round(2 * rx))), max(2, int(round(2 * ry)))
    disc = cv2.resize(crop[:, :, :3], (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float32)
    # Ink -> the darkest real disc pixels, plate -> the brightest, per channel.
    real = out[inside]
    lo, hi = np.percentile(real, 5, axis=0), np.percentile(real, 90, axis=0)
    if float((hi - lo).mean()) < 40:  # washed-out disc: the new number would not show
        return None
    ink = float(rng.uniform(0.0, 0.25))
    lo = lo + (hi - lo) * ink
    t = disc.mean(axis=2, keepdims=True) / 255.0
    disc = lo + (hi - lo) * t
    sigma = float(rng.uniform(0.3, 0.9)) * max(1.0, min(dw, dh) / 24)
    disc = cv2.GaussianBlur(disc, (0, 0), sigma)
    canvas = np.zeros_like(out)
    ox, oy = int(round(cx - dw / 2)), int(round(cy - dh / 2))
    a0, b0 = max(0, ox), max(0, oy)
    a1, b1 = min(w, ox + dw), min(h, oy + dh)
    if a1 <= a0 or b1 <= b0:
        return None
    canvas[b0:b1, a0:a1] = disc[b0 - oy : b1 - oy, a0 - ox : a1 - ox]
    alpha = np.clip((1.0 - dist) / 0.12, 0.0, 1.0)  # soft edge just inside the ring
    alpha[(yy < b0) | (yy >= b1) | (xx < a0) | (xx >= a1)] = 0
    blended = out * (1 - alpha[..., None]) + canvas * alpha[..., None]
    blended += rng.normal(0, float(np.std(real - real.mean(0)) * 0.05 + 1), blended.shape) * alpha[..., None]
    return np.clip(blended, 0, 255).astype(np.uint8)


class SyntheticSpeedSigns:
    """Catalogue R-301 renders pasted on road-photo patches, made fresh on every call."""

    def __init__(self, keys: list[str], taxonomy: Taxonomy | None = None, render_px: int = 160) -> None:
        from roadsignai.data.sign_svg import render_sign

        taxonomy = taxonomy or load_taxonomy()
        self.keys = keys
        self.renders = [render_sign(taxonomy.by_key(k), render_px) for k in keys]
        self.backgrounds = self._backgrounds()

    @staticmethod
    def _backgrounds() -> list[np.ndarray]:
        paths = sorted((REPO_ROOT / "data" / "backgrounds" / "roads").glob("*.jpg"))
        paths += sorted((PROCESSED / "gtsdb_dgt" / "images" / "train").glob("*.jpg"))[::10]
        images = [cv2.imread(str(p)) for p in paths]
        return [im for im in images if im is not None] or [np.full((400, 400, 3), 128, np.uint8)]

    def sample(self, idx: int, rng: np.random.Generator) -> tuple[np.ndarray, tuple[float, ...]]:
        sign = stroke_weight(self.renders[idx], rng)
        if rng.random() < 0.3:
            sign = to_works_yellow(sign)
        # Perspective and in-plane rotation.
        h, w = sign.shape[:2]
        border = int(0.25 * max(h, w))
        sign = cv2.copyMakeBorder(sign, border, border, border, border, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
        H, W = sign.shape[:2]
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        dst = src + rng.normal(0, 0.03 * W, src.shape).astype(np.float32)
        squeeze = float(rng.uniform(0.75, 1.0))  # signs seen at an angle look narrower
        dst[:, 0] = W / 2 + (dst[:, 0] - W / 2) * squeeze
        rot = cv2.getRotationMatrix2D((W / 2, H / 2), float(rng.normal(0, 4)), 1.0)
        warp = cv2.getPerspectiveTransform(src, dst)
        warp = np.vstack([rot, [0, 0, 1]]) @ warp
        sign = cv2.warpPerspective(sign, warp, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        ys, xs = np.where(sign[:, :, 3] > 16)
        box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        # Background patch the size of the canvas.
        bg = self.backgrounds[int(rng.integers(len(self.backgrounds)))]
        bh, bw = bg.shape[:2]
        side = int(rng.integers(min(H, W) // 2, max(min(H, W) // 2 + 1, min(bh, bw, 3 * max(H, W)))))
        side = max(8, min(side, bh, bw))
        y0, x0 = int(rng.integers(0, bh - side + 1)), int(rng.integers(0, bw - side + 1))
        patch = cv2.resize(bg[y0 : y0 + side, x0 : x0 + side], (W, H), interpolation=cv2.INTER_LINEAR)
        # Light the sign like the patch: dark scenes give dark signs.
        light = float(np.clip(patch.mean() / 128.0, 0.35, 1.25)) * float(rng.uniform(0.8, 1.1))
        alpha = sign[:, :, 3:4].astype(np.float32) / 255.0
        rgb = np.clip(sign[:, :, :3].astype(np.float32) * light, 0, 255)
        canvas = (rgb * alpha + patch.astype(np.float32) * (1 - alpha)).astype(np.uint8)
        return canvas, box
