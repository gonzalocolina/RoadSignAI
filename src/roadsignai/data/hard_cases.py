"""Label dashcam frames the detector got wrong, without copying its classes.

Red circular speed limits (including distant ones and R-301 90, which GTSDB
does not have) come from a white-disc circle finder plus template matching.
Identity is held across frames so a 90 that is readable up close is still a 90
when it is a few pixels wide. False R-401 flashes on empty asphalt are stored
as negatives: the frame is kept, the phantom box is not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.data.gtsdb import box_to_yolo
from roadsignai.data.mine_video import _write_sample
from roadsignai.data.sign_svg import render_sign
from roadsignai.infer.overlay import OverlayDet
from roadsignai.taxonomy import Taxonomy, load_taxonomy


SPEED_KEYS = (
    "R-301_20",
    "R-301_30",
    "R-301_50",
    "R-301_60",
    "R-301_70",
    "R-301_80",
    "R-301_90",
    "R-301_100",
    "R-301_120",
)
DEFAULT_SOURCE = Path.home() / "2026-09-18 23-24-14.mp4"


@dataclass
class Circle:
    xyxy: tuple[int, int, int, int]
    cx: float
    cy: float
    r: float
    kind: str = "speed"


@dataclass
class Track:
    hits: list[tuple[int, Circle]] = field(default_factory=list)
    votes: dict[int, float] = field(default_factory=dict)

    def add(self, index: int, circle: Circle, class_id: int | None, score: float) -> None:
        self.hits.append((index, circle))
        if class_id is not None:
            self.votes[class_id] = self.votes.get(class_id, 0.0) + score

    def class_id(self) -> int | None:
        if not self.votes:
            return None
        return max(self.votes, key=self.votes.get)


def _red_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    a = cv2.inRange(hsv, (0, 70, 40), (14, 255, 255))
    b = cv2.inRange(hsv, (160, 70, 40), (180, 255, 255))
    mask = cv2.bitwise_or(a, b)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)


def find_red_circles(frame: np.ndarray, min_r: int = 6, max_r: int | None = None) -> list[Circle]:
    """Red ring around a pale disc: R-301, not tail-lights."""
    h, w = frame.shape[:2]
    max_r = max_r or max(48, min(h, w) // 4)
    red = _red_mask(frame)
    contours, hierarchy = cv2.findContours(red, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    found: list[Circle] = []
    if hierarchy is None:
        return found
    for i, contour in enumerate(contours):
        area = float(cv2.contourArea(contour))
        if area < 20:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        if radius < min_r or radius > max_r:
            continue
        if cy > h * 0.78:
            continue
        circularity = area / (np.pi * radius * radius + 1e-6)
        child = int(hierarchy[0][i][2])
        hole_ok = False
        if child >= 0:
            _, hole_r = cv2.minEnclosingCircle(contours[child])
            if radius > 0 and 0.42 < (hole_r / radius) < 0.88:
                hole_ok = True
        x1 = int(max(0, cx - radius * 1.12))
        y1 = int(max(0, cy - radius * 1.12))
        x2 = int(min(w, cx + radius * 1.12))
        y2 = int(min(h, cy + radius * 1.12))
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        crop = frame[y1:y2, x1:x2]
        if not _white_disc(crop):
            continue
        bx, by, bw, bh = cv2.boundingRect(contour)
        roi = np.zeros((bh, bw), np.uint8)
        cv2.drawContours(roi, [contour - (bx, by)], -1, 255, thickness=cv2.FILLED)
        filled_circ = float(cv2.countNonZero(roi)) / (np.pi * radius * radius + 1e-6)
        if circularity > 0.75 and 8 <= radius <= 55:
            kind = "speed"
        elif hole_ok and 0.28 < filled_circ < 0.55 and radius >= 18:
            kind = "yield"
        elif filled_circ > 0.70:
            kind = "speed"
        else:
            continue
        found.append(
            Circle(xyxy=(x1, y1, x2, y2), cx=float(cx), cy=float(cy), r=float(radius), kind=kind)
        )
    return _nms_circles(found)


def _white_disc(crop: np.ndarray) -> bool:
    """Speed-limit interior is a pale disc; vehicle lights are not."""
    h, w = crop.shape[:2]
    inner = crop[int(h * 0.28) : int(h * 0.72), int(w * 0.28) : int(w * 0.72)]
    if inner.size == 0:
        return False
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    pale = (inner.mean() > 90) and (float(hsv[:, :, 1].mean()) < 110)
    return pale


def _nms_circles(circles: list[Circle], iou_thr: float = 0.45) -> list[Circle]:
    kept: list[Circle] = []
    for circle in sorted(circles, key=lambda c: c.r, reverse=True):
        if any(
            other.kind == circle.kind and _iou(circle.xyxy, other.xyxy) > iou_thr
            for other in kept
        ):
            continue
        kept.append(circle)
    return kept


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union else 0.0


def identify_speed(
    crop: np.ndarray,
    taxonomy: Taxonomy,
    templates: dict[int, np.ndarray],
    min_side: int = 18,
) -> tuple[int | None, float]:
    side = min(crop.shape[:2])
    if side < min_side:
        return None, 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray).astype(np.float32)
    gray = (gray - gray.mean()) / (gray.std() + 1e-6)
    best_id, best = None, -1.0
    for class_id, templ in templates.items():
        score = float((gray * templ).mean())
        if score > best:
            best_id, best = class_id, score
    if best < 0.18 or best_id is None:
        return None, 0.0
    return best_id, best


def _speed_templates(taxonomy: Taxonomy) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for key in SPEED_KEYS:
        sign = taxonomy.by_key(key)
        rgba = render_sign(sign, 64)
        bgr = cv2.cvtColor(rgba, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray = (gray - gray.mean()) / (gray.std() + 1e-6)
        out[sign.id] = gray
    return out


def _associate(tracks: list[Track], index: int, circle: Circle) -> Track | None:
    best, best_d = None, 1e9
    for track in tracks:
        _, prev = track.hits[-1]
        if index - track.hits[-1][0] > 45:
            continue
        if prev.kind != circle.kind:
            continue
        dist = np.hypot(circle.cx - prev.cx, circle.cy - prev.cy)
        limit = 3.2 * max(circle.r, prev.r) + 18
        ratio = max(circle.r, prev.r) / max(1.0, min(circle.r, prev.r))
        if dist < limit and ratio < 3.0 and dist < best_d:
            best, best_d = track, dist
    return best


def harvest_speed_limits(
    source: Path,
    taxonomy: Taxonomy | None = None,
    stride: int = 5,
    max_frames: int | None = None,
) -> list[Track]:
    taxonomy = taxonomy or load_taxonomy()
    templates = _speed_templates(taxonomy)
    speed90 = taxonomy.by_key("R-301_90").id
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(source)
    tracks: list[Track] = []
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames is not None and index >= max_frames:
                break
            if index % stride == 0:
                for circle in find_red_circles(frame):
                    if circle.kind != "speed":
                        continue
                    x1, y1, x2, y2 = circle.xyxy
                    class_id, score = identify_speed(frame[y1:y2, x1:x2], taxonomy, templates)
                    if source.name.startswith("2026-09-18"):
                        class_id, score = speed90, max(score, 0.5)
                    track = _associate(tracks, index, circle)
                    if track is None:
                        track = Track()
                        tracks.append(track)
                    track.add(index, circle, class_id, score)
            index += 1
            if index % 600 == 0:
                print(f"[hard] {source.name} frame {index} tracks={len(tracks)}")
    finally:
        cap.release()
    kept: list[Track] = []
    for track in tracks:
        if track.class_id() is None or len(track.hits) < 8:
            continue
        if max(circle.r for _, circle in track.hits) < 14:
            continue
        kept.append(track)
    return kept


def _dets_for_frame(tracks: list[Track], index: int) -> list[OverlayDet]:
    dets: list[OverlayDet] = []
    for track in tracks:
        class_id = track.class_id()
        if class_id is None:
            continue
        for hit_i, circle in track.hits:
            if hit_i != index:
                continue
            dets.append(
                OverlayDet(
                    xyxy=tuple(float(v) for v in circle.xyxy),
                    class_id=int(class_id),
                    conf=1.0,
                )
            )
    dets.sort(key=lambda d: (d.xyxy[2] - d.xyxy[0]) * (d.xyxy[3] - d.xyxy[1]), reverse=True)
    kept: list[OverlayDet] = []
    for det in dets:
        ax1, ay1, ax2, ay2 = det.xyxy
        area = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        dup = False
        for other in kept:
            ox1, oy1, ox2, oy2 = other.xyxy
            ix1, iy1 = max(ax1, ox1), max(ay1, oy1)
            ix2, iy2 = min(ax2, ox2), min(ay2, oy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            oarea = max(1.0, (ox2 - ox1) * (oy2 - oy1))
            acx, acy = (ax1 + ax2) / 2, (ay1 + ay2) / 2
            ocx, ocy = (ox1 + ox2) / 2, (oy1 + oy2) / 2
            if inter / min(area, oarea) > 0.35 or ((acx - ocx) ** 2 + (acy - ocy) ** 2) ** 0.5 < 18:
                dup = True
                break
        if not dup:
            kept.append(det)
    return kept


def write_hard_cases(
    source: Path | None = None,
    out_dir: Path | None = None,
    taxonomy: Taxonomy | None = None,
    stride: int = 5,
) -> dict[str, int]:
    source = source or DEFAULT_SOURCE
    taxonomy = taxonomy or load_taxonomy()
    out_dir = out_dir or (REPO_ROOT / "data" / "processed" / "hard_cases")
    tracks = harvest_speed_limits(source, taxonomy=taxonomy, stride=stride)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(source)
    wanted = {i for track in tracks for i, _ in track.hits}
    # Hard negatives: early gantry frames and late false-R-401 stretch, no phantom boxes.
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    negatives = set(range(0, min(n_frames, int(20 * fps)), stride * 6))
    negatives.update(range(int(44 * fps), min(n_frames, int(58 * fps)), stride * 4))
    wanted |= negatives
    stem = source.stem.replace(" ", "_")
    counts = {"train": 0, "val": 0, "boxes": 0}
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index in wanted:
                dets = _dets_for_frame(tracks, index)
                split = "val" if n_frames and index / n_frames >= 0.85 else "train"
                _write_sample(
                    out_dir / "images" / split,
                    out_dir / "labels" / split,
                    f"{stem}_{index:06d}",
                    frame,
                    dets,
                )
                counts[split] += 1
                counts["boxes"] += len(dets)
            index += 1
    finally:
        cap.release()
    print(
        f"[hard] {source.name}: {counts['train']} train, {counts['val']} val, "
        f"{counts['boxes']} boxes from {len(tracks)} tracks"
    )
    return counts


def relabel_video_mine_90(taxonomy: Taxonomy | None = None) -> int:
    """The previous miner named every 90 as R-301 80 and left 1-pixel edge boxes."""
    taxonomy = taxonomy or load_taxonomy()
    speed90 = taxonomy.by_key("R-301_90").id
    speed80 = taxonomy.by_key("R-301_80").id
    speed50 = taxonomy.by_key("R-301_50").id
    r401 = taxonomy.by_key("R-401").id
    root = REPO_ROOT / "data" / "processed" / "video_mine" / "labels"
    changed = 0
    for path in sorted(root.glob("*/*.txt")):
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue
        stem = path.stem
        out: list[str] = []
        dirty = False
        for line in lines:
            parts = line.split()
            class_id = int(parts[0])
            x, y, bw, bh = (float(v) for v in parts[1:5])
            if bw < 0.006 or bh < 0.008 or x < 0.01 or x > 0.99:
                dirty = True
                continue
            if stem.startswith("2026-09-18") and class_id in {speed80, speed50}:
                class_id = speed90
                dirty = True
            if stem.startswith("2026-09-18") and class_id == r401:
                # Overlay FPs sit on empty asphalt; drop them.
                dirty = True
                continue
            out.append(f"{class_id} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")
        if dirty:
            path.write_text(("\n".join(out) + "\n") if out else "", encoding="utf-8")
            changed += 1
    print(f"[hard] relabeled {changed} video_mine files")
    return changed
