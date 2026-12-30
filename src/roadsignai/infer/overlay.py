from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from roadsignai.taxonomy import Taxonomy, load_taxonomy

# BGR
FAMILY_COLOR = {
    "prohibitory": (36, 36, 220),
    "warning": (0, 180, 255),
    "mandatory": (220, 120, 40),
    "priority": (40, 180, 40),
    "restriction_end": (180, 180, 180),
    "generic": (0, 200, 255),
}


@dataclass
class OverlayDet:
    xyxy: tuple[float, float, float, float]
    class_id: int
    conf: float
    track_id: int | None = None
    label: str | None = None
    # Speed limits re-read by the speed reader: its probability for each R-301 class.
    # `class_id` is then the most likely number and `conf` stays the detector's.
    class_probs: dict[int, float] | None = None


Rect = tuple[int, int, int, int]


def _overlap_area(a: Rect, b: Rect, pad: int = 0) -> int:
    ix = min(a[2] + pad, b[2]) - max(a[0] - pad, b[0])
    if ix <= 0:
        return 0
    iy = min(a[3] + pad, b[3]) - max(a[1] - pad, b[1])
    if iy <= 0:
        return 0
    return ix * iy


def _clamp_rect(x: int, y: int, lw: int, lh: int, w: int, h: int, margin: int) -> Rect:
    max_x = max(margin, w - margin - lw)
    max_y = max(margin, h - margin - lh)
    cx = max(margin, min(x, max_x))
    cy = max(margin, min(y, max_y))
    return (cx, cy, cx + lw, cy + lh)


def _rect_distance(a: Rect, b: Rect) -> tuple[int, int]:
    gx = max(0, max(b[0] - a[2], a[0] - b[2]))
    gy = max(0, max(b[1] - a[3], a[1] - b[3]))
    return gx, gy


def _edge_anchor(rect: Rect, target_x: float, target_y: float) -> tuple[int, int]:
    """Point on `rect`'s perimeter closest to `(target_x, target_y)`."""
    x1, y1, x2, y2 = rect
    ax = int(round(max(x1, min(target_x, x2))))
    ay = int(round(max(y1, min(target_y, y2))))
    if x1 < ax < x2 and y1 < ay < y2:
        dists = ((ax - x1, (x1, ay)), (x2 - ax, (x2, ay)), (ay - y1, (ax, y1)), (y2 - ay, (ax, y2)))
        return min(dists, key=lambda item: item[0])[1]
    return (ax, ay)


@dataclass
class _TrackLabelState:
    side: str  # "above", "below", "left", "right"
    rel_x: float
    rel_y: float
    rect: Rect
    last_frame: int
    width_by_len: dict[int, int] = field(default_factory=dict)


def _classify_side(rect: Rect, box: Rect) -> str:
    if rect[3] <= box[1]:
        return "above"
    if rect[1] >= box[3]:
        return "below"
    if rect[2] <= box[0]:
        return "left"
    return "right"


def _relative_offset(rect: Rect, box: Rect, side: str) -> tuple[float, float]:
    """Offset anchored to the box edge closest to the label so box growth doesn't drag the label inward."""
    x1, y1, x2, y2 = box
    bcx = (x1 + x2) * 0.5
    bcy = (y1 + y2) * 0.5
    lcx = (rect[0] + rect[2]) * 0.5
    lcy = (rect[1] + rect[3]) * 0.5
    if side == "above":
        return (lcx - bcx, float(rect[3] - y1))
    if side == "below":
        return (lcx - bcx, float(rect[1] - y2))
    if side == "left":
        return (float(rect[2] - x1), lcy - bcy)
    return (float(rect[0] - x2), lcy - bcy)


def _reconstruct_sticky(
    state: _TrackLabelState,
    box: Rect,
    lw: int,
    lh: int,
    frame_w: int,
    frame_h: int,
    margin: int,
) -> Rect:
    x1, y1, x2, y2 = box
    bcx = (x1 + x2) * 0.5
    bcy = (y1 + y2) * 0.5
    if state.side == "above":
        lx = int(round(bcx + state.rel_x - lw * 0.5))
        ly = int(round(y1 + state.rel_y - lh))
    elif state.side == "below":
        lx = int(round(bcx + state.rel_x - lw * 0.5))
        ly = int(round(y2 + state.rel_y))
    elif state.side == "left":
        lx = int(round(x1 + state.rel_x - lw))
        ly = int(round(bcy + state.rel_y - lh * 0.5))
    else:
        lx = int(round(x2 + state.rel_x))
        ly = int(round(bcy + state.rel_y - lh * 0.5))
    return _clamp_rect(lx, ly, lw, lh, frame_w, frame_h, margin)


class LabelLayout:
    """Stateful label placer for video streams.

    Remembers each track's side and relative offset from its bounding box so
    labels ride smoothly with their signs instead of jumping between candidate
    slots frame-to-frame. A label only moves if its sticky position actually
    collides with another label or sign box, and when it must move it prefers
    the smallest adjustment that preserves its side.
    """

    def __init__(self, max_stale_frames: int = 90) -> None:
        self._frame = 0
        self._max_stale = max_stale_frames
        self._tracks: dict[int, _TrackLabelState] = {}

    def begin_frame(self) -> None:
        self._frame += 1
        cutoff = self._frame - self._max_stale
        stale = [tid for tid, st in self._tracks.items() if st.last_frame < cutoff]
        for tid in stale:
            del self._tracks[tid]

    def stabilized_width(self, track_id: int | None, text_len: int, lw: int) -> int:
        if track_id is None:
            return lw
        st = self._tracks.get(track_id)
        if st is None:
            return lw
        prev = st.width_by_len.get(text_len)
        if prev is not None and abs(lw - prev) <= 12:
            return max(lw, prev)
        return lw

    def get(self, track_id: int | None) -> _TrackLabelState | None:
        if track_id is None:
            return None
        return self._tracks.get(track_id)

    def update(self, track_id: int | None, rect: Rect, box: Rect, text_len: int) -> None:
        if track_id is None:
            return
        side = _classify_side(rect, box)
        rel_x, rel_y = _relative_offset(rect, box, side)
        prev = self._tracks.get(track_id)
        widths = dict(prev.width_by_len) if prev is not None else {}
        lw = rect[2] - rect[0]
        widths[text_len] = max(lw, widths.get(text_len, 0))
        self._tracks[track_id] = _TrackLabelState(
            side=side,
            rel_x=rel_x,
            rel_y=rel_y,
            rect=rect,
            last_frame=self._frame,
            width_by_len=widths,
        )


def _place_label(
    box: Rect,
    lw: int,
    lh: int,
    frame_w: int,
    frame_h: int,
    placed_labels: list[Rect],
    all_boxes: list[Rect],
    gap: int,
    margin: int,
    box_pad: int,
    prev_state: _TrackLabelState | None = None,
) -> Rect:
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bcx = (x1 + x2) // 2
    bcy = (y1 + y2) // 2

    # Hysteresis: if the previous anchored placement still has zero collisions and
    # remains reasonably close to the sign, keep it without switching slots.
    if prev_state is not None:
        sticky = _reconstruct_sticky(prev_state, box, lw, lh, frame_w, frame_h, margin)
        sticky_label_ov = sum(_overlap_area(sticky, other, pad=gap) for other in placed_labels)
        sticky_box_ov = sum(_overlap_area(sticky, b, pad=box_pad) for b in all_boxes)
        gx, gy = _rect_distance(sticky, box)
        if sticky_label_ov == 0 and sticky_box_ov == 0 and gx <= max(lw, bw) * 0.6 and gy <= 2.5 * lh:
            return sticky

    xs = (
        x1,
        bcx - lw // 2,
        x2 - lw,
        x1 - lw - gap,
        x2 + gap,
    )
    y_above_0 = y1 - lh - gap
    y_below_0 = y2 + gap
    step_y = lh + gap

    candidates: set[Rect] = set()
    # Primary above and below, plus stacked rows above/below.
    for x in xs[:3]:
        candidates.add(_clamp_rect(x, y_above_0, lw, lh, frame_w, frame_h, margin))
        candidates.add(_clamp_rect(x, y_below_0, lw, lh, frame_w, frame_h, margin))
        for k in range(1, 7):
            candidates.add(_clamp_rect(x, y_above_0 - k * step_y, lw, lh, frame_w, frame_h, margin))
        for k in range(1, 4):
            candidates.add(_clamp_rect(x, y_below_0 + k * step_y, lw, lh, frame_w, frame_h, margin))

    # Beside the box (left / right).
    for x in xs[3:]:
        for y in (bcy - lh // 2, y1, y2 - lh, y_above_0, y_below_0):
            candidates.add(_clamp_rect(x, y, lw, lh, frame_w, frame_h, margin))

    # Edge-snapped candidates around already-placed labels so tightly packed clusters pack cleanly.
    for r in placed_labels:
        for x in xs[:3]:
            candidates.add(_clamp_rect(x, r[1] - lh - gap, lw, lh, frame_w, frame_h, margin))
            candidates.add(_clamp_rect(x, r[3] + gap, lw, lh, frame_w, frame_h, margin))
        for y in (y_above_0, y_below_0, bcy - lh // 2, r[1]):
            candidates.add(_clamp_rect(r[0] - lw - gap, y, lw, lh, frame_w, frame_h, margin))
            candidates.add(_clamp_rect(r[2] + gap, y, lw, lh, frame_w, frame_h, margin))

    prev_cx = (prev_state.rect[0] + prev_state.rect[2]) * 0.5 if prev_state is not None else 0.0
    prev_cy = (prev_state.rect[1] + prev_state.rect[3]) * 0.5 if prev_state is not None else 0.0

    def score(cand: Rect) -> tuple[int, int, float]:
        label_ov = sum(_overlap_area(cand, other, pad=gap) for other in placed_labels)
        box_ov = sum(_overlap_area(cand, b, pad=box_pad) for b in all_boxes)
        gx, gy = _rect_distance(cand, box)
        cand_cx = (cand[0] + cand[2]) * 0.5
        cand_cy = (cand[1] + cand[3]) * 0.5
        # Prefer staying close to the sign, above rather than below, and aligned with the box.
        below_pen = 0.45 * lh if cand[1] >= y2 else 0.0
        side_pen = 0.25 * lh if (cand[3] > y1 and cand[1] < y2) else 0.0
        align_pen = 0.12 * abs(cand_cx - bcx) + 0.03 * abs(cand[0] - x1)
        dist_cost = gx * 1.15 + gy * 1.0 + below_pen + side_pen + align_pen
        if prev_state is not None:
            # Penalize abrupt jumps and side flips when a collision forces relocation.
            dist_cost += 0.55 * math.hypot(cand_cx - prev_cx, cand_cy - prev_cy)
            if _classify_side(cand, box) != prev_state.side:
                dist_cost += 2.5 * lh
        return (label_ov, box_ov, dist_cost)

    return min(candidates, key=score)


def draw_detections(
    frame: np.ndarray,
    dets: list[OverlayDet],
    taxonomy: Taxonomy | None = None,
    fps: float | None = None,
    layout: LabelLayout | None = None,
    in_place: bool = False,
) -> np.ndarray:
    taxonomy = taxonomy or load_taxonomy()
    if layout is not None:
        layout.begin_frame()
    out = frame if in_place else frame.copy()
    h, w = out.shape[:2]
    scale = max(h, w) / 1080.0
    thickness = max(2, int(2 * scale))
    font_scale = max(0.45, 0.5 * scale)
    font = cv2.FONT_HERSHEY_SIMPLEX
    gap = max(4, int(4 * scale))
    margin = max(4, int(4 * scale))
    pad_x = max(4, int(4 * scale))
    pad_y = max(4, int(4 * scale))

    placed_labels: list[Rect] = []
    hud_info: tuple[str, int, int, int] | None = None
    if fps is not None:
        banner = f"{fps:.1f} FPS"
        (bw, bh), base = cv2.getTextSize(banner, font, 0.7, 2)
        hud_rect: Rect = (8, 8, 20 + bw, 20 + bh + base)
        placed_labels.append(hud_rect)
        hud_info = (banner, bw, bh, base)

    # Prepare metadata and draw all bounding boxes first so boxes never cut through label text.
    items: list[tuple[OverlayDet, Rect, tuple[int, int, int], str, int, int, int]] = []
    all_boxes: list[Rect] = []
    for det in dets:
        x1, y1, x2, y2 = (int(v) for v in det.xyxy)
        box: Rect = (x1, y1, x2, y2)
        all_boxes.append(box)
        sign = taxonomy.by_id(det.class_id) if det.class_id < taxonomy.n_classes else None
        color = FAMILY_COLOR.get(sign.family if sign else "generic", (0, 200, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        text = det.label or (sign.display if sign else f"id {det.class_id}")
        text = f"{text}  {det.conf:.2f}"
        if det.track_id is not None:
            text = f"#{det.track_id}  {text}"
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        items.append((det, box, color, text, tw, th, baseline))

    # Stable priority order: tracked detections by track_id (never flips frame-to-frame),
    # untracked detections by area descending (closer/larger signs first).
    order = sorted(
        range(len(items)),
        key=lambda i: (
            items[i][0].track_id is None,
            items[i][0].track_id if items[i][0].track_id is not None else 0,
            -((items[i][1][2] - items[i][1][0]) * (items[i][1][3] - items[i][1][1])),
            items[i][1][1],
            items[i][1][0],
        ),
    )

    placements: list[tuple[Rect, Rect, tuple[int, int, int], str, int, int]] = []
    for idx in order:
        det, box, color, text, tw, th, baseline = items[idx]
        lw = tw + 2 * pad_x
        if layout is not None:
            lw = layout.stabilized_width(det.track_id, len(text), lw)
        lh = th + baseline + 2 * pad_y
        prev_state = layout.get(det.track_id) if layout is not None else None
        label_rect = _place_label(
            box=box,
            lw=lw,
            lh=lh,
            frame_w=w,
            frame_h=h,
            placed_labels=placed_labels,
            all_boxes=all_boxes,
            gap=gap,
            margin=margin,
            box_pad=max(2, thickness),
            prev_state=prev_state,
        )
        if layout is not None:
            layout.update(det.track_id, label_rect, box, len(text))
        placed_labels.append(label_rect)
        placements.append((box, label_rect, color, text, th, baseline))

    # Draw connector lines behind label pills whenever the label does not touch its box.
    line_thick = max(2, thickness)
    for box, label_rect, color, _text, _th, _baseline in placements:
        gx, gy = _rect_distance(label_rect, box)
        if gx > 0 or gy > 0:
            bcx = (box[0] + box[2]) * 0.5
            bcy = (box[1] + box[3]) * 0.5
            p_label = _edge_anchor(label_rect, bcx, bcy)
            p_box = _edge_anchor(box, p_label[0], p_label[1])
            cv2.line(out, p_label, p_box, (20, 20, 20), line_thick + 2, cv2.LINE_AA)
            cv2.line(out, p_label, p_box, color, line_thick, cv2.LINE_AA)

    # Draw label pills and text on top.
    for _box, (lx1, ly1, lx2, ly2), color, text, th, _baseline in placements:
        cv2.rectangle(out, (lx1, ly1), (lx2, ly2), color, -1)
        cv2.putText(
            out,
            text,
            (lx1 + pad_x, ly1 + pad_y + th),
            font,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    if hud_info is not None:
        banner, bw, bh, base = hud_info
        cv2.rectangle(out, (8, 8), (20 + bw, 20 + bh + base), (0, 0, 0), -1)
        cv2.putText(out, banner, (14, 14 + bh), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out
