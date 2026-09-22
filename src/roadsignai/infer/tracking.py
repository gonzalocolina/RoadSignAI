from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from roadsignai.infer.overlay import OverlayDet
from roadsignai.taxonomy import Taxonomy, load_taxonomy


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _aspect_ok(xyxy: np.ndarray, min_aspect: float, max_aspect: float) -> bool:
    w = max(1e-6, xyxy[2] - xyxy[0])
    h = max(1e-6, xyxy[3] - xyxy[1])
    ar = w / h
    return min_aspect <= ar <= max_aspect


def _size_ok(
    xyxy: np.ndarray,
    frame_shape: tuple[int, int] | None,
    min_side: float,
    max_area_frac: float,
) -> bool:
    w = xyxy[2] - xyxy[0]
    h = xyxy[3] - xyxy[1]
    if min_side > 0 and (w < min_side or h < min_side):
        return False
    if frame_shape is None or max_area_frac <= 0:
        return True
    fh, fw = frame_shape[:2]
    return (w * h) <= max_area_frac * fw * fh


@dataclass
class _Track:
    tid: int
    xyxy: np.ndarray
    velocity: np.ndarray
    class_hist: deque[int]
    conf: float
    hits: int = 1
    missed: int = 0
    first_frame: int = 0
    tracker_id: int | None = None
    confirmed: bool = False
    displayed_class: int | None = None

    def voted_class(self, lead_ratio: float) -> int:
        """Majority class, with hysteresis so a near-tie does not flip the label."""
        votes = Counter(self.class_hist)
        leading, leading_n = votes.most_common(1)[0]
        shown = self.displayed_class
        if shown is None or shown == leading:
            self.displayed_class = leading
            return leading
        total = sum(votes.values())
        required = max(1, round(total * lead_ratio))
        if leading_n - votes[shown] < required:
            return shown
        self.displayed_class = leading
        return leading


# A challenger must lead the displayed class by this fraction of votes in the
# window. A one-frame flip between two close codes no longer changes the label.
_CLASS_SWITCH_LEAD_RATIO = 0.15


class TrackSmoother:
    """Temporal gate for video: drop flickers, keep distant signs, hold through misses.

    The detector runs at a low confidence so small or far signs still produce a
    box. This layer decides what is drawn:
    - a track must last `min_track_seconds` and be visible for `min_visibility_ratio`
      of that span before it is shown (or `min_hits` frames, when set explicitly)
    - coasting (`max_age`) so a brief miss does not hide a real sign
    - IoU re-association when the tracker assigns a new id
    - class vote with hysteresis, and EMA on the box
    - aspect / max-area gates against billboards; no minimum side, so far signs stay
    """

    def __init__(
        self,
        window: int = 12,
        taxonomy: Taxonomy | None = None,
        fps: float = 30.0,
        min_hits: int | None = None,
        max_age: int | None = None,
        min_conf: float = 0.20,
        iou_match: float = 0.25,
        ema: float = 0.55,
        min_aspect: float = 0.55,
        max_aspect: float = 1.85,
        min_side: float = 0.0,
        max_area_frac: float = 0.18,
        min_track_seconds: float = 0.30,
        min_visibility_ratio: float = 0.50,
        class_switch_lead: float = _CLASS_SWITCH_LEAD_RATIO,
    ) -> None:
        self.window = window
        self.taxonomy = taxonomy or load_taxonomy()
        self.fps = max(1e-6, float(fps))
        self.min_conf = min_conf
        self.iou_match = iou_match
        self.ema = ema
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect
        self.min_side = min_side
        self.max_area_frac = max_area_frac
        self.min_hits = min_hits
        self.min_track_seconds = min_track_seconds
        self.min_visibility_ratio = min_visibility_ratio
        self.class_switch_lead = class_switch_lead
        self.max_age = max_age if max_age is not None else max(8, int(round(self.fps * 1.0)))
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._frame = -1

    def smooth(
        self,
        dets: list[OverlayDet],
        frame_shape: tuple[int, ...] | None = None,
    ) -> list[OverlayDet]:
        return self.update(dets, frame_shape)

    def update(
        self,
        dets: list[OverlayDet],
        frame_shape: tuple[int, ...] | None = None,
    ) -> list[OverlayDet]:
        self._frame += 1
        shape = (int(frame_shape[0]), int(frame_shape[1])) if frame_shape is not None else None
        incoming = [d for d in dets if self._accept(d, shape)]
        assigned_tracks: set[int] = set()
        unused = list(range(len(incoming)))

        # 1) stick to the same tracker id when it is still alive
        still: list[int] = []
        for di in unused:
            det = incoming[di]
            if det.track_id is None:
                still.append(di)
                continue
            hit = None
            for tid, tr in self._tracks.items():
                if tid in assigned_tracks:
                    continue
                if tr.tracker_id == det.track_id:
                    hit = tid
                    break
            if hit is None:
                still.append(di)
                continue
            self._observe(self._tracks[hit], det)
            assigned_tracks.add(hit)

        # 2) greedy IoU — recovers when the tracker fragments the id
        unused = still
        for di in list(unused):
            det = incoming[di]
            box = np.asarray(det.xyxy, dtype=np.float64)
            best_tid, best_iou = None, self.iou_match
            for tid, tr in self._tracks.items():
                if tid in assigned_tracks:
                    continue
                iou = box_iou(tr.xyxy, box)
                if iou > best_iou:
                    best_tid, best_iou = tid, iou
            if best_tid is None:
                continue
            self._observe(self._tracks[best_tid], det)
            assigned_tracks.add(best_tid)
            unused.remove(di)

        # 3) unmatched detections start a new (hidden) track
        for di in unused:
            assigned_tracks.add(self._spawn(incoming[di]))

        # 4) coast unmatched tracks; drop the stale ones
        dead: list[int] = []
        for tid, tr in self._tracks.items():
            if tid in assigned_tracks:
                continue
            tr.missed += 1
            tr.xyxy = tr.xyxy + tr.velocity
            if shape is not None:
                fh, fw = shape
                tr.xyxy[0] = float(np.clip(tr.xyxy[0], 0, fw - 1))
                tr.xyxy[1] = float(np.clip(tr.xyxy[1], 0, fh - 1))
                tr.xyxy[2] = float(np.clip(tr.xyxy[2], 1, fw))
                tr.xyxy[3] = float(np.clip(tr.xyxy[3], 1, fh))
            if tr.missed > self.max_age:
                dead.append(tid)
        for tid in dead:
            del self._tracks[tid]

        for tr in self._tracks.values():
            self._refresh_confirmed(tr)
        return self._emit()

    def _accept(self, det: OverlayDet, shape: tuple[int, int] | None) -> bool:
        if det.conf < self.min_conf:
            return False
        box = np.asarray(det.xyxy, dtype=np.float64)
        if not _aspect_ok(box, self.min_aspect, self.max_aspect):
            return False
        if not _size_ok(box, shape, self.min_side, self.max_area_frac):
            return False
        return True

    def _spawn(self, det: OverlayDet) -> int:
        tid = self._next_id
        self._next_id += 1
        hist: deque[int] = deque(maxlen=self.window)
        hist.append(det.class_id)
        self._tracks[tid] = _Track(
            tid=tid,
            xyxy=np.asarray(det.xyxy, dtype=np.float64),
            velocity=np.zeros(4, dtype=np.float64),
            class_hist=hist,
            conf=float(det.conf),
            hits=1,
            missed=0,
            first_frame=self._frame,
            tracker_id=det.track_id,
            confirmed=False,
            displayed_class=det.class_id,
        )
        return tid

    def _observe(self, tr: _Track, det: OverlayDet) -> None:
        new = np.asarray(det.xyxy, dtype=np.float64)
        delta = new - tr.xyxy
        tr.velocity = 0.65 * tr.velocity + 0.35 * delta
        tr.xyxy = (1.0 - self.ema) * tr.xyxy + self.ema * new
        tr.class_hist.append(det.class_id)
        tr.conf = 0.6 * tr.conf + 0.4 * float(det.conf)
        tr.hits += 1
        tr.missed = 0
        tr.tracker_id = det.track_id if det.track_id is not None else tr.tracker_id

    def _refresh_confirmed(self, tr: _Track) -> None:
        if tr.confirmed and self.min_hits is None:
            return
        if self.min_hits is not None:
            tr.confirmed = tr.hits >= self.min_hits
            return
        elapsed = (self._frame - tr.first_frame) / self.fps
        span = self._frame - tr.first_frame + 1
        visible = tr.hits / span
        if elapsed + 1e-9 >= self.min_track_seconds and visible >= self.min_visibility_ratio:
            tr.confirmed = True

    def _emit(self) -> list[OverlayDet]:
        out: list[OverlayDet] = []
        for tr in self._tracks.values():
            if not tr.confirmed:
                continue
            voted = tr.voted_class(self.class_switch_lead)
            sign = self.taxonomy.by_id(voted)
            out.append(
                OverlayDet(
                    xyxy=tuple(float(v) for v in tr.xyxy),
                    class_id=voted,
                    conf=float(tr.conf),
                    track_id=tr.tid,
                    label=sign.display,
                )
            )
        return out
