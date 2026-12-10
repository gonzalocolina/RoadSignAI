from __future__ import annotations

from dataclasses import dataclass, field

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


# Display levels: the label gets more specific as the sign gets readable.
LEVEL_NONE, LEVEL_FAMILY, LEVEL_CODE, LEVEL_CLASS = 0, 1, 2, 3

FAMILY_LABEL = {
    "prohibitory": "Prohibición",
    "warning": "Peligro",
    "mandatory": "Obligación",
    "priority": "Prioridad",
    "restriction_end": "Fin de restricción",
    "indication": "Indicación",
}
UNKNOWN_LABEL = "Señal"


def _common_words(names: list[str]) -> str:
    words = [n.split() for n in names]
    out = []
    for group in zip(*words):
        if len(set(group)) != 1:
            break
        out.append(group[0])
    return " ".join(out)


def code_labels(taxonomy: Taxonomy) -> dict[str, str]:
    """'R-301' -> 'R-301 — Velocidad máxima': the name the classes of a code share."""
    by_code: dict[str, list[str]] = {}
    for c in taxonomy.classes:
        by_code.setdefault(c.code, []).append(c.name_es)
    labels = {}
    for code, names in by_code.items():
        shared = _common_words(names) if len(names) > 1 else names[0]
        labels[code] = f"{code} — {shared or names[0]}"
    return labels


@dataclass
class _Track:
    tid: int
    xyxy: np.ndarray
    velocity: np.ndarray
    votes: dict[int, float]
    conf: float
    hits: int = 1
    missed: int = 0
    first_frame: int = 0
    tracker_ids: set[int] = field(default_factory=set)
    confirmed: bool = False
    level: int = LEVEL_NONE
    shown_key: str | None = None
    shown_class: int | None = None
    readable_hits: int = 0  # confident detector boxes: enough to name the code
    number_hits: int = 0  # ...whose number the speed reader is also sure of

    def vote(self, class_id: int, weight: float) -> None:
        self.votes[class_id] = self.votes.get(class_id, 0.0) + weight


class TrackSmoother:
    """Temporal gate for video: drop flickers, keep distant signs, hold through misses.

    The detector runs at a low confidence so small or far signs still produce a
    box. This layer decides what is drawn:
    - a track must last `min_track_seconds` and be visible for `min_visibility_ratio`
      of that span before it is shown (or `min_hits` frames, when set explicitly)
    - a track stays alive `max_age` frames after a miss so the detector can pick it
      up again, but is drawn only `display_hold` seconds after its last detection,
      and never while it coasts against the frame edge (the sign has gone past)
    - class vote over the whole track, weighted by confidence to the `conf_power`
      and mildly by size. On the Spanish videos a box at conf >= 0.85 names the
      right class 88-100% of the time even at 8-15 model px; below 0.5 it is
      27-54% at any size, so confidence, not size, decides
    - the label gets more specific as the sign gets readable: family ("Peligro"),
      then the code ("R-301 — Velocidad máxima"), then the class ("R-301 90"). Each
      level needs one candidate with `label_share` of the vote; code and class also
      need the sign read `min_readable` times at `read_conf` or more (and
      `read_side` model px). For a re-read speed limit the class also needs the
      reader at `read_conf` that many times: the detector names the code, the
      reader the number
    - a shown code or class that falls below `switch_share` of the whole-track
      vote steps back to the less specific level until a candidate reaches
      `label_share` again, so a split vote shows "Peligro", not the wrong
      pictogram; a family is replaced when another wins an absolute majority
    - boxes on the same sign (per-class NMS keeps a 60 and a 90 on one disc, or the
      tracker re-ids it) fold into one track and pool their votes
    - aspect / max-area gates against billboards; no minimum side, so far signs stay
    """

    def __init__(
        self,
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
        display_hold: float = 0.25,
        merge_iou: float = 0.45,
        input_size: int = 640,
        read_side: float = 8.0,
        read_conf: float = 0.8,
        conf_power: float = 4.0,
        label_share: float = 0.7,
        switch_share: float = 0.5,
        min_readable: int = 3,
    ) -> None:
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
        self.max_age = max_age if max_age is not None else max(8, int(round(self.fps * 1.0)))
        self.hold_frames = max(2, int(round(self.fps * display_hold)))
        self.merge_iou = merge_iou
        self.input_size = input_size
        self.read_side = read_side
        self.read_conf = read_conf
        self.conf_power = conf_power
        self.label_share = label_share
        self.switch_share = switch_share
        self.min_readable = min_readable
        self._code_label = code_labels(self.taxonomy)
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._frame = -1
        self._shape: tuple[int, int] | None = None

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
        self._shape = shape
        incoming = [d for d in dets if self._accept(d, shape)]
        assigned: set[int] = set()

        # 1) stick to the track that already owns this tracker id
        still: list[OverlayDet] = []
        for det in incoming:
            owner = None
            if det.track_id is not None:
                owner = next((tid for tid, tr in self._tracks.items() if det.track_id in tr.tracker_ids), None)
            if owner is None:
                still.append(det)
            elif owner in assigned:
                self._vote(self._tracks[owner], det)  # second box on the same sign
            else:
                self._observe(self._tracks[owner], det)
                assigned.add(owner)

        # 2) IoU — recovers a fragmented tracker id, or folds a duplicate box
        fresh: list[OverlayDet] = []
        for det in still:
            box = np.asarray(det.xyxy, dtype=np.float64)
            best_tid, best_iou = None, self.iou_match
            dup_tid, dup_iou = None, self.merge_iou
            for tid, tr in self._tracks.items():
                iou = box_iou(tr.xyxy, box)
                if tid in assigned:
                    if iou > dup_iou:
                        dup_tid, dup_iou = tid, iou
                elif iou > best_iou:
                    best_tid, best_iou = tid, iou
            if best_tid is not None:
                self._observe(self._tracks[best_tid], det)
                assigned.add(best_tid)
            elif dup_tid is not None:
                self._vote(self._tracks[dup_tid], det)
                if det.track_id is not None:
                    self._tracks[dup_tid].tracker_ids.add(det.track_id)
            else:
                fresh.append(det)

        # 3) unmatched detections start a new (hidden) track
        for det in fresh:
            assigned.add(self._spawn(det))

        # 4) coast unmatched tracks; drop the stale ones
        dead: list[int] = []
        for tid, tr in self._tracks.items():
            if tid in assigned:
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

        self._merge_overlaps()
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

    def _model_side(self, xyxy) -> float:
        """Shorter box side in the pixels the detector saw (frame letterboxed to input_size)."""
        side = float(min(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]))
        if self._shape is None:
            return side
        return side * self.input_size / max(self._shape)

    def _vote(self, tr: _Track, det: OverlayDet) -> None:
        side = self._model_side(det.xyxy)
        conf = float(det.conf)
        size_w = float(np.clip(side / (2 * self.read_side), 0.5, 2.0))
        weight = conf**self.conf_power * size_w
        if det.class_probs:
            # The detector says how sure it is of a speed limit; the reader spreads
            # that weight over the numbers. An unsure reading then does not make the
            # sign look less like a speed limit next to some other family.
            for cls, p in det.class_probs.items():
                tr.vote(cls, weight * p)
            number_read = max(det.class_probs.values()) >= self.read_conf
        else:
            tr.vote(det.class_id, weight)
            number_read = True
        readable = side >= self.read_side and conf >= self.read_conf
        tr.readable_hits += readable
        tr.number_hits += readable and number_read

    def _spawn(self, det: OverlayDet) -> int:
        tid = self._next_id
        self._next_id += 1
        tr = _Track(
            tid=tid,
            xyxy=np.asarray(det.xyxy, dtype=np.float64),
            velocity=np.zeros(4, dtype=np.float64),
            votes={},
            conf=float(det.conf),
            first_frame=self._frame,
            tracker_ids={det.track_id} if det.track_id is not None else set(),
        )
        self._vote(tr, det)
        self._tracks[tid] = tr
        return tid

    def _observe(self, tr: _Track, det: OverlayDet) -> None:
        new = np.asarray(det.xyxy, dtype=np.float64)
        if not tr.confirmed and tr.missed > self.hold_frames:
            # a brief far-away blip then a long gap: judge the sign from now on
            tr.first_frame, tr.hits = self._frame, 0
        if tr.missed:
            # coasted boxes drift; restart from the detection
            tr.velocity = (new - tr.xyxy) / (tr.missed + 1) * 0.5
            tr.xyxy = new
        else:
            delta = new - tr.xyxy
            tr.velocity = 0.65 * tr.velocity + 0.35 * delta
            tr.xyxy = (1.0 - self.ema) * tr.xyxy + self.ema * new
        self._vote(tr, det)
        tr.conf = 0.6 * tr.conf + 0.4 * float(det.conf)
        tr.hits += 1
        tr.missed = 0
        if det.track_id is not None:
            tr.tracker_ids.add(det.track_id)

    def _merge_overlaps(self) -> None:
        """Two live tracks on one sign: keep the older id, pool votes and tracker ids."""
        ids = sorted(self._tracks)
        gone: set[int] = set()
        for i, a in enumerate(ids):
            if a in gone:
                continue
            for b in ids[i + 1 :]:
                if b in gone:
                    continue
                ta, tb = self._tracks[a], self._tracks[b]
                if box_iou(ta.xyxy, tb.xyxy) <= self.merge_iou:
                    continue
                for cls, w in tb.votes.items():
                    ta.vote(cls, w)
                ta.tracker_ids |= tb.tracker_ids
                ta.hits += tb.hits
                ta.readable_hits += tb.readable_hits
                ta.number_hits += tb.number_hits
                if tb.level > ta.level:
                    ta.level, ta.shown_key, ta.shown_class = tb.level, tb.shown_key, tb.shown_class
                if tb.missed < ta.missed:
                    ta.xyxy, ta.velocity, ta.missed, ta.conf = tb.xyxy, tb.velocity, tb.missed, tb.conf
                ta.first_frame = min(ta.first_frame, tb.first_frame)
                ta.confirmed = ta.confirmed or tb.confirmed
                gone.add(b)
        for tid in gone:
            del self._tracks[tid]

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

    def _at_edge(self, tr: _Track) -> bool:
        if self._shape is None:
            return False
        fh, fw = self._shape
        x1, y1, x2, y2 = tr.xyxy
        return x1 <= 1 or y1 <= 1 or x2 >= fw - 1 or y2 >= fh - 1

    def _visible(self, tr: _Track) -> bool:
        if not tr.confirmed or tr.missed > self.hold_frames:
            return False
        return tr.missed == 0 or not self._at_edge(tr)

    def _candidates(self, tr: _Track) -> list[tuple[int, str, float, int]]:
        """(level, key, vote share, best class) for the leading family, code and class."""
        total = sum(tr.votes.values()) or 1.0
        groups: dict[tuple[int, str], list] = {}
        for cls, w in tr.votes.items():
            sign = self.taxonomy.by_id(cls)
            for level, key in ((LEVEL_FAMILY, sign.family), (LEVEL_CODE, sign.code), (LEVEL_CLASS, sign.key)):
                g = groups.setdefault((level, key), [0.0, cls, 0.0])
                g[0] += w
                if w > g[2]:
                    g[1], g[2] = cls, w
        best: dict[int, tuple[int, str, float, int]] = {}
        for (level, key), (mass, cls, _) in groups.items():
            if level not in best or mass / total > best[level][2]:
                best[level] = (level, key, mass / total, cls)
        return [best[level] for level in (LEVEL_FAMILY, LEVEL_CODE, LEVEL_CLASS)]

    def _share(self, tr: _Track, level: int, key: str) -> float:
        total = sum(tr.votes.values()) or 1.0
        mass = sum(w for cls, w in tr.votes.items() if self._key(cls, level) == key)
        return mass / total

    def _key(self, class_id: int, level: int) -> str:
        sign = self.taxonomy.by_id(class_id)
        return {LEVEL_FAMILY: sign.family, LEVEL_CODE: sign.code, LEVEL_CLASS: sign.key}[level]

    def _label(self, tr: _Track) -> tuple[int, str]:
        # A specific label stays only while the vote backs it. When two pictograms
        # split the vote (a hazy triangle read as pedestrians, then as traffic
        # lights), fall back to what is still certain (the code, else the family)
        # instead of flipping between them; `label_share` brings the class back.
        while tr.level > LEVEL_FAMILY and tr.shown_class is not None:
            if self._share(tr, tr.level, tr.shown_key) >= self.switch_share:
                break
            tr.level -= 1
            tr.shown_key = self._key(tr.shown_class, tr.level)
        readable = tr.readable_hits >= self.min_readable
        number_read = tr.number_hits >= self.min_readable
        for level, key, share, cls in self._candidates(tr):
            if level > LEVEL_FAMILY and not readable:
                continue
            if level == LEVEL_CLASS and not number_read:
                continue
            if level > tr.level and share >= self.label_share:
                tr.level, tr.shown_key, tr.shown_class = level, key, cls
            elif level == tr.level and key != tr.shown_key and share > self.switch_share:
                tr.shown_key, tr.shown_class = key, cls  # the vote has turned
            elif level == tr.level and key == tr.shown_key:
                tr.shown_class = cls
        if tr.shown_class is None:
            return max(tr.votes, key=tr.votes.get), UNKNOWN_LABEL
        sign = self.taxonomy.by_id(tr.shown_class)
        if tr.level == LEVEL_CLASS:
            return sign.id, sign.display
        if tr.level == LEVEL_CODE:
            return sign.id, self._code_label[sign.code]
        return sign.id, FAMILY_LABEL.get(sign.family, UNKNOWN_LABEL)

    def _emit(self) -> list[OverlayDet]:
        out: list[OverlayDet] = []
        for tr in self._tracks.values():
            if not self._visible(tr):
                continue
            class_id, label = self._label(tr)
            out.append(
                OverlayDet(
                    xyxy=tuple(float(v) for v in tr.xyxy),
                    class_id=class_id,
                    conf=float(tr.conf),
                    track_id=tr.tid,
                    label=label,
                )
            )
        return out
