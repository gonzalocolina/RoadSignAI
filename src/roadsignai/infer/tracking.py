from __future__ import annotations

from collections import Counter, defaultdict, deque

import numpy as np

from roadsignai.infer.overlay import OverlayDet
from roadsignai.taxonomy import Taxonomy, load_taxonomy


class TrackSmoother:
    """Majority-vote class labels per track to reduce flicker."""

    def __init__(self, window: int = 8, taxonomy: Taxonomy | None = None) -> None:
        self.window = window
        self.taxonomy = taxonomy or load_taxonomy()
        self._history: dict[int, deque[int]] = defaultdict(lambda: deque(maxlen=window))

    def smooth(self, dets: list[OverlayDet]) -> list[OverlayDet]:
        smoothed: list[OverlayDet] = []
        for det in dets:
            if det.track_id is None:
                smoothed.append(det)
                continue
            self._history[det.track_id].append(det.class_id)
            voted = Counter(self._history[det.track_id]).most_common(1)[0][0]
            sign = self.taxonomy.by_id(voted)
            smoothed.append(
                OverlayDet(
                    xyxy=det.xyxy,
                    class_id=voted,
                    conf=det.conf,
                    track_id=det.track_id,
                    label=sign.display,
                )
            )
        return smoothed
