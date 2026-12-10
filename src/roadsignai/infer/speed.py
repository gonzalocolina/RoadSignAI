"""Second look at speed limits: re-read the number on every box the detector calls R-301.

The detector stays in charge of *where* a sign is and *whether* it is a speed
limit; the reader only replaces the number. Boxes of other classes are untouched.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from roadsignai.data.speed_crops import READ_PAD, pad_box
from roadsignai.taxonomy import load_taxonomy


class SpeedReader:
    def __init__(self, weights: Path, device: str | int = 0) -> None:
        import torch

        from roadsignai.training.classify import build_model

        self._torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() and str(device) != "cpu" else "cpu")
        ckpt = torch.load(weights, map_location=self.device, weights_only=False)
        taxonomy = load_taxonomy()
        self.keys: list[str] = list(ckpt["keys"])
        self.imgsz = int(ckpt["imgsz"])
        self.class_ids = np.array([taxonomy.by_key(k).id for k in self.keys])
        self.family = set(self.class_ids.tolist())
        self.model = build_model(len(self.keys), pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()

    def read(self, frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Class probabilities (n, len(keys)) for xyxy boxes in `frame` (BGR)."""
        from roadsignai.training.speed import to_tensor

        if len(boxes) == 0:
            return np.zeros((0, len(self.keys)), np.float32)
        h, w = frame.shape[:2]
        crops = []
        for box in boxes:
            x1, y1, x2, y2 = pad_box(box, w, h, READ_PAD)
            crop = frame[y1:y2, x1:x2]
            crops.append(to_tensor(crop if crop.size else frame, self.imgsz))
        with self._torch.no_grad():
            logits = self.model(self._torch.stack(crops).to(self.device))
            return self._torch.softmax(logits.float(), 1).cpu().numpy()

    def readings(self, frame: np.ndarray, boxes: np.ndarray, cls: np.ndarray) -> list[dict[int, float] | None]:
        """Per box: {R-301 class id: probability} for boxes the detector calls R-301, else None.

        For video: the track vote takes "is it a speed limit" from the detector and
        "which number" from this distribution, instead of one product confidence.
        """
        out: list[dict[int, float] | None] = [None] * len(cls)
        idx = [i for i, c in enumerate(cls) if int(c) in self.family]
        if idx:
            probs = self.read(frame, boxes[idx])
            for i, p in zip(idx, probs):
                out[i] = {int(c): float(v) for c, v in zip(self.class_ids, p)}
        return out

    def refine(
        self, frame: np.ndarray, boxes: np.ndarray, cls: np.ndarray, conf: np.ndarray, nms_iou: float = 0.6
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """New class ids, confidences and a keep mask for the detections.

        A re-read box keeps the reader's number with confidence detector x reader,
        so an unsure reading (tiny, hazy sign) weighs little in AP ranking and in
        the video track vote. Multi-label NMS can return one sign as both R-301 60
        and R-301 80; once re-read they would be duplicates, so within the family
        only the most confident box per sign is kept.
        """
        cls = cls.astype(int).copy()
        conf = conf.astype(np.float32).copy()
        keep = np.ones(len(cls), bool)
        idx = np.flatnonzero([c in self.family for c in cls])
        if len(idx) == 0:
            return cls, conf, keep
        probs = self.read(frame, boxes[idx])
        cls[idx] = self.class_ids[probs.argmax(1)]
        conf[idx] *= probs.max(1)
        order = idx[np.argsort(-conf[idx])]
        for i, a in enumerate(order):
            if not keep[a]:
                continue
            for b in order[i + 1 :]:
                if keep[b] and _iou(boxes[a], boxes[b]) > nms_iou:
                    keep[b] = False
        return cls, conf, keep


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    den = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / den) if den > 0 else 0.0
