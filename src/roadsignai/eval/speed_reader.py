"""Detector + speed reader evaluated with Ultralytics' own validator.

The reader runs inside `update_metrics`, on crops from the original full-size
image, so matching, AP and the bootstrap stay exactly those of `roadsignai eval`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def with_speed_reader(base: type, reader_weights: Path) -> type:
    from ultralytics.utils import ops

    from roadsignai.infer.speed import SpeedReader

    class SpeedReaderValidator(base):
        reader = None

        def update_metrics(self, preds, batch):  # noqa: ANN001
            if SpeedReaderValidator.reader is None:
                SpeedReaderValidator.reader = SpeedReader(reader_weights, device=self.device)
            reader = SpeedReaderValidator.reader
            for si, pred in enumerate(preds):
                if not len(pred["cls"]):
                    continue
                frame = cv2.imread(batch["im_file"][si])
                boxes = ops.scale_boxes(
                    batch["img"].shape[2:], pred["bboxes"].clone(), batch["ori_shape"][si], ratio_pad=batch["ratio_pad"][si]
                ).cpu().numpy()
                cls, conf, keep = reader.refine(frame, boxes, pred["cls"].cpu().numpy(), pred["conf"].cpu().numpy())
                keep_t = pred["cls"].new_tensor(keep, dtype=bool)
                pred["cls"] = pred["cls"].new_tensor(cls.astype(np.float32))
                pred["conf"] = pred["conf"].new_tensor(conf)
                for k in list(pred):
                    pred[k] = pred[k][keep_t]
            super().update_metrics(preds, batch)

    return SpeedReaderValidator


def eval_reader_on_gt(reader_weights: Path, label_dir: Path) -> dict:
    """Reader accuracy on ground-truth R-301 boxes of a test split (no detector involved)."""
    from roadsignai.infer.speed import SpeedReader

    reader = SpeedReader(reader_weights)
    ids = {int(c): i for i, c in enumerate(reader.class_ids)}
    image_dir = Path(str(label_dir).replace("/labels/", "/images/"))
    true, pred = [], []
    for label_path in sorted(label_dir.glob("*.txt")):
        rows = [r.split() for r in label_path.read_text().splitlines() if r.strip()]
        rows = [r for r in rows if int(r[0]) in ids]
        if not rows:
            continue
        frame = cv2.imread(str(next(image_dir.glob(f"{label_path.stem}.*"))))
        h, w = frame.shape[:2]
        boxes = []
        for _, x, y, bw, bh in rows:
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            boxes.append((x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2))
        pred.extend(reader.read(frame, np.array(boxes)).argmax(1).tolist())
        true.extend(ids[int(r[0])] for r in rows)
    true_a, pred_a = np.array(true), np.array(pred)
    per_class = {
        reader.keys[c]: {"n": int((true_a == c).sum()), "acc": float((pred_a[true_a == c] == c).mean())}
        for c in np.unique(true_a)
    }
    return {"n": len(true), "acc": float((true_a == pred_a).mean()), "per_class": per_class}
