from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json
from roadsignai.infer.two_stage import TwoStageClassifier, crop_with_pad


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    den = area_a + area_b - inter
    return float(inter / den) if den > 0 else 0.0


def _gt_boxes(label_path: Path, w: int, h: int) -> list[tuple[int, np.ndarray]]:
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        cid, xc, yc, bw, bh = line.split()
        bw_px, bh_px = float(bw) * w, float(bh) * h
        x1 = (float(xc) * w) - bw_px / 2
        y1 = (float(yc) * h) - bh_px / 2
        out.append((int(cid), np.array([x1, y1, x1 + bw_px, y1 + bh_px], dtype=float)))
    return out


def eval_two_stage(
    detector: Path,
    classifier: Path,
    split: str = "test",
    iou_thr: float = 0.5,
    conf: float = 0.25,
) -> dict:
    from ultralytics import YOLO

    images = REPO_ROOT / "data" / "processed" / "gtsdb_dgt" / "images" / split
    labels = REPO_ROOT / "data" / "processed" / "gtsdb_dgt" / "labels" / split
    det = YOLO(str(detector))
    clf = TwoStageClassifier(classifier)

    tp_loc = fp_loc = fn_loc = 0
    cls_correct = cls_total = 0
    for img_path in sorted(images.glob("*.jpg")):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        gt = _gt_boxes(labels / f"{img_path.stem}.txt", w, h)
        pred = det.predict(frame, verbose=False, imgsz=640, conf=conf)[0]
        preds: list[tuple[int, np.ndarray]] = []
        if pred.boxes is not None and len(pred.boxes):
            for box in pred.boxes.xyxy.cpu().numpy():
                crop = crop_with_pad(frame, box)
                class_id, _ = clf.predict_crop(crop)
                preds.append((class_id, box.astype(float)))

        used_pred = set()
        used_gt = set()
        for gi, (gcls, gbox) in enumerate(gt):
            best_j, best_iou = -1, 0.0
            for pj, (_, pbox) in enumerate(preds):
                if pj in used_pred:
                    continue
                iou = _iou(gbox, pbox)
                if iou > best_iou:
                    best_iou, best_j = iou, pj
            if best_j >= 0 and best_iou >= iou_thr:
                used_pred.add(best_j)
                used_gt.add(gi)
                tp_loc += 1
                cls_total += 1
                if preds[best_j][0] == gcls:
                    cls_correct += 1
            else:
                fn_loc += 1
        fp_loc += len(preds) - len(used_pred)

    loc_p = tp_loc / max(tp_loc + fp_loc, 1)
    loc_r = tp_loc / max(tp_loc + fn_loc, 1)
    report = {
        "detector": str(detector),
        "classifier": str(classifier),
        "split": split,
        "iou_thr": iou_thr,
        "localization": {
            "tp": tp_loc,
            "fp": fp_loc,
            "fn": fn_loc,
            "precision": loc_p,
            "recall": loc_r,
        },
        "crop_accuracy": cls_correct / max(cls_total, 1),
        "n_matched": cls_total,
        "end_to_end_recall": cls_correct / max(tp_loc + fn_loc, 1),
    }
    dump_json(REPO_ROOT / "outputs" / "metrics" / "two_stage_test.json", report)
    return report
