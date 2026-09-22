"""Turn dashcam videos already used for inference into YOLO training frames.

Labels come from the current detector, kept only when a second classifier
agrees and the track survives the temporal gate. That drops one-frame false
positives. It does not invent signs the model never fires on, and it cannot
name a code that is outside the 36-class taxonomy.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.data.gtsdb import box_to_yolo
from roadsignai.infer.overlay import OverlayDet
from roadsignai.infer.tracking import TrackSmoother
from roadsignai.infer.two_stage import TwoStageClassifier, crop_with_pad
from roadsignai.taxonomy import Taxonomy, load_taxonomy


def discover_sources(extra: list[Path] | None = None) -> list[Path]:
    found: list[Path] = []
    roots = [REPO_ROOT / "data" / "raw" / "videos", Path.home()]
    names = {"2026-09-18 23-24-14.mp4", "2026-09-20.mp4"}
    for root in roots:
        if not root.exists():
            continue
        if root == Path.home():
            for name in sorted(names):
                path = root / name
                if path.is_file():
                    found.append(path)
            continue
        for path in sorted(root.iterdir()):
            if path.suffix.lower() not in {".mp4", ".mov", ".avi", ".webm"}:
                continue
            if "_pred" in path.stem or "gtsdb_test" in path.stem:
                continue
            found.append(path)
    for path in extra or []:
        if path.is_file() and path not in found:
            found.append(path)
    return found


def crop_capture_chrome(image: np.ndarray) -> np.ndarray:
    height = image.shape[0]
    top = int(round(height * 0.12))
    bottom = int(round(height * 0.90))
    if bottom - top < 32:
        return image
    return image[top:bottom].copy()


def _player_chrome(image: np.ndarray) -> bool:
    bar = image[int(image.shape[0] * 0.92) :]
    if float(bar.std()) < 22.0 and float(bar.mean()) < 60.0:
        return True
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    dark = (image.mean(axis=2) < 80) & (hsv[:, :, 1] < 45)
    return float(dark.mean()) > 0.25


def _write_sample(
    image_dir: Path,
    label_dir: Path,
    stem: str,
    frame: np.ndarray,
    dets: list[OverlayDet],
) -> None:
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_dir / f"{stem}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    h, w = frame.shape[:2]
    lines = []
    for det in dets:
        x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy)
        x, y, bw, bh = box_to_yolo(x1, y1, x2, y2, w, h)
        if bw <= 0 or bh <= 0:
            continue
        lines.append(f"{det.class_id} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")
    (label_dir / f"{stem}.txt").write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def _detect(
    model,
    frame: np.ndarray,
    imgsz: int,
    conf: float,
    device,
    clf: TwoStageClassifier | None,
    agree_conf: float,
) -> list[OverlayDet]:
    results = model.predict(frame, imgsz=imgsz, conf=conf, device=device, verbose=False)
    dets: list[OverlayDet] = []
    r0 = results[0]
    if r0.boxes is None or len(r0.boxes) == 0:
        return dets
    for box, score, cls_id in zip(
        r0.boxes.xyxy.cpu().numpy(),
        r0.boxes.conf.cpu().numpy(),
        r0.boxes.cls.cpu().numpy().astype(int),
    ):
        class_id = int(cls_id)
        kept = float(score)
        if clf is not None:
            crop = crop_with_pad(frame, box)
            pred_id, pred_conf = clf.predict_crop(crop)
            if pred_id != class_id or pred_conf < agree_conf:
                continue
            kept = float(min(kept, pred_conf))
        dets.append(
            OverlayDet(
                xyxy=tuple(float(v) for v in box),
                class_id=class_id,
                conf=kept,
                track_id=None,
            )
        )
    return dets


def mine_video(
    source: Path,
    out_dir: Path,
    weights: Path,
    classifier_weights: Path | None = None,
    imgsz: int = 640,
    conf: float = 0.35,
    agree_conf: float = 0.50,
    stride_s: float = 0.5,
    val_fraction: float = 0.2,
    max_empty: int = 40,
    max_frames: int | None = None,
    background_dir: Path | None = None,
    taxonomy: Taxonomy | None = None,
) -> dict[str, int]:
    from ultralytics import YOLO
    import torch

    taxonomy = taxonomy or load_taxonomy()
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))
    clf = TwoStageClassifier(classifier_weights, device=device) if classifier_weights else None
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(round(fps * stride_s)))
    smoother = TrackSmoother(taxonomy=taxonomy, fps=fps, min_conf=conf)
    counts = {"train": 0, "val": 0, "empty": 0, "frames": 0}
    stem = source.stem.replace(" ", "_")
    background_dir = background_dir or (REPO_ROOT / "data" / "backgrounds")
    background_dir.mkdir(parents=True, exist_ok=True)
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = crop_capture_chrome(frame)
            raw = _detect(model, frame, imgsz, conf, device, clf, agree_conf)
            shown = smoother.update(raw, frame.shape)
            save = index % stride == 0
            split = "val" if n_frames and index / n_frames >= (1.0 - val_fraction) else "train"
            if save and shown:
                _write_sample(
                    out_dir / "images" / split,
                    out_dir / "labels" / split,
                    f"{stem}_{index:06d}",
                    frame,
                    shown,
                )
                counts[split] += 1
            elif (
                save
                and not raw
                and not shown
                and counts["empty"] < max_empty
                and split == "train"
                and not _player_chrome(frame)
            ):
                _write_sample(
                    out_dir / "images" / "train",
                    out_dir / "labels" / "train",
                    f"{stem}_{index:06d}",
                    frame,
                    [],
                )
                cv2.imwrite(
                    str(background_dir / f"{stem}_{index:06d}.jpg"),
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 85],
                )
                counts["empty"] += 1
                counts["train"] += 1
            counts["frames"] += 1
            index += 1
            if max_frames is not None and index >= max_frames:
                break
            if index % 300 == 0:
                print(f"[mine] {source.name} frame {index} kept train={counts['train']} val={counts['val']}")
    finally:
        cap.release()
    print(
        f"[mine] {source.name}: {counts['frames']} frames, "
        f"{counts['train']} train, {counts['val']} val ({counts['empty']} empty)"
    )
    return counts


def mine_sources(
    sources: list[Path] | None = None,
    out_dir: Path | None = None,
    weights: Path | None = None,
    classifier_weights: Path | None = None,
    **kwargs,
) -> Path:
    sources = sources if sources is not None else discover_sources()
    if not sources:
        raise FileNotFoundError("No dashcam sources found. Pass --source or put videos in data/raw/videos.")
    out_dir = out_dir or (REPO_ROOT / "data" / "processed" / "video_mine")
    weights = weights or (REPO_ROOT / "weights" / "yolo11s_mc_640.pt")
    if classifier_weights is None:
        candidate = REPO_ROOT / "weights" / "classifier_mnv3.pt"
        classifier_weights = candidate if candidate.exists() else None
    for source in sources:
        mine_video(source, out_dir, weights, classifier_weights=classifier_weights, **kwargs)
    return out_dir
