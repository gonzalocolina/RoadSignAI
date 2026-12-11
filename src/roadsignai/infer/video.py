from __future__ import annotations

import time
from pathlib import Path

import cv2

from roadsignai import REPO_ROOT
from roadsignai.infer.overlay import LabelLayout, OverlayDet, draw_detections
from roadsignai.infer.tracking import TrackSmoother
from roadsignai.infer.two_stage import TwoStageClassifier, crop_with_pad
from roadsignai.taxonomy import load_taxonomy


DEFAULT_TRACKER = REPO_ROOT / "configs" / "trackers" / "botsort_reid.yaml"


def infer_video(
    source: Path,
    weights: Path,
    output: Path | None = None,
    imgsz: int = 960,
    conf: float = 0.20,
    tracker: str | Path | None = None,
    classifier_weights: Path | None = None,
    max_frames: int | None = None,
    fp16: bool = False,
    min_hits: int | None = None,
    max_age: int | None = None,
    min_track_seconds: float | None = None,
    min_visibility_ratio: float | None = None,
    speed_reader: Path | None = None,
) -> Path:
    from ultralytics import YOLO
    import torch

    taxonomy = load_taxonomy()
    model = YOLO(str(weights))
    device = 0 if torch.cuda.is_available() else "cpu"
    clf = TwoStageClassifier(classifier_weights, device=device) if classifier_weights else None
    reader = None
    if speed_reader is not None:
        from roadsignai.infer.speed import SpeedReader

        reader = SpeedReader(speed_reader, device=device)

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {source}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    smoother_kwargs: dict = {
        "taxonomy": taxonomy,
        "fps": fps_in,
        "min_hits": min_hits,
        "max_age": max_age,
        "min_conf": conf,
        "input_size": imgsz,
    }
    if min_track_seconds is not None:
        smoother_kwargs["min_track_seconds"] = min_track_seconds
    if min_visibility_ratio is not None:
        smoother_kwargs["min_visibility_ratio"] = min_visibility_ratio
    smoother = TrackSmoother(**smoother_kwargs)
    label_layout = LabelLayout()
    tracker_cfg = str(tracker or DEFAULT_TRACKER)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output = output or (REPO_ROOT / "outputs" / "videos" / f"{source.stem}_pred.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height)
    )

    n = 0
    t_hist: list[float] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        track_kwargs = {
            "imgsz": imgsz,
            "conf": conf,
            "device": device,
            "persist": True,
            "tracker": tracker_cfg,
            "verbose": False,
        }
        if fp16 and device != "cpu":
            track_kwargs["half"] = True
        results = model.track(frame, **track_kwargs)
        dets: list[OverlayDet] = []
        r0 = results[0]
        if r0.boxes is not None and len(r0.boxes):
            xyxy = r0.boxes.xyxy.cpu().numpy()
            confs = r0.boxes.conf.cpu().numpy()
            clss = r0.boxes.cls.cpu().numpy().astype(int)
            ids = r0.boxes.id
            track_ids = ids.cpu().numpy().astype(int) if ids is not None else [None] * len(clss)
            readings = reader.readings(frame, xyxy, clss) if reader is not None else [None] * len(clss)
            for box, score, cls_id, tid, probs in zip(xyxy, confs, clss, track_ids, readings):
                class_id = int(cls_id) if probs is None else max(probs, key=probs.get)
                label = None
                if clf is not None:
                    crop = crop_with_pad(frame, box)
                    class_id, clf_conf = clf.predict_crop(crop)
                    score = float(min(score, clf_conf) if clf_conf else score)
                    label = taxonomy.by_id(class_id).display
                dets.append(
                    OverlayDet(
                        xyxy=tuple(float(v) for v in box),
                        class_id=class_id,
                        conf=float(score),
                        track_id=int(tid) if tid is not None else None,
                        label=label,
                        class_probs=probs,
                    )
                )
        dets = smoother.update(dets, frame.shape)
        latency = time.perf_counter() - t0
        t_hist.append(latency)
        fps = 1.0 / (sum(t_hist[-30:]) / min(len(t_hist), 30))
        vis = draw_detections(frame, dets, taxonomy=taxonomy, fps=fps, layout=label_layout)
        writer.write(vis)
        n += 1
        if max_frames is not None and n >= max_frames:
            break

    cap.release()
    writer.release()
    print(f"[video] wrote {n} frames -> {output}")
    return output


def infer_image(source: Path, weights: Path, output: Path | None = None, imgsz: int = 960) -> Path:
    from ultralytics import YOLO
    import torch

    taxonomy = load_taxonomy()
    model = YOLO(str(weights))
    device = 0 if torch.cuda.is_available() else "cpu"
    frame = cv2.imread(str(source))
    if frame is None:
        raise FileNotFoundError(source)
    results = model.predict(frame, imgsz=imgsz, device=device, verbose=False)
    dets: list[OverlayDet] = []
    r0 = results[0]
    if r0.boxes is not None:
        for box, score, cls_id in zip(
            r0.boxes.xyxy.cpu().numpy(),
            r0.boxes.conf.cpu().numpy(),
            r0.boxes.cls.cpu().numpy().astype(int),
        ):
            dets.append(
                OverlayDet(
                    xyxy=tuple(float(v) for v in box),
                    class_id=int(cls_id),
                    conf=float(score),
                )
            )
    vis = draw_detections(frame, dets, taxonomy=taxonomy)
    output = output or (REPO_ROOT / "outputs" / "figures" / f"{source.stem}_pred.jpg")
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), vis)
    return output
