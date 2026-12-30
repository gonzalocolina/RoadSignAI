from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.infer.overlay import LabelLayout, OverlayDet, draw_detections
from roadsignai.infer.tracking import TrackSmoother
from roadsignai.infer.two_stage import TwoStageClassifier, crop_with_pad
from roadsignai.taxonomy import load_taxonomy


DEFAULT_TRACKER = REPO_ROOT / "configs" / "trackers" / "botsort_fast.yaml"


def _default_fp16(device: int | str) -> bool:
    """Auto-enable FP16 on GPUs where it speeds up inference (AMD ROCm, NVIDIA Ampere+)."""
    if device == "cpu":
        return False
    import torch

    if not torch.cuda.is_available():
        return False
    if getattr(torch.version, "hip", None):
        return True
    major, _ = torch.cuda.get_device_capability(device if isinstance(device, int) else 0)
    return major >= 8


def _gpu_topk(pred_raw, topk: int = 128):
    """Select top-k candidate detections on GPU with fixed static shape (zero host sync)."""
    import torch

    p = pred_raw[0][0]  # (4 + nc, N)
    confs, cls_ids = p[4:].max(dim=0)
    k = min(topk, int(confs.shape[0]))
    top_confs, top_idx = torch.topk(confs, k=k, largest=True, sorted=False)
    return torch.cat(
        (p[:4, top_idx], top_confs.unsqueeze(0), cls_ids[top_idx].to(p.dtype).unsqueeze(0)),
        dim=0,
    )


def _cpu_nms(raw_6xk, conf_thres: float = 0.20, iou_thres: float = 0.70, max_det: int = 300) -> np.ndarray:
    """Class-aware NMS on CPU over the compact (6, k) tensor transferred from GPU."""
    import torch
    import torchvision

    t = raw_6xk.float().T  # (k, 6): cx, cy, w, h, conf, cls
    mask = t[:, 4] > conf_thres
    if not mask.any():
        return np.empty((0, 6), dtype=np.float32)
    t = t[mask]
    half_w = t[:, 2] * 0.5
    half_h = t[:, 3] * 0.5
    xyxy = torch.stack(
        (t[:, 0] - half_w, t[:, 1] - half_h, t[:, 0] + half_w, t[:, 1] + half_h),
        dim=1,
    )
    scores = t[:, 4]
    clss = t[:, 5]
    keep = torchvision.ops.nms(xyxy + clss.unsqueeze(1) * 7680.0, scores, iou_thres)[:max_det]
    return torch.cat((xyxy[keep], scores[keep, None], clss[keep, None]), dim=1).numpy()


def _build_fast_tracker(tracker_cfg: str):
    """Instantiate a lightweight CPU tracker (BoT-SORT without GMC/ReID, or ByteTrack).

    Returns None if the tracker config requests ReID or optical-flow GMC, so the caller
    falls back to Ultralytics's built-in `model.track(...)` path.
    """
    import yaml
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker

    cfg_path = Path(tracker_cfg)
    if not cfg_path.exists():
        # Resolve Ultralytics built-in tracker yaml (e.g. "bytetrack.yaml")
        try:
            from ultralytics.utils import ROOT as ULTRALYTICS_ROOT

            candidate = ULTRALYTICS_ROOT / "cfg" / "trackers" / tracker_cfg
            if candidate.exists():
                cfg_path = candidate
        except Exception:
            return None
    if not cfg_path.exists():
        return None
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    t_type = str(cfg.get("tracker_type", "")).lower()
    if t_type == "bytetrack":
        return BYTETracker(SimpleNamespace(**cfg))
    if t_type == "botsort":
        gmc = cfg.get("gmc_method")
        with_reid = bool(cfg.get("with_reid", False))
        if with_reid or (gmc is not None and str(gmc).lower() != "none"):
            return None
        cfg["gmc_method"] = None
        cfg["with_reid"] = False
        return BOTSORT(SimpleNamespace(**cfg))
    return None


def _propagate_dets(
    dets: list[OverlayDet],
    velocities: dict[int, np.ndarray],
    step: int,
    frame_shape: tuple[int, int],
) -> list[OverlayDet]:
    fh, fw = frame_shape
    out: list[OverlayDet] = []
    for d in dets:
        v = velocities.get(d.track_id) if d.track_id is not None else None
        if v is not None:
            x1 = float(np.clip(d.xyxy[0] + v[0] * step, 0, fw - 1))
            y1 = float(np.clip(d.xyxy[1] + v[1] * step, 0, fh - 1))
            x2 = float(np.clip(d.xyxy[2] + v[2] * step, 1, fw))
            y2 = float(np.clip(d.xyxy[3] + v[3] * step, 1, fh))
            box = (x1, y1, x2, y2)
        else:
            box = d.xyxy
        out.append(OverlayDet(xyxy=box, class_id=d.class_id, conf=d.conf, track_id=d.track_id, label=d.label))
    return out


def _infer_video_fast_gpu(
    yolo,
    cap: cv2.VideoCapture,
    writer: cv2.VideoWriter,
    tracker,
    smoother: TrackSmoother,
    label_layout: LabelLayout,
    taxonomy,
    reader,
    imgsz: int,
    conf: float,
    use_fp16: bool,
    device: int,
    max_frames: int | None,
    detect_stride: int,
) -> tuple[int, float]:
    """3-stage async pipeline: CPU decode/letterbox -> GPU fused YOLO (1-frame lookahead) -> CPU NMS/track/read/encode."""
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.engine.results import Boxes
    from ultralytics.utils.ops import scale_boxes

    net = yolo.model.fuse().to(device).eval()
    if use_fp16:
        net = net.half()
    stride = int(max(net.stride.max(), 32)) if hasattr(net, "stride") else 32
    letterbox = LetterBox((imgsz, imgsz), auto=True, stride=stride)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Peek first frame to determine exact letterboxed tensor shape and warm up GPU kernels.
    ok, first_frame = cap.read()
    if not ok:
        return 0, 0.0
    lb_first = letterbox(image=first_frame)
    inp_h, inp_w = lb_first.shape[:2]
    dtype = torch.float16 if use_fp16 else torch.float32
    with torch.inference_mode():
        dummy = torch.zeros(1, 3, inp_h, inp_w, device=device, dtype=dtype)
        for _ in range(3):
            _ = _gpu_topk(net(dummy))
        torch.cuda.synchronize()

    q_in: queue.Queue = queue.Queue(maxsize=4)
    q_out: queue.Queue = queue.Queue(maxsize=8)
    stop_event = threading.Event()
    errors: list[BaseException] = []
    frames_written = 0

    def _put(q: queue.Queue, item) -> bool:
        while not stop_event.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def decode_worker() -> None:
        try:
            idx = 0
            frame = first_frame
            lb = lb_first
            while not stop_event.is_set():
                if max_frames is not None and idx >= max_frames:
                    break
                if idx > 0:
                    ok_r, frame = cap.read()
                    if not ok_r:
                        break
                    lb = letterbox(image=frame) if (idx % detect_stride == 0) else None
                tensor = torch.from_numpy(lb) if lb is not None else None
                if not _put(q_in, (idx, frame, tensor)):
                    return
                idx += 1
        except BaseException as exc:
            errors.append(exc)
            stop_event.set()
        finally:
            try:
                q_in.put(None, timeout=1.0)
            except queue.Full:
                pass

    def post_worker() -> None:
        nonlocal frames_written
        t_hist: list[float] = []
        last_dets: list[OverlayDet] = []
        last_vels: dict[int, np.ndarray] = {}
        try:
            while True:
                item = q_out.get()
                if item is None:
                    break
                idx, frame, raw_6xk, t_frame = item
                if raw_6xk is not None:
                    boxes_np = _cpu_nms(raw_6xk, conf_thres=conf, iou_thres=0.70, max_det=300)
                    dets: list[OverlayDet] = []
                    if len(boxes_np):
                        scale_boxes((inp_h, inp_w), boxes_np[:, :4], (height, width))
                        tracks = tracker.update(Boxes(boxes_np, (height, width)), frame)
                        if len(tracks):
                            xyxy = tracks[:, :4]
                            track_ids = tracks[:, 4].astype(int)
                            confs = tracks[:, 5]
                            clss = tracks[:, 6].astype(int)
                            readings = reader.readings(frame, xyxy, clss) if reader is not None else [None] * len(clss)
                            for box, score, cls_id, tid, probs in zip(xyxy, confs, clss, track_ids, readings):
                                class_id = int(cls_id) if probs is None else max(probs, key=probs.get)
                                dets.append(
                                    OverlayDet(
                                        xyxy=tuple(float(v) for v in box),
                                        class_id=class_id,
                                        conf=float(score),
                                        track_id=int(tid),
                                        class_probs=probs,
                                    )
                                )
                    dets = smoother.update(dets, frame.shape)
                    last_dets = dets
                    if detect_stride > 1:
                        last_vels = {tid: tr.velocity / detect_stride for tid, tr in smoother._tracks.items()}
                else:
                    dets = _propagate_dets(last_dets, last_vels, idx % detect_stride, (height, width))

                t_hist.append(t_frame)
                fps = 1.0 / max(1e-6, sum(t_hist[-30:]) / min(len(t_hist), 30))
                vis = draw_detections(frame, dets, taxonomy=taxonomy, fps=fps, layout=label_layout, in_place=True)
                writer.write(vis)
                frames_written += 1
        except BaseException as exc:
            errors.append(exc)
            stop_event.set()

    t_dec = threading.Thread(target=decode_worker, daemon=True)
    t_post = threading.Thread(target=post_worker, daemon=True)

    t_wall0 = time.perf_counter()
    t_dec.start()
    t_post.start()

    pending = None  # (idx, frame, gpu_topk_tensor)
    t_prev_done = time.perf_counter()

    try:
        with torch.inference_mode():
            while not stop_event.is_set():
                item = q_in.get()
                if item is None:
                    break
                idx, frame, cpu_hwc = item
                if cpu_hwc is not None:
                    x = cpu_hwc.to(device, non_blocking=True).flip(-1).permute(2, 0, 1).unsqueeze(0)
                    x = (x.half() if use_fp16 else x.float()).mul_(1.0 / 255.0)
                    filtered = _gpu_topk(net(x), topk=128)
                    if pending is not None:
                        p_idx, p_frame, p_gpu = pending
                        raw_cpu = p_gpu.cpu()
                        t_now = time.perf_counter()
                        if not _put(q_out, (p_idx, p_frame, raw_cpu, t_now - t_prev_done)):
                            break
                        t_prev_done = t_now
                    pending = (idx, frame, filtered)
                else:
                    # Skipped frame (detect_stride > 1): flush pending GPU result first to preserve order.
                    if pending is not None:
                        p_idx, p_frame, p_gpu = pending
                        raw_cpu = p_gpu.cpu()
                        t_now = time.perf_counter()
                        if not _put(q_out, (p_idx, p_frame, raw_cpu, t_now - t_prev_done)):
                            break
                        t_prev_done = t_now
                        pending = None
                    t_now = time.perf_counter()
                    if not _put(q_out, (idx, frame, None, max(1e-4, t_now - t_prev_done))):
                        break
                    t_prev_done = t_now

            if pending is not None and not stop_event.is_set():
                p_idx, p_frame, p_gpu = pending
                raw_cpu = p_gpu.cpu()
                t_now = time.perf_counter()
                _put(q_out, (p_idx, p_frame, raw_cpu, t_now - t_prev_done))
    finally:
        try:
            q_out.put(None, timeout=1.0)
        except queue.Full:
            pass
        t_dec.join()
        t_post.join()

    if errors:
        raise errors[0]

    t_wall = time.perf_counter() - t_wall0
    return frames_written, frames_written / max(1e-6, t_wall)


def infer_video(
    source: Path,
    weights: Path,
    output: Path | None = None,
    imgsz: int = 960,
    conf: float = 0.20,
    tracker: str | Path | None = None,
    classifier_weights: Path | None = None,
    max_frames: int | None = None,
    fp16: bool | None = None,
    min_hits: int | None = None,
    max_age: int | None = None,
    min_track_seconds: float | None = None,
    min_visibility_ratio: float | None = None,
    speed_reader: Path | None = None,
    detect_stride: int = 1,
) -> Path:
    from ultralytics import YOLO
    import torch

    if detect_stride < 1:
        raise ValueError(f"detect_stride must be >= 1, got {detect_stride}")

    taxonomy = load_taxonomy()
    model = YOLO(str(weights))
    device = 0 if torch.cuda.is_available() else "cpu"
    use_fp16 = _default_fp16(device) if fp16 is None else bool(fp16 and device != "cpu")
    clf = TwoStageClassifier(classifier_weights, device=device) if classifier_weights else None

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {source}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    smoother_kwargs: dict = {
        "taxonomy": taxonomy,
        "fps": fps_in / detect_stride,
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

    fast_tracker = _build_fast_tracker(tracker_cfg)
    can_fast = (
        device != "cpu"
        and Path(weights).suffix == ".pt"
        and not getattr(model.model, "end2end", False)
        and fast_tracker is not None
        and clf is None
    )

    reader = None
    if speed_reader is not None:
        from roadsignai.infer.speed import SpeedReader

        # On the async GPU pipeline, run the tiny MobileNetV3-Small reader on CPU in the
        # post-processing thread so it overlaps with GPU detection (0 ms GPU contention).
        reader = SpeedReader(speed_reader, device="cpu" if can_fast else device)

    try:
        if can_fast:
            n, wall_fps = _infer_video_fast_gpu(
                yolo=model,
                cap=cap,
                writer=writer,
                tracker=fast_tracker,
                smoother=smoother,
                label_layout=label_layout,
                taxonomy=taxonomy,
                reader=reader,
                imgsz=imgsz,
                conf=conf,
                use_fp16=use_fp16,
                device=device,
                max_frames=max_frames,
                detect_stride=detect_stride,
            )
            print(f"[video] wrote {n} frames -> {output} ({wall_fps:.1f} FPS)")
            return output

        # Fallback path (CPU, ONNX, end2end models, two-stage classifier, or ReID/GMC tracker).
        n = 0
        t_hist: list[float] = []
        last_dets: list[OverlayDet] = []
        last_vels: dict[int, np.ndarray] = {}
        t_wall0 = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            if n % detect_stride == 0:
                track_kwargs = {
                    "imgsz": imgsz,
                    "conf": conf,
                    "device": device,
                    "persist": True,
                    "tracker": tracker_cfg,
                    "verbose": False,
                }
                if use_fp16:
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
                last_dets = dets
                if detect_stride > 1:
                    last_vels = {tid: tr.velocity / detect_stride for tid, tr in smoother._tracks.items()}
            else:
                dets = _propagate_dets(last_dets, last_vels, n % detect_stride, (height, width))
            latency = time.perf_counter() - t0
            t_hist.append(latency)
            fps = 1.0 / max(1e-6, sum(t_hist[-30:]) / min(len(t_hist), 30))
            vis = draw_detections(frame, dets, taxonomy=taxonomy, fps=fps, layout=label_layout, in_place=True)
            writer.write(vis)
            n += 1
            if max_frames is not None and n >= max_frames:
                break
        wall_fps = n / max(1e-6, time.perf_counter() - t_wall0)
        print(f"[video] wrote {n} frames -> {output} ({wall_fps:.1f} FPS)")
        return output
    finally:
        cap.release()
        writer.release()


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
