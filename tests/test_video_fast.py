from __future__ import annotations

import numpy as np
import torch
from ultralytics.utils import nms

from roadsignai import REPO_ROOT
from roadsignai.infer.overlay import OverlayDet, draw_detections
from roadsignai.infer.video import _build_fast_tracker, _cpu_nms, _gpu_topk, _propagate_dets


def test_gpu_topk_and_cpu_nms_match_ultralytics():
    torch.manual_seed(0)
    nc = 41
    n_anchors = 1000
    boxes = torch.rand(1, 4, n_anchors) * 600.0 + 20.0
    boxes[:, 2:, :] = torch.rand(1, 2, n_anchors) * 80.0 + 16.0
    scores = torch.rand(1, nc, n_anchors) * 0.15
    # Inject several confident detections across multiple classes, including overlapping ones.
    scores[0, 3, [10, 11, 250]] = torch.tensor([0.92, 0.85, 0.45])
    boxes[0, :, 11] = boxes[0, :, 10] + torch.tensor([1.0, 1.0, 0.0, 0.0])  # heavy overlap -> suppressed
    scores[0, 12, [400, 777]] = torch.tensor([0.78, 0.31])
    pred = torch.cat((boxes, scores), dim=1)

    ref = nms.non_max_suppression(pred, conf_thres=0.20, iou_thres=0.70)[0].numpy()
    raw = _gpu_topk((pred,), topk=128)
    got = _cpu_nms(raw, conf_thres=0.20, iou_thres=0.70)

    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, atol=1e-4)


def test_build_fast_tracker_policy():
    fast = _build_fast_tracker(str(REPO_ROOT / "configs" / "trackers" / "botsort_fast.yaml"))
    assert fast is not None

    reid = _build_fast_tracker(str(REPO_ROOT / "configs" / "trackers" / "botsort_reid.yaml"))
    assert reid is None

    bt = _build_fast_tracker("bytetrack.yaml")
    assert bt is not None


def test_propagate_dets_moves_and_clips():
    det = OverlayDet(xyxy=(10.0, 20.0, 50.0, 60.0), class_id=1, conf=0.9, track_id=7, label="R-1")
    vels = {7: np.array([5.0, -15.0, 5.0, -15.0])}
    moved = _propagate_dets([det], vels, step=2, frame_shape=(100, 100))
    assert len(moved) == 1
    assert moved[0].xyxy == (20.0, 0.0, 60.0, 30.0)
    assert moved[0].track_id == 7
    assert moved[0].label == "R-1"


def test_draw_detections_in_place_flag():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    det = OverlayDet(xyxy=(40.0, 40.0, 90.0, 90.0), class_id=0, conf=0.9, track_id=1, label="Test")

    out_copy = draw_detections(frame, [det], fps=25.0, in_place=False)
    assert out_copy is not frame
    assert frame.sum() == 0
    assert out_copy.sum() > 0

    out_inplace = draw_detections(frame, [det], fps=25.0, in_place=True)
    assert out_inplace is frame
    assert frame.sum() > 0
