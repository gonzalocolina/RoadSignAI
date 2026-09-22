from __future__ import annotations

import numpy as np

from roadsignai.infer.overlay import OverlayDet
from roadsignai.infer.tracking import TrackSmoother, box_iou


def _det(xyxy, class_id=3, conf=0.8, track_id=1) -> OverlayDet:
    return OverlayDet(xyxy=tuple(xyxy), class_id=class_id, conf=conf, track_id=track_id)


def test_box_iou_identical():
    a = np.array([0, 0, 10, 10], dtype=np.float64)
    assert box_iou(a, a) == 1.0


def test_one_frame_detection_is_not_shown():
    sm = TrackSmoother(fps=30, min_hits=3, max_age=10, min_conf=0.4)
    shown = sm.update([_det((100, 100, 160, 160))], frame_shape=(720, 1280))
    assert shown == []


def test_confirmed_track_survives_missed_frames():
    sm = TrackSmoother(fps=30, min_hits=3, max_age=8, min_conf=0.4)
    box = (100, 100, 160, 160)
    shape = (720, 1280)
    for _ in range(3):
        sm.update([_det(box)], frame_shape=shape)
    shown = sm.update([_det(box)], frame_shape=shape)
    assert len(shown) == 1
    tid = shown[0].track_id
    for _ in range(5):
        held = sm.update([], frame_shape=shape)
        assert len(held) == 1
        assert held[0].track_id == tid
    gone = None
    for _ in range(10):
        gone = sm.update([], frame_shape=shape)
        if not gone:
            break
    assert gone == []


def test_class_majority_vote_and_stable_id_across_bytetrack_fragment():
    sm = TrackSmoother(fps=30, min_hits=3, max_age=8, min_conf=0.4, window=8)
    shape = (720, 1280)
    box = (200, 200, 260, 260)
    for i in range(4):
        sm.update([_det(box, class_id=3, track_id=10)], frame_shape=shape)
    # ByteTrack lost the id and minted a new one; IoU should keep ours.
    shown = sm.update([_det(box, class_id=5, track_id=99)], frame_shape=shape)
    assert len(shown) == 1
    assert shown[0].track_id == 1
    assert shown[0].class_id == 3  # majority still 60, not the one-off 80


def test_rejects_low_conf_and_nonsquare_geometry():
    sm = TrackSmoother(fps=30, min_hits=1, max_age=4, min_conf=0.4)
    shape = (720, 1280)
    assert sm.update([_det((10, 10, 80, 80), conf=0.2)], frame_shape=shape) == []
    # Billboard-like strip
    assert sm.update([_det((10, 200, 400, 240), conf=0.9, track_id=2)], frame_shape=shape) == []


def test_distant_small_box_is_kept():
    sm = TrackSmoother(fps=30, min_hits=1, max_age=4, min_conf=0.2)
    shown = sm.update([_det((10, 10, 18, 18), conf=0.22)], frame_shape=(720, 1280))
    assert len(shown) == 1


def test_time_and_visibility_gate():
    sm = TrackSmoother(fps=10, min_track_seconds=0.3, min_visibility_ratio=0.5, min_conf=0.2)
    shape = (720, 1280)
    box = (100, 100, 140, 140)
    for _ in range(3):
        assert sm.update([_det(box)], frame_shape=shape) == []
    assert len(sm.update([_det(box)], frame_shape=shape)) == 1

    sparse = TrackSmoother(fps=10, min_track_seconds=0.3, min_visibility_ratio=0.5, min_conf=0.2)
    assert sparse.update([_det(box)], frame_shape=shape) == []
    for _ in range(3):
        assert sparse.update([], frame_shape=shape) == []


def test_class_hysteresis_holds_a_near_tie():
    sm = TrackSmoother(fps=30, min_hits=1, window=24, min_conf=0.2)
    shape = (720, 1280)
    box = (200, 200, 260, 260)
    for _ in range(6):
        shown = sm.update([_det(box, class_id=3)], frame_shape=shape)
    assert shown[0].class_id == 3
    for _ in range(7):
        shown = sm.update([_det(box, class_id=5, track_id=1)], frame_shape=shape)
    assert shown[0].class_id == 3
    shown = sm.update([_det(box, class_id=5, track_id=1)], frame_shape=shape)
    assert shown[0].class_id == 5
