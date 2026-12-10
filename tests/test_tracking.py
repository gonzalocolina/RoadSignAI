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
    sm = TrackSmoother(fps=30, min_hits=3, max_age=8, min_conf=0.4)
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


def test_split_vote_steps_back_instead_of_flipping():
    sm = TrackSmoother(fps=30, min_hits=1, min_conf=0.2)
    shape = (720, 1280)
    box = (200, 200, 260, 260)
    for _ in range(6):
        shown = sm.update([_det(box, class_id=3)], frame_shape=shape)
    assert shown[0].label.startswith("R-301 60")
    for _ in range(6):  # a tie does not change what is on screen
        shown = sm.update([_det(box, class_id=5, track_id=1)], frame_shape=shape)
    assert shown[0].label.startswith("R-301 60")
    # 60 has lost the majority and 80 has not won it: only the code is certain
    shown = sm.update([_det(box, class_id=5, track_id=1)], frame_shape=shape)
    assert shown[0].label == "R-301 — Velocidad máxima"
    for _ in range(10):  # 80 reaches label_share: the number comes back
        shown = sm.update([_det(box, class_id=5, track_id=1)], frame_shape=shape)
    assert shown[0].label.startswith("R-301 80")


def test_two_pictograms_splitting_the_vote_show_the_family():
    sm = TrackSmoother(fps=30, min_hits=1, min_conf=0.2)
    shape = (720, 1280)
    box = (200, 200, 260, 260)
    for _ in range(6):  # pedestrians, then traffic lights, then pedestrians
        shown = sm.update([_det(box, class_id=26)], frame_shape=shape)
    assert shown[0].label.startswith("P-20a")
    for _ in range(7):
        shown = sm.update([_det(box, class_id=25)], frame_shape=shape)
    assert shown[0].label == "Peligro"


SHAPE = (1080, 1920)  # 640 input: 3 frame px = 1 model px


def _approach_conf(sm, steps, x=900, y=400, track_id=1):
    shown = []
    for class_id, side, conf in steps:
        shown = sm.update(
            [_det((x, y, x + side, y + side), class_id=class_id, conf=conf, track_id=track_id)], SHAPE
        )
    return shown


def test_confident_frames_outvote_unsure_guesses():
    sm = TrackSmoother(fps=30, min_hits=1, min_conf=0.2)
    # 20 unsure "60" frames, then 6 confident "90" frames
    shown = _approach_conf(sm, [(3, 60, 0.4)] * 20 + [(36, 60, 0.9)] * 6)
    assert shown[0].class_id == 36
    assert shown[0].label.startswith("R-301 90")


def test_label_goes_family_then_code_then_class():
    sm = TrackSmoother(fps=30, min_hits=1, min_conf=0.2)
    # unsure and split between speed limits: family only
    shown = _approach_conf(sm, [(3, 30, 0.5), (5, 30, 0.5)] * 3)
    assert shown[0].label == "Prohibición"
    # confident it is a speed limit, still split 60/80: the code, not a number
    shown = _approach_conf(sm, [(3, 60, 0.85), (5, 60, 0.85)] * 3)
    assert shown[0].label == "R-301 — Velocidad máxima"
    # one number wins clearly
    shown = _approach_conf(sm, [(5, 75, 0.9)] * 12)
    assert shown[0].label.startswith("R-301 80")
    # a few late misreads do not demote or flip the label
    shown = _approach_conf(sm, [(3, 75, 0.9), (7, 75, 0.9)])
    assert shown[0].label.startswith("R-301 80")


def test_box_is_hidden_soon_after_the_last_detection():
    sm = TrackSmoother(fps=30, min_hits=1, min_conf=0.2)  # hold 0.25 s = 8 frames, alive 1 s
    _approach_conf(sm, [(3, 90, 0.8)] * 5)
    held = [len(sm.update([], SHAPE)) for _ in range(12)]
    assert held[:8] == [1] * 8 and held[8:] == [0] * 4
    # still alive: the sign comes back under the same id
    shown = sm.update([_det((900, 400, 990, 490), track_id=1)], SHAPE)
    assert shown[0].track_id == 1


def test_coasting_box_at_the_edge_is_hidden():
    sm = TrackSmoother(fps=30, min_hits=1, min_conf=0.2)
    for x in (1700, 1750, 1800, 1830):  # a sign leaving on the right
        shown = sm.update([_det((x, 400, x + 90, 490))], SHAPE)
    assert len(shown) == 1
    assert sm.update([], SHAPE) == []  # extrapolated into the border


def test_two_boxes_on_one_sign_become_one_track():
    sm = TrackSmoother(fps=30, min_hits=1, min_conf=0.2)
    box = (900, 400, 990, 490)
    for _ in range(4):
        shown = sm.update(
            [_det(box, class_id=3, conf=0.5, track_id=1), _det(box, class_id=36, conf=0.6, track_id=2)],
            SHAPE,
        )
        assert len(shown) == 1
    assert shown[0].track_id == 1
    assert shown[0].class_id == 36  # votes pooled, higher confidence wins
    # the tracker drops id 1 and keeps id 2: same track
    shown = sm.update([_det(box, class_id=36, track_id=2)], SHAPE)
    assert [d.track_id for d in shown] == [1]


def test_early_blip_does_not_block_confirmation():
    sm = TrackSmoother(fps=30, min_conf=0.2)  # 0.3 s at >= 50% visibility
    box = (900, 400, 990, 490)
    sm.update([_det(box)], SHAPE)
    for _ in range(20):
        sm.update([], SHAPE)
    shown = []
    for _ in range(10):
        shown = sm.update([_det(box)], SHAPE)
    assert len(shown) == 1


def _read(class_id, side, conf, probs, x=900, y=400):
    return OverlayDet(xyxy=(x, y, x + side, y + side), class_id=class_id, conf=conf, track_id=1, class_probs=probs)


def test_unsure_number_reading_keeps_the_speed_limit_code():
    sm = TrackSmoother(fps=30, min_hits=1, min_conf=0.2)
    # a confident speed limit whose number the reader cannot settle: the code, never a number
    split = [{5: 0.5, 3: 0.4, 37: 0.1}, {3: 0.5, 5: 0.4, 37: 0.1}]
    for i in range(10):
        shown = sm.update([_read(5 if i % 2 == 0 else 3, 60, 0.9, split[i % 2])], SHAPE)
    assert shown[0].label == "R-301 — Velocidad máxima"
    # the reader becomes sure: the number shows
    for _ in range(12):
        shown = sm.update([_read(5, 75, 0.9, {5: 0.95, 3: 0.05})], SHAPE)
    assert shown[0].label.startswith("R-301 80")


def test_unsure_reading_does_not_hand_the_sign_to_another_family():
    sm = TrackSmoother(fps=30, min_hits=1, min_conf=0.2)
    # one confident Stop box, then speed-limit boxes whose number is uncertain
    shown = sm.update([_det((900, 400, 960, 460), class_id=14, conf=0.8)], SHAPE)
    for _ in range(4):
        shown = sm.update([_read(37, 60, 0.75, {37: 0.4, 3: 0.35, 5: 0.25})], SHAPE)
    assert shown[0].label != "Prioridad"
