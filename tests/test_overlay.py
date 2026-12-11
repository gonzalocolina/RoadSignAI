from __future__ import annotations

import numpy as np

from roadsignai.infer.overlay import (
    LabelLayout,
    OverlayDet,
    _overlap_area,
    _place_label,
    draw_detections,
)


def _assert_no_overlaps(rects: list[tuple[int, int, int, int]]) -> None:
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            assert _overlap_area(rects[i], rects[j]) == 0, f"Overlap between {rects[i]} and {rects[j]}"


def test_place_label_separates_dense_horizontal_cluster():
    w, h = 1920, 1080
    # Mirrors the dense horizon cluster in the demo (6+ signs across a narrow band).
    boxes = [
        (220, 420, 320, 520),
        (450, 440, 510, 505),
        (680, 500, 720, 545),
        (750, 505, 785, 545),
        (930, 500, 975, 545),
        (1030, 445, 1095, 515),
        (1140, 415, 1245, 525),
    ]
    lw, lh = 460, 44
    placed: list[tuple[int, int, int, int]] = [(8, 8, 160, 44)]
    for box in boxes:
        rect = _place_label(
            box=box,
            lw=lw,
            lh=lh,
            frame_w=w,
            frame_h=h,
            placed_labels=placed,
            all_boxes=boxes,
            gap=6,
            margin=6,
            box_pad=4,
        )
        assert 0 <= rect[0] < rect[2] <= w
        assert 0 <= rect[1] < rect[3] <= h
        placed.append(rect)

    _assert_no_overlaps(placed)


def test_place_label_clamps_near_right_and_top_edges():
    w, h = 1920, 1080
    boxes = [
        (1820, 120, 1910, 220),  # right edge
        (10, 12, 70, 72),  # top-left near FPS banner
    ]
    hud = (8, 8, 160, 44)
    placed = [hud]
    for box in boxes:
        rect = _place_label(
            box=box,
            lw=420,
            lh=42,
            frame_w=w,
            frame_h=h,
            placed_labels=placed,
            all_boxes=boxes,
            gap=6,
            margin=6,
            box_pad=4,
        )
        assert 0 <= rect[0] < rect[2] <= w
        assert 0 <= rect[1] < rect[3] <= h
        placed.append(rect)

    _assert_no_overlaps(placed)


def test_draw_detections_dense_scene_renders():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    dets = [
        OverlayDet(xyxy=(220, 420, 320, 520), class_id=13, conf=0.91, track_id=26),
        OverlayDet(xyxy=(450, 440, 510, 505), class_id=37, conf=0.65, track_id=27),
        OverlayDet(xyxy=(680, 500, 720, 545), class_id=27, conf=0.72, track_id=30),
        OverlayDet(xyxy=(750, 505, 785, 545), class_id=13, conf=0.66, track_id=31),
        OverlayDet(xyxy=(930, 500, 975, 545), class_id=27, conf=0.80, track_id=33),
        OverlayDet(xyxy=(1030, 445, 1095, 515), class_id=37, conf=0.83, track_id=29),
        OverlayDet(xyxy=(1800, 415, 1910, 525), class_id=31, conf=0.92, track_id=9),
    ]
    out = draw_detections(frame, dets, fps=9.1)
    assert out.shape == frame.shape
    assert out.sum() > 0


def test_label_layout_keeps_side_stable_across_frames():
    w, h = 1920, 1080
    layout = LabelLayout()

    # Frame 1: sign #26 (above-left) forces sign #27's label below its box.
    layout.begin_frame()
    box_26 = (380, 420, 470, 510)
    box_27 = (490, 440, 550, 505)
    placed_1 = [(8, 8, 160, 44)]
    r26 = _place_label(box_26, 380, 44, w, h, placed_1, [box_26, box_27], 6, 6, 4, layout.get(26))
    layout.update(26, r26, box_26, 20)
    placed_1.append(r26)
    r27_f1 = _place_label(box_27, 460, 44, w, h, placed_1, [box_26, box_27], 6, 6, 4, layout.get(27))
    layout.update(27, r27_f1, box_27, 25)
    assert r27_f1[1] >= box_27[3], "expected #27 below its box when #26 occupies above"

    # Frame 2: #26 leaves the frame and #27 grows slightly as it approaches; #27 must stay below without jumping.
    layout.begin_frame()
    box_27_f2 = (475, 430, 545, 510)
    r27_f2 = _place_label(box_27_f2, 460, 44, w, h, [(8, 8, 160, 44)], [box_27_f2], 6, 6, 4, layout.get(27))
    layout.update(27, r27_f2, box_27_f2, 25)
    assert r27_f2[1] >= box_27_f2[3], "label jumped above box despite zero collision"
    assert abs(r27_f2[1] - r27_f1[1]) <= 15

