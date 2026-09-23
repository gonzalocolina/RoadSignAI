from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from roadsignai.data.mine_video import _write_sample, discover_sources
from roadsignai.data.sign_svg import catalog_path, missing_keys, render_sign
from roadsignai.data.synthetic import grade_image, paste_sign, procedural_background, synthesize_dataset
from roadsignai.infer.overlay import OverlayDet
from roadsignai.taxonomy import load_taxonomy


def test_every_class_has_commons_art():
    tax = load_taxonomy()
    assert missing_keys(tax) == []
    for sign in tax.classes:
        rgba = render_sign(sign, 120)
        assert rgba.shape[2] == 4
        assert int((rgba[:, :, 3] > 16).sum()) > 200, sign.key
        catalog_path(sign.key)


def test_pasted_box_covers_the_sign():
    rng = np.random.default_rng(0)
    bg = procedural_background(rng, 640, 360)
    sign = load_taxonomy().by_key("R-2")
    rgba = render_sign(sign, 80)
    pasted = paste_sign(bg, rgba, rng)
    assert pasted is not None
    canvas, (x1, y1, x2, y2) = pasted
    crop = canvas[y1:y2, x1:x2]
    assert crop.size > 0
    assert int(crop.mean()) > 0


def test_sign_picks_up_scene_tint():
    rng = np.random.default_rng(1)
    warm = np.full((360, 640, 3), (40, 90, 180), dtype=np.uint8)
    sign = load_taxonomy().by_key("R-100")
    rgba = render_sign(sign, 90)
    pasted = paste_sign(warm, rgba, rng)
    assert pasted is not None
    canvas, (x1, y1, x2, y2) = pasted
    crop = canvas[y1:y2, x1:x2]
    # Original artwork is a white disc; after matching it should follow the warm scene.
    assert float(crop[:, :, 2].mean()) > float(crop[:, :, 0].mean())


def test_grade_changes_the_whole_frame():
    rng = np.random.default_rng(2)
    frame = np.full((40, 40, 3), 120, dtype=np.uint8)
    graded = grade_image(frame, rng)
    assert graded.shape == frame.shape
    assert not np.array_equal(graded, frame)


def test_synthesize_writes_yolo_labels(tmp_path: Path):
    out = synthesize_dataset(out_dir=tmp_path / "syn", n_per_class=1, seed=1)
    images = list((out / "images" / "train").glob("*.jpg"))
    assert len(images) == load_taxonomy().n_classes
    label = (out / "labels" / "train" / f"{images[0].stem}.txt").read_text(encoding="utf-8").strip()
    class_id, x, y, w, h = label.splitlines()[0].split()
    assert 0 <= int(class_id) < load_taxonomy().n_classes
    for value in (float(x), float(y), float(w), float(h)):
        assert 0 < value <= 1


def test_discover_sources_skips_prediction_overlays():
    names = {p.name for p in discover_sources()}
    assert "dashcam_2026-09-18_pred.mp4" not in names
    assert "gtsdb_test_sequence.mp4" not in names


def test_write_sample_roundtrip(tmp_path: Path):
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    det = OverlayDet(xyxy=(10, 20, 50, 80), class_id=14, conf=0.9)
    _write_sample(tmp_path / "images", tmp_path / "labels", "a", frame, [det])
    text = (tmp_path / "labels" / "a.txt").read_text(encoding="utf-8").strip()
    assert text.startswith("14 ")
    assert cv2.imread(str(tmp_path / "images" / "a.jpg")) is not None


def test_red_circle_finder_keeps_white_disc_speed_limits():
    from roadsignai.data.hard_cases import find_red_circles, identify_speed, _speed_templates
    from roadsignai.data.sign_svg import render_sign

    tax = load_taxonomy()
    canvas = np.full((240, 320, 3), 40, dtype=np.uint8)
    rgba = render_sign(tax.by_key("R-301_90"), 72)
    bgr = cv2.cvtColor(rgba, cv2.COLOR_BGRA2BGR)
    canvas[80:152, 120:192] = bgr
    circles = find_red_circles(canvas)
    assert len(circles) >= 1
    x1, y1, x2, y2 = circles[0].xyxy
    class_id, score = identify_speed(canvas[y1:y2, x1:x2], tax, _speed_templates(tax))
    assert class_id == tax.by_key("R-301_90").id
    assert score > 0.18
