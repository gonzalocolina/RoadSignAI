from __future__ import annotations

import numpy as np

from roadsignai.data.speed_crops import READ_PAD, jitter_crop, pad_box, speed_keys, to_works_yellow
from roadsignai.taxonomy import load_taxonomy


def test_speed_keys_are_the_r301_family_in_id_order() -> None:
    taxonomy = load_taxonomy()
    keys = speed_keys(taxonomy)
    assert len(keys) == 10
    assert all(k.startswith("R-301_") for k in keys)
    assert "R-501_80" not in keys  # minimum speed is a different sign
    ids = [taxonomy.by_key(k).id for k in keys]
    assert ids == sorted(ids)


def test_pad_box_clips_to_image() -> None:
    assert pad_box((0, 0, 10, 10), 100, 100, 0.5) == (0, 0, 15, 15)
    assert pad_box((90, 90, 100, 100), 100, 100, 0.5) == (85, 85, 100, 100)


def test_works_yellow_keeps_red_ring_and_black_digits() -> None:
    rgba = np.zeros((3, 1, 4), np.uint8)
    rgba[0] = (255, 255, 255, 255)  # white plate
    rgba[1] = (0, 0, 220, 255)  # red ring (BGR)
    rgba[2] = (10, 10, 10, 255)  # digit
    out = to_works_yellow(rgba)
    b, g, r = out[0, 0, :3].astype(int)
    assert r > 200 and g > 150 and b < 40
    assert (out[1:, 0] == rgba[1:, 0]).all()


def test_eval_crop_is_deterministic_and_uses_read_pad() -> None:
    image = np.arange(200 * 200 * 3, dtype=np.uint32).reshape(200, 200, 3).astype(np.uint8)
    box = (50, 50, 150, 150)
    a = jitter_crop(image, box, np.random.default_rng(0), train=False)
    b = jitter_crop(image, box, np.random.default_rng(1), train=False)
    assert (a == b).all()
    side = int(round(100 * (1 + 2 * READ_PAD)))
    assert a.shape[:2] == (side, side)


def test_shrink_makes_the_sign_the_requested_height() -> None:
    from roadsignai.data.speed_crops import shrink

    image = np.zeros((300, 300, 3), np.uint8)
    small, box = shrink(image, (100, 100, 200, 200), 12)
    assert abs((box[3] - box[1]) - 12) < 1e-6
    assert small.shape[0] == 36
    same, box2 = shrink(image, (100, 100, 110, 110), 20)  # never enlarges
    assert same is image and box2 == (100, 100, 110, 110)


def test_transplant_changes_only_the_disc() -> None:
    from roadsignai.data.speed_crops import transplant_number

    rng = np.random.default_rng(0)
    image = np.full((120, 120, 3), 90, np.uint8)  # background
    cv2_circle = __import__("cv2").circle
    cv2_circle(image, (60, 60), 40, (30, 30, 200), -1)  # red ring
    cv2_circle(image, (60, 60), 30, (235, 235, 235), -1)  # white plate
    cv2_circle(image, (60, 60), 8, (20, 20, 20), -1)  # some ink
    render = np.zeros((100, 100, 4), np.uint8)
    render[:, :] = (255, 255, 255, 255)
    render[45:55, 30:70, :3] = 0  # a dark bar instead of digits
    out = transplant_number(image, (20, 20, 100, 100), render, rng)
    assert out is not None
    assert (out[:15] == image[:15]).all()  # background untouched
    assert (out[60, 22] == image[60, 22]).all()  # ring untouched
    assert out[60, 45].mean() < 150  # the new bar is painted in the disc
    flat = np.full((120, 120, 3), 200, np.uint8)  # washed-out disc: nothing to read
    assert transplant_number(flat, (20, 20, 100, 100), render, rng) is None
