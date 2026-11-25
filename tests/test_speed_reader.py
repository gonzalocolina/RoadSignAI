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
