from __future__ import annotations

from pathlib import Path

import pytest

from roadsignai.data.gtsdb import box_to_yolo, parse_gt_line, split_for_index
from roadsignai.taxonomy import load_taxonomy


def test_taxonomy_has_25_to_40_classes():
    tax = load_taxonomy()
    assert 25 <= tax.n_classes <= 40
    assert tax.n_classes == len(set(c.key for c in tax.classes))
    assert tax.n_classes == len(set(c.id for c in tax.classes))


def test_taxonomy_includes_spanish_90():
    tax = load_taxonomy()
    assert tax.by_key("R-301_90").id == 36
    assert tax.by_key("R-301_90").gtsdb is None
    assert tax.map_gtsdb(5) == tax.by_key("R-301_80").id


def test_display_names_are_spanish_with_code():
    tax = load_taxonomy()
    stop = tax.by_key("R-2")
    assert "Stop" in stop.display
    assert stop.display.startswith("R-2")
    ceda = tax.by_key("R-1")
    assert "Ceda" in ceda.display
    speed = tax.by_key("R-301_50")
    assert "R-301" in speed.display
    assert "50" in speed.display


def test_gtsdb_mapping_roundtrip():
    tax = load_taxonomy()
    assert tax.map_gtsdb(14) == tax.by_key("R-2").id
    assert tax.map_gtsdb(13) == tax.by_key("R-1").id
    assert tax.map_gtsdb(2) == tax.by_key("R-301_50").id
    assert tax.map_gtsdb(9) == tax.by_key("R-305").id
    assert tax.map_gtsdb(16) is None
    assert tax.map_gtsdb(40) == tax.by_key("R-402").id


def test_2025_codes_not_old_catalog():
    tax = load_taxonomy()
    # In the 2025 catalogue, no-overtaking is R-305, not the old R-302.
    assert tax.by_key("R-305").gtsdb == 9
    assert all(c.key != "R-302" for c in tax.classes)


def test_gtsdb_splits_are_contiguous():
    assert split_for_index(0) == "train"
    assert split_for_index(499) == "train"
    assert split_for_index(500) == "val"
    assert split_for_index(599) == "val"
    assert split_for_index(600) == "test"
    assert split_for_index(899) == "test"
    with pytest.raises(ValueError):
        split_for_index(900)


def test_box_to_yolo_center():
    x, y, w, h = box_to_yolo(0, 0, 1360, 800, 1360, 800)
    assert abs(x - 0.5) < 1e-6
    assert abs(y - 0.5) < 1e-6
    assert abs(w - 1.0) < 1e-6
    assert abs(h - 1.0) < 1e-6


def test_parse_gt_line():
    name, l, t, r, b, cid = parse_gt_line("00001.ppm;10;20;30;40;14")
    assert name == "00001.ppm"
    assert (l, t, r, b, cid) == (10, 20, 30, 40, 14)


def test_overlay_draws_without_crash():
    import numpy as np

    from roadsignai.infer.overlay import OverlayDet, draw_detections

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = [OverlayDet(xyxy=(10, 10, 80, 80), class_id=14, conf=0.9, track_id=1)]
    out = draw_detections(frame, dets, fps=25.0)
    assert out.shape == frame.shape
    assert out.sum() > 0


def test_resolve_data_yaml_makes_path_absolute(tmp_path: Path):
    from roadsignai.io import dump_yaml, load_yaml, resolve_data_yaml

    (tmp_path / "data" / "ds").mkdir(parents=True)
    yaml_path = tmp_path / "configs" / "ds.yaml"
    dump_yaml(yaml_path, {"path": "../data/ds", "train": "images/train", "names": {0: "a"}})
    resolved = resolve_data_yaml(yaml_path)
    assert resolved.name == "ds.resolved.yaml"
    assert Path(load_yaml(resolved)["path"]) == (tmp_path / "data" / "ds").resolve()


def test_v1_classifier_checkpoint_loads_with_newer_taxonomy():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from roadsignai.training.classify import build_model, head_size

    v1 = build_model(36, pretrained=False).state_dict()
    assert head_size(v1) == 36
    assert load_taxonomy().n_classes > 36
    model = build_model(head_size(v1), pretrained=False)
    model.load_state_dict(v1)
    assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 36)


def test_device_suffix_keeps_reference_gpu_filenames():
    from roadsignai.hw import device_suffix

    assert device_suffix("GTX 1650") == ""
    assert device_suffix("AMD Radeon Graphics (ROCm)") == "_amd-radeon-graphics-rocm"
    assert device_suffix("CPU") == "_cpu"


def test_spanish_codes_match_the_gtsdb_pictograms():
    tax = load_taxonomy()
    # GTSDB 40 is the roundabout (R-402), not "únicas direcciones permitidas" (R-403).
    assert tax.by_key("R-402").gtsdb == 40
    # GTSDB 41 is end of no-overtaking (R-502); R-506 is end of minimum speed.
    assert tax.by_key("R-502").gtsdb == 41
    # Double curve starting to the left and narrowing on the right only.
    assert tax.by_key("P-14b").gtsdb == 21
    assert tax.by_key("P-17a").gtsdb == 24
    for old in ("R-403", "R-506", "P-14", "P-17"):
        assert all(c.key != old for c in tax.classes)
