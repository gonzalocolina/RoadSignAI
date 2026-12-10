from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from roadsignai.data.dfg import DFG_TO_DGT, _looks_like_ours
from roadsignai.data.folds import N_FOLDS, fold_of, make_fold_yaml
from roadsignai.data.gtsdb import erase_boxes, load_corrections, read_gt_rows
from roadsignai.io import dump_yaml, load_yaml
from roadsignai.taxonomy import load_taxonomy


def _write_gt(root: Path, lines: list[str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "gt.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_corrections_add_boxes_and_drop_duplicates(tmp_path: Path):
    _write_gt(tmp_path, ["00340.ppm;827;543;851;567;14", "00340.ppm;827;543;851;567;14"])
    corrections = {"add": [{"file": "00092.ppm", "box": [92, 417, 116, 442], "gtsdb": 35}], "erase_dropped_in": []}
    rows = read_gt_rows(tmp_path, corrections)
    assert rows["00340.ppm"] == [(14, 827, 543, 851, 567)]
    assert rows["00092.ppm"] == [(35, 92, 417, 116, 442)]


def test_corrections_never_touch_test(tmp_path: Path):
    _write_gt(tmp_path, ["00001.ppm;1;1;20;20;14"])
    bad = {"add": [{"file": "00700.ppm", "box": [1, 1, 20, 20], "gtsdb": 14}], "erase_dropped_in": []}
    with pytest.raises(ValueError):
        read_gt_rows(tmp_path, bad)


def test_repo_corrections_are_valid():
    tax = load_taxonomy()
    corrections = load_corrections()
    assert set(corrections["erase_dropped_in"]) <= {"train", "val"}
    for item in corrections["add"]:
        assert int(Path(item["file"]).stem) < 600
        assert 0 <= int(item["gtsdb"]) <= 42
        if tax.map_gtsdb(int(item["gtsdb"])) is None:
            # A sign outside the taxonomy is added only so that it gets painted out.
            split = "train" if int(Path(item["file"]).stem) < 500 else "val"
            assert split in corrections["erase_dropped_in"]
    for item in corrections["add_taxonomy"]:
        assert int(Path(item["file"]).stem) < 600
        tax.by_key(item["key"])


def test_erase_keeps_labelled_neighbours():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[10:30, 10:30] = 255  # dropped sign
    image[30:50, 10:30] = 128  # labelled sign right below, same pole
    out = erase_boxes(image, [(10, 10, 30, 30)], keep=[(10, 30, 30, 50)])
    assert np.array_equal(out[31:50, 10:30], image[31:50, 10:30])
    assert out[15:25, 15:25].mean() < 200


def test_dfg_mapping_targets_exist():
    tax = load_taxonomy()
    for dfg, key in DFG_TO_DGT.items():
        tax.by_key(key)
        assert _looks_like_ours(dfg) or dfg.startswith("III-")
    # Mirror images that must not be merged into our classes.
    for mirrored in ("I-2.1", "I-5", "I-5.2", "II-47.1"):
        assert mirrored not in DFG_TO_DGT
        assert _looks_like_ours(mirrored)


def test_fold_blocks():
    assert N_FOLDS == 6
    assert fold_of(0) == 0 and fold_of(99) == 0 and fold_of(500) == 5 and fold_of(599) == 5
    with pytest.raises(ValueError):
        fold_of(600)


def test_fold_yaml_drops_leaked_synthetic(tmp_path: Path):
    root = tmp_path / "processed"
    for split, stems in (("train", ["00000", "00150"]), ("val", ["00550"])):
        d = root / "gtsdb_dgt" / "images" / split
        d.mkdir(parents=True)
        for s in stems:
            (d / f"{s}.jpg").write_bytes(b"x")
    syn = root / "synthetic" / "images" / "train"
    syn.mkdir(parents=True)
    (syn / "P-13b_000.jpg").write_bytes(b"x")
    (syn / "P-13b_001.jpg").write_bytes(b"x")
    (root / "synthetic" / "manifest.csv").write_text(
        "stem,background\nP-13b_000,gtsdb:00150\nP-13b_001,gtsdb:00000\n", encoding="utf-8"
    )
    data = tmp_path / "data.yaml"
    dump_yaml(
        data,
        {
            "path": str(root),
            "train": ["gtsdb_dgt/images/train", "synthetic/images/train"],
            "val": ["gtsdb_dgt/images/val"],
            "test": "gtsdb_dgt/images/test",
            "names": {0: "a"},
            "nc": 1,
        },
    )
    fold_yaml = make_fold_yaml(data, 1, out_dir=tmp_path / "folds")
    cfg = load_yaml(fold_yaml)
    train = Path(cfg["train"]).read_text(encoding="utf-8").split()
    val = Path(cfg["val"]).read_text(encoding="utf-8").split()
    assert [Path(p).stem for p in val] == ["00150"]
    assert sorted(Path(p).stem for p in train) == ["00000", "00550", "P-13b_001"]


def test_bootstrap_map_on_recorded_stats():
    pytest.importorskip("ultralytics")
    from roadsignai.eval.bootstrap import _map

    perfect = {
        "tp": np.ones((1, 10), dtype=bool),
        "conf": np.array([0.9], dtype=np.float32),
        "pred_cls": np.array([3]),
        "true_cls": np.array([3]),
    }
    missed = {
        "tp": np.zeros((0, 10), dtype=bool),
        "conf": np.zeros(0, dtype=np.float32),
        "pred_cls": np.zeros(0, dtype=int),
        "true_cls": np.array([5]),
    }
    map50, _, _, classes = _map([perfect, missed], np.array([0, 1]), nc=6)
    assert sorted(classes.tolist()) == [3, 5]
    assert 0.4 < map50 < 0.6  # class 3 perfect, class 5 never found
    only_perfect, _, _, _ = _map([perfect, missed], np.array([0, 0]), nc=6)
    assert only_perfect > 0.9


def test_uah_labels_are_valid():
    from roadsignai.data.uah import category, load_labels

    tax = load_taxonomy()
    labels = load_labels()
    cats = {category(name) for name in labels["images"]}
    assert set(labels["test_categories"]) <= cats
    assert not set(labels["duplicates"]) & set(labels["images"])  # exact copies are skipped
    n = 0
    for name, entry in labels["images"].items():
        for key, left, top, right, bottom in entry["labels"]:
            tax.by_key(key)
            assert 0 <= left < right and 0 <= top < bottom, name
            assert 0.25 < (right - left) / (bottom - top) < 3, (name, key)  # Rotation*: signs seen edge-on
            n += 1
        for left, top, right, bottom in entry["erase"]:
            assert left < right and top < bottom
    assert n > 600


def test_r301_40_is_appended_not_inserted():
    tax = load_taxonomy()
    assert tax.by_key("R-301_40").id == 37
    assert tax.by_key("R-301_90").id == 36
    assert DFG_TO_DGT["II-30-40"] == "R-301_40"
    assert tax.by_key("P-4").id == 40  # the 40 trained classes keep their ids
    assert DFG_TO_DGT["I-30"] == "P-4"


def test_dfg_curves_are_not_swapped():
    assert DFG_TO_DGT["I-1"] == "P-13b"  # curve to the left
    assert DFG_TO_DGT["I-1.1"] == "P-13a"  # curve to the right


def test_dfg_corrections_are_valid():
    from roadsignai.data.dfg import load_corrections

    tax = load_taxonomy()
    fixes = load_corrections()
    assert fixes, "dfg_corrections.yaml should list at least one fix"
    for name, fix in fixes.items():
        assert name.endswith(".jpg")
        for key, (left, top, right, bottom) in fix["add"]:
            tax.by_key(key)
            assert 0 <= left < right <= 1920 and 0 <= top < bottom <= 1080
        for left, top, right, bottom in fix["erase"]:
            assert 0 <= left < right <= 1920 and 0 <= top < bottom <= 1080
