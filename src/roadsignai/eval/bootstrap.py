"""mAP with a bootstrap confidence interval over test images.

The GTSDB test split has 349 boxes and 14 of its 31 classes have five instances
or fewer, so a single mAP number hides a lot of noise. This resamples images
with replacement, recomputes mAP each time with Ultralytics' own matching and
AP code, and reports the 2.5-97.5 % interval. Two models whose intervals
overlap heavily are not shown to be different by this test set.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json, repo_relative
from roadsignai.taxonomy import load_taxonomy


def _map(per_image: list[dict], index: np.ndarray, nc: int) -> tuple[float, float, np.ndarray, np.ndarray]:
    from ultralytics.utils.metrics import ap_per_class

    tp = np.concatenate([per_image[i]["tp"] for i in index]) if len(index) else np.zeros((0, 10), bool)
    conf = np.concatenate([per_image[i]["conf"] for i in index])
    pcls = np.concatenate([per_image[i]["pred_cls"] for i in index])
    tcls = np.concatenate([per_image[i]["true_cls"] for i in index])
    if len(tcls) == 0:
        return float("nan"), float("nan"), np.array([]), np.array([])
    result = ap_per_class(tp, conf, pcls, tcls)
    ap, classes = result[5], result[6]
    return float(ap[:, 0].mean()), float(ap.mean()), ap[:, 0], classes


def collect_predictions(
    weights: Path,
    data_yaml: Path,
    split: str = "test",
    imgsz: int = 640,
    device: str | int = "cpu",
    speed_reader: Path | None = None,
) -> list[dict]:
    """Per-image TP matrix, confidences and classes, recorded inside Ultralytics' own validator.

    Going through `model.val` (multi-label NMS, rect batches, its matching) keeps the
    point estimate identical to the number `roadsignai eval` reports.
    """
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator

    from roadsignai.io import resolve_data_yaml

    records: list[dict] = []

    base = DetectionValidator
    if speed_reader is not None:
        from roadsignai.eval.speed_reader import with_speed_reader

        base = with_speed_reader(DetectionValidator, speed_reader)

    class RecordingValidator(base):
        def init_metrics(self, model):  # noqa: ANN001
            super().init_metrics(model)
            update = self.metrics.update_stats

            def update_and_record(stat: dict) -> None:
                records.append(
                    {
                        "image": stat["im_name"],
                        "tp": np.asarray(stat["tp"], dtype=bool),
                        "conf": np.asarray(stat["conf"], dtype=np.float32),
                        "pred_cls": np.asarray(stat["pred_cls"]).astype(int),
                        "true_cls": np.asarray(stat["target_cls"]).astype(int),
                    }
                )
                update(stat)

            self.metrics.update_stats = update_and_record

    YOLO(str(weights)).val(
        validator=RecordingValidator,
        data=str(resolve_data_yaml(data_yaml)),
        split=split,
        imgsz=imgsz,
        device=device,
        plots=False,
        verbose=False,
    )
    return records


def bootstrap_eval(
    weights: Path,
    data_yaml: Path | None = None,
    split: str = "test",
    imgsz: int = 640,
    n_boot: int = 1000,
    seed: int = 0,
    device: str | int = "cpu",
    speed_reader: Path | None = None,
) -> dict:
    taxonomy = load_taxonomy()
    data_yaml = Path(data_yaml or (REPO_ROOT / "configs" / "data" / "gtsdb_dgt.yaml"))
    if not data_yaml.is_absolute():
        data_yaml = REPO_ROOT / data_yaml
    per_image = collect_predictions(weights, data_yaml, split=split, imgsz=imgsz, device=device, speed_reader=speed_reader)
    nc = taxonomy.n_classes
    all_idx = np.arange(len(per_image))
    map50, map5095, ap50, classes = _map(per_image, all_idx, nc)
    rng = np.random.default_rng(seed)
    boots50, boots5095 = [], []
    # Percentile interval over image resamples. A resample can lose every instance of
    # a rare class, which changes which classes are averaged; that is part of the
    # real uncertainty of a 31-class mAP measured on 349 boxes.
    for _ in range(n_boot):
        sample = rng.integers(0, len(per_image), len(per_image))
        b50, b5095, _, _ = _map(per_image, sample, nc)
        boots50.append(b50)
        boots5095.append(b5095)
    counts = np.bincount(np.concatenate([p["true_cls"] for p in per_image]), minlength=nc)
    metrics = {
        "weights": repo_relative(weights),
        "speed_reader": repo_relative(speed_reader) if speed_reader else None,
        "split": split,
        "imgsz": imgsz,
        "n_images": len(per_image),
        "n_boxes": int(counts.sum()),
        "n_boot": n_boot,
        "mAP50": map50,
        "mAP50_ci95": [float(np.nanpercentile(boots50, 2.5)), float(np.nanpercentile(boots50, 97.5))],
        "mAP50-95": map5095,
        "mAP50-95_ci95": [float(np.nanpercentile(boots5095, 2.5)), float(np.nanpercentile(boots5095, 97.5))],
        "classes_with_le5_instances": [taxonomy.by_id(int(c)).key for c in range(nc) if 0 < counts[c] <= 5],
        "per_class": {
            taxonomy.by_id(int(c)).key: {"ap50": float(a), "instances": int(counts[int(c)])}
            for a, c in zip(ap50, classes)
        },
    }
    name = Path(weights).stem
    if name in {"best", "last"}:
        name = Path(weights).resolve().parent.parent.name
    if data_yaml.stem != "gtsdb_dgt":  # keep GTSDB names as they were; tag other test sets
        name = f"{name}_{data_yaml.stem}"
    if speed_reader is not None:
        name = f"{name}_reader"
    dump_json(REPO_ROOT / "outputs" / "metrics" / f"{name}_{split}_bootstrap.json", metrics)
    return metrics
