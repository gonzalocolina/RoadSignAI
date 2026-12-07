from __future__ import annotations

from pathlib import Path

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json, load_yaml, repo_relative, resolve_data_yaml
from roadsignai.taxonomy import load_taxonomy


def eval_detect(
    weights: Path,
    data_yaml: Path | None = None,
    split: str = "test",
    imgsz: int = 640,
    speed_reader: Path | None = None,
) -> dict:
    from ultralytics import YOLO

    taxonomy = load_taxonomy()
    data_yaml = data_yaml or (REPO_ROOT / "configs" / "data" / "gtsdb_dgt.yaml")
    data_cfg = load_yaml(data_yaml)
    n_classes = int(data_cfg.get("nc", taxonomy.n_classes))
    try:
        from ultralytics import settings as yolo_settings

        yolo_settings.update({"datasets_dir": str(REPO_ROOT)})
    except Exception:
        pass
    model = YOLO(str(weights))
    extra = {}
    if speed_reader is not None:
        from ultralytics.models.yolo.detect import DetectionValidator

        from roadsignai.eval.speed_reader import with_speed_reader

        extra["validator"] = with_speed_reader(DetectionValidator, speed_reader)
    results = model.val(
        **extra,
        data=str(resolve_data_yaml(data_yaml)),
        split=split,
        imgsz=imgsz,
        plots=True,
        save_json=True,
        device=0 if _cuda() else "cpu",
    )
    metrics = {
        "weights": repo_relative(weights),
        "speed_reader": repo_relative(speed_reader) if speed_reader else None,
        "split": split,
        "imgsz": imgsz,
        "precision": _metric(results, "mp"),
        "recall": _metric(results, "mr"),
        "mAP50": _metric(results, "map50"),
        "mAP50-95": _metric(results, "map"),
        "n_classes": n_classes,
        "per_class_ap50": (
            {"traffic_sign": _metric(results, "map50")}
            if n_classes == 1
            else _per_class(results, taxonomy)
        ),
        "coco_size": {
            "small": _metric(results, "map_small"),
            "medium": _metric(results, "map_medium"),
            "large": _metric(results, "map_large"),
        },
    }
    name = Path(weights).stem
    if name in {"best", "last"}:
        name = Path(weights).resolve().parent.parent.name
    if Path(data_yaml).stem != "gtsdb_dgt":  # keep GTSDB names as they were; tag other test sets
        name = f"{name}_{Path(data_yaml).stem}"
    if speed_reader is not None:
        name = f"{name}_reader"
    dump_json(REPO_ROOT / "outputs" / "metrics" / f"{name}_{split}.json", metrics)
    return metrics


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def _metric(results, attr: str) -> float | None:
    box = getattr(results, "box", None)
    if box is None:
        return None
    value = getattr(box, attr, None)
    if value is None:
        return None
    try:
        return float(value)
    except TypeError:
        return float(value.item())


def _per_class(results, taxonomy) -> dict[str, float]:
    box = getattr(results, "box", None)
    if box is None or getattr(box, "ap50", None) is None:
        return {}
    ap50 = box.ap50
    indices = getattr(box, "ap_class_index", None)
    out = {}
    if indices is None:
        for idx, cls in enumerate(taxonomy.classes):
            try:
                out[cls.key] = float(ap50[idx])
            except Exception:
                continue
        return out
    for pos, class_id in enumerate(indices):
        try:
            key = taxonomy.by_id(int(class_id)).key
            out[key] = float(ap50[pos])
        except Exception:
            continue
    return out
