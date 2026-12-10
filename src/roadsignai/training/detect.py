from __future__ import annotations

from pathlib import Path
from typing import Any

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json, load_yaml, repo_relative, resolve_data_yaml


def _resolve_model(cfg: dict[str, Any]) -> str:
    model = str(cfg["model"])
    if Path(model).suffix == ".pt" and not Path(model).exists():
        # Ultralytics downloads pretrained weights by name.
        return model
    return model


def train_detect(exp_path: Path, fold: int | None = None) -> Path:
    from ultralytics import YOLO

    cfg = load_yaml(exp_path)
    if fold is None:
        resolved = resolve_data_yaml(cfg["data"])
    else:
        from roadsignai.data.folds import make_fold_yaml

        resolved = make_fold_yaml(Path(cfg["data"]), fold)
        cfg["name"] = f"{cfg['name']}_fold{fold}"
    try:
        from ultralytics import settings as yolo_settings

        yolo_settings.update({"datasets_dir": str(REPO_ROOT)})
    except Exception:
        pass

    model_name = _resolve_model(cfg)
    try:
        model = YOLO(model_name)
    except Exception as exc:
        fallback = cfg.get("fallback_model")
        if not fallback:
            raise
        print(f"[train] {model_name} unavailable ({exc}); falling back to {fallback}")
        model = YOLO(fallback)
        model_name = fallback

    kwargs = {
        "data": str(resolved),
        "imgsz": int(cfg["imgsz"]),
        "epochs": int(cfg["epochs"]),
        "batch": int(cfg["batch"]),
        "device": cfg.get("device", 0),
        "amp": bool(cfg.get("amp", True)),
        "patience": int(cfg.get("patience", 20)),
        "seed": int(cfg.get("seed", 42)),
        "workers": int(cfg.get("workers", 4)),
        "project": str(REPO_ROOT / cfg.get("project", "runs/detect")),
        "name": cfg["name"],
        "exist_ok": bool(cfg.get("exist_ok", True)),
        "cos_lr": bool(cfg.get("cos_lr", True)),
        "mosaic": float(cfg.get("mosaic", 1.0)),
        "close_mosaic": int(cfg.get("close_mosaic", 10)),
        "hsv_h": float(cfg.get("hsv_h", 0.015)),
        "hsv_s": float(cfg.get("hsv_s", 0.7)),
        "hsv_v": float(cfg.get("hsv_v", 0.4)),
        "degrees": float(cfg.get("degrees", 0.0)),
        "translate": float(cfg.get("translate", 0.1)),
        "scale": float(cfg.get("scale", 0.5)),
        "shear": float(cfg.get("shear", 0.0)),
        "perspective": float(cfg.get("perspective", 0.0)),
        "fliplr": float(cfg.get("fliplr", 0.0)),
        "plots": True,
        "pretrained": True,
    }
    # Fine-tunes from a trained detector set their own optimiser, rate and warmup.
    for key in ("optimizer", "lr0", "lrf", "warmup_epochs"):
        if key in cfg:
            kwargs[key] = cfg[key]
    try:
        results = model.train(**kwargs)
        save_dir = Path(results.save_dir)
    except FileNotFoundError as exc:
        save_dir = REPO_ROOT / cfg.get("project", "runs/detect") / cfg["name"]
        best = save_dir / "weights" / "best.pt"
        if not best.exists():
            raise
        print(f"[train] final val failed after checkpoints were saved ({exc}); using {best}")
    dump_json(
        REPO_ROOT / "outputs" / "metrics" / f"{cfg['name']}_train.json",
        {
            "experiment": cfg["name"],
            "model": model_name,
            "save_dir": repo_relative(save_dir),
            "best": repo_relative(save_dir / "weights" / "best.pt"),
        },
    )
    return save_dir / "weights" / "best.pt"


def _last_val_row(results_csv: Path) -> dict[str, float]:
    import csv

    with results_csv.open(encoding="utf-8") as handle:
        rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(handle)]
    last = rows[-1]
    return {
        "epochs": len(rows),
        "mAP50": float(last["metrics/mAP50(B)"]),
        "mAP50-95": float(last["metrics/mAP50-95(B)"]),
        "precision": float(last["metrics/precision(B)"]),
        "recall": float(last["metrics/recall(B)"]),
    }


def train_detect_cv(exp_path: Path, folds: str = "all") -> Path:
    """Train one model per GTSDB block fold and summarise the last-epoch val metrics.

    The last epoch, not the best one, is reported: picking the best epoch on the
    same block it is scored on would be optimistic.
    """
    import statistics

    from roadsignai.data.folds import N_FOLDS

    cfg = load_yaml(exp_path)
    wanted = list(range(N_FOLDS)) if folds == "all" else [int(f) for f in folds.split(",")]
    per_fold: dict[int, dict[str, float]] = {}
    for fold in wanted:
        best = train_detect(exp_path, fold=fold)
        per_fold[fold] = _last_val_row(best.parent.parent / "results.csv")
    summary: dict = {"experiment": cfg["name"], "folds": per_fold}
    for metric in ("mAP50", "mAP50-95"):
        values = [m[metric] for m in per_fold.values()]
        summary[metric] = {
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        }
    out = REPO_ROOT / "outputs" / "metrics" / f"{cfg['name']}_cv.json"
    dump_json(out, summary)
    return out
