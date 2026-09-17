from __future__ import annotations

from pathlib import Path
from typing import Any

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json, dump_yaml, load_yaml


def _resolve_model(cfg: dict[str, Any]) -> str:
    model = str(cfg["model"])
    if Path(model).suffix == ".pt" and not Path(model).exists():
        # Ultralytics downloads pretrained weights by name.
        return model
    return model


def train_detect(exp_path: Path) -> Path:
    from ultralytics import YOLO

    cfg = load_yaml(exp_path)
    data = cfg["data"]
    data_path = Path(data)
    if not data_path.is_absolute():
        data_path = REPO_ROOT / data_path
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset yaml missing: {data_path}. Run `roadsignai prepare` first."
        )
    data_cfg = load_yaml(data_path)
    ds_root = Path(str(data_cfg["path"]))
    if not ds_root.is_absolute():
        ds_root = (data_path.parent / ds_root).resolve()
    data_cfg["path"] = str(ds_root)
    resolved = data_path.with_name(data_path.stem + ".resolved.yaml")
    dump_yaml(resolved, data_cfg)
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
            "save_dir": str(save_dir),
            "best": str(save_dir / "weights" / "best.pt"),
        },
    )
    return save_dir / "weights" / "best.pt"
