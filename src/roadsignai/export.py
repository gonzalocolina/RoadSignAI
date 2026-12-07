from __future__ import annotations

from pathlib import Path

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json, repo_relative


def export_onnx(weights: Path, imgsz: int = 640, half: bool = False) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    exported = model.export(format="onnx", imgsz=imgsz, half=half, simplify=True, opset=12)
    exported_path = Path(str(exported))
    dest_dir = REPO_ROOT / "weights"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / exported_path.name
    if exported_path.resolve() != dest.resolve():
        dest.write_bytes(exported_path.read_bytes())
    dump_json(
        REPO_ROOT / "outputs" / "metrics" / f"export_{exported_path.stem}.json",
        {
            "source": repo_relative(weights),
            "onnx": repo_relative(dest),
            "imgsz": imgsz,
            "half": half,
            "size_mb": round(dest.stat().st_size / (1024**2), 2),
        },
    )
    return dest
