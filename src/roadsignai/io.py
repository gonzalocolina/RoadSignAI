from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from roadsignai import REPO_ROOT


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def dump_yaml(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def repo_path(*parts: str) -> Path:
    return REPO_ROOT.joinpath(*parts)


def repo_relative(path: Path | str) -> str:
    """Repo-relative posix path when ``path`` is inside the repo.

    Metrics and exports record this instead of an absolute home directory.
    """
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return candidate.as_posix()


def resolve_data_yaml(data_yaml: Path | str) -> Path:
    """Write `<name>.resolved.yaml` with an absolute `path` and return it.

    Dataset yamls store `path` relative to the yaml so the repo can move.
    Ultralytics resolves a relative `path` against the cwd or its global
    datasets_dir instead, so every train/val call goes through this.
    """
    data_path = Path(data_yaml)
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
    return resolved
