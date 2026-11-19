"""Block cross-validation over the 600 hand-labelled GTSDB train+val images.

The official val block (00500-00599) has 69 boxes and misses 17 of 37 classes,
so picking `best.pt` on it is close to a coin flip. Here the same 600 images are
cut into six contiguous blocks of 100 (never a random frame split); fold 5 is
exactly the old val block. Each fold trains on the other five blocks plus every
extra train source, and validates on its block plus any other hand-labelled val
source (e.g. DFG test). Synthetic images whose background came from the
validation block are dropped from that fold's training list, otherwise the real
signs kept in those backgrounds would leak into training.
The official test split (00600-00899) is never used here.
"""

from __future__ import annotations

from pathlib import Path

from roadsignai import REPO_ROOT
from roadsignai.io import dump_yaml, load_yaml

BLOCK = 100
N_FOLDS = 6  # 600 images / 100


def fold_of(index: int) -> int:
    if not 0 <= index < BLOCK * N_FOLDS:
        raise ValueError(f"GTSDB index {index} is not in train+val")
    return index // BLOCK


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*.jpg"))


def _gtsdb_index(path: Path) -> int | None:
    return int(path.stem) if path.stem.isdigit() else None


def _synthetic_backgrounds(synthetic_root: Path) -> dict[str, str]:
    manifest = synthetic_root / "manifest.csv"
    if not manifest.exists():
        return {}
    out: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines()[1:]:
        stem, _, bg = line.partition(",")
        out[stem] = bg
    return out


def make_fold_yaml(data_yaml: Path, fold: int, out_dir: Path | None = None) -> Path:
    """Write fold `fold` of `data_yaml` as txt image lists + yaml; return the yaml path."""
    if not 0 <= fold < N_FOLDS:
        raise ValueError(f"fold must be in 0..{N_FOLDS - 1}")
    data_yaml = data_yaml if data_yaml.is_absolute() else REPO_ROOT / data_yaml
    cfg = load_yaml(data_yaml)
    root = Path(str(cfg["path"]))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    as_list = lambda v: v if isinstance(v, list) else [v]  # noqa: E731
    train_dirs = [root / d for d in as_list(cfg["train"])]
    val_dirs = [root / d for d in as_list(cfg["val"])]

    gtsdb_dirs = [d for d in train_dirs + val_dirs if "gtsdb" in d.as_posix() and d.name in {"train", "val"}]
    gtsdb_images = [p for d in gtsdb_dirs for p in _images(d)]
    in_fold = lambda p: _gtsdb_index(p) is not None and fold_of(_gtsdb_index(p)) == fold  # noqa: E731

    train: list[Path] = [p for p in gtsdb_images if not in_fold(p)]
    val: list[Path] = [p for p in gtsdb_images if in_fold(p)]
    held_out = {f"gtsdb:{p.stem}" for p in val}
    dropped = 0
    for d in train_dirs:
        if d in gtsdb_dirs:
            continue
        backgrounds = _synthetic_backgrounds(d.parent.parent) if "synthetic" in d.as_posix() else {}
        for p in _images(d):
            if backgrounds.get(p.stem) in held_out:
                dropped += 1
                continue
            train.append(p)
    for d in val_dirs:
        if d not in gtsdb_dirs:
            val.extend(_images(d))

    out_dir = out_dir or (REPO_ROOT / "data" / "processed" / "folds" / data_yaml.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_txt = out_dir / f"fold{fold}_train.txt"
    val_txt = out_dir / f"fold{fold}_val.txt"
    train_txt.write_text("".join(f"{p}\n" for p in train), encoding="utf-8")
    val_txt.write_text("".join(f"{p}\n" for p in val), encoding="utf-8")
    fold_yaml = out_dir / f"fold{fold}.yaml"
    dump_yaml(
        fold_yaml,
        {
            "path": str(out_dir),
            "train": str(train_txt),
            "val": str(val_txt),
            "test": str((root / cfg["test"]).resolve()) if "test" in cfg else None,
            "names": cfg["names"],
            "nc": cfg["nc"],
        },
    )
    print(f"[folds] {data_yaml.stem} fold {fold}: train {len(train)} (dropped {dropped} leaked synthetic), val {len(val)}")
    return fold_yaml
