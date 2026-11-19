from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve

from tqdm import tqdm

from roadsignai import REPO_ROOT
from roadsignai.io import load_yaml

SOURCES_PATH = REPO_ROOT / "configs" / "data" / "sources.yaml"
RAW_DIR = REPO_ROOT / "data" / "raw"


class _TqdmUpTo(tqdm):
    def update_to(self, b: int = 1, bsize: int = 1, tsize: int | None = None) -> None:
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} already exists")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url}")
    try:
        with _TqdmUpTo(unit="B", unit_scale=True, miniters=1, desc=dest.name) as bar:
            urlretrieve(url, filename=tmp, reporthook=bar.update_to)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return dest


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["unzip", "-q", "-n", str(zip_path), "-d", str(out_dir)],
        check=True,
    )


def download_gtsdb(raw_dir: Path | None = None) -> Path:
    raw_dir = raw_dir or RAW_DIR
    sources = load_yaml(SOURCES_PATH)
    url = sources["gtsdb"]["url"]
    zip_path = download_file(url, raw_dir / "FullIJCNN2013.zip")
    extracted = raw_dir / "FullIJCNN2013"
    marker = extracted / "gt.txt"
    if not marker.exists():
        extract_zip(zip_path, raw_dir)
        if not marker.exists():
            nested = raw_dir / "FullIJCNN2013"
            if not nested.exists():
                raise FileNotFoundError(f"Expected {marker} after extracting GTSDB")
    return extracted if extracted.exists() else raw_dir / "FullIJCNN2013"


def download_gtsrb(raw_dir: Path | None = None) -> Path:
    raw_dir = raw_dir or RAW_DIR
    sources = load_yaml(SOURCES_PATH)
    gtsrb = sources["gtsrb"]
    for key in ("train_url", "test_images_url", "test_gt_url"):
        url = gtsrb[key]
        dest = raw_dir / Path(url).name
        download_file(url, dest)
        extract_zip(dest, raw_dir)
    return raw_dir / "GTSRB"


def download_dorie(raw_dir: Path | None = None) -> Path:
    raw_dir = raw_dir or RAW_DIR
    sources = load_yaml(SOURCES_PATH)
    url = sources["dorie"]["url"]
    zip_path = download_file(url, raw_dir / "DORIE.zip")
    extract_zip(zip_path, raw_dir / "dorie")
    return raw_dir / "dorie"


def download_dfg(raw_dir: Path | None = None) -> Path:
    """DFG (Slovenia), CC BY-NC-SA 4.0. ~7.5 GB of images plus COCO annotations."""
    import tarfile
    import zipfile

    from roadsignai.data.dfg import DFG_URLS

    out = (raw_dir or RAW_DIR) / "dfg"
    annot = download_file(DFG_URLS["annot"], out / "DFG-tsd-annot-json.zip")
    difficult = download_file(DFG_URLS["annot_difficult"], out / "DFG-tsd-aug-annot-json-with-difficult-samples.zip")
    images = download_file(DFG_URLS["images"], out / "JPEGImages.tar.bz2")
    if not (out / "annot" / "train.json").exists():
        zipfile.ZipFile(annot).extractall(out / "annot")
    if not (out / "annot_aug" / "train-difficult.json").exists():
        zipfile.ZipFile(difficult).extractall(out / "annot_aug")
    if not (out / "JPEGImages").exists():
        with tarfile.open(images, "r:bz2") as tar:
            tar.extractall(out, filter="data")
    return out


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    targets = args or ["gtsdb", "gtsrb"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for target in targets:
        if target == "gtsdb":
            download_gtsdb()
        elif target == "gtsrb":
            download_gtsrb()
        elif target == "dorie":
            download_dorie()
        elif target == "dfg":
            download_dfg()
        elif target == "uah":
            from roadsignai.data.uah import download_uah

            download_uah()
        elif target == "all":
            download_gtsdb()
            download_gtsrb()
        elif target == "signs":
            from roadsignai.data.sign_svg import download_catalog

            download_catalog()
        elif target == "backgrounds":
            from roadsignai.data.synthetic import download_road_backgrounds

            download_road_backgrounds()
        else:
            raise SystemExit(f"Unknown dataset: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
