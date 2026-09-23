"""Load official Spanish sign artwork from Wikimedia Commons.

Files live in data/signs/catalog/{key}.svg or .png. They are not drawn here.
"""

from __future__ import annotations

import hashlib
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.taxonomy import SignClass, Taxonomy, load_taxonomy

CATALOG_DIR = REPO_ROOT / "data" / "signs" / "catalog"

# Wikimedia Commons filenames (spaces stored as underscores).
COMMONS_FILES: dict[str, str] = {
    "R-301_20": "Spain_traffic_signal_r301-20.svg",
    "R-301_30": "Spain_traffic_signal_r301-30.svg",
    "R-301_50": "Spain_traffic_signal_r301-50.svg",
    "R-301_60": "Spain_traffic_signal_r301-60.svg",
    "R-301_70": "Spain_traffic_signal_r301-70.svg",
    "R-301_80": "Spain_traffic_signal_r301-80.svg",
    "R-301_90": "Spain_traffic_signal_r301-90.svg",
    "R-501_80": "Spain_traffic_signal_R-501_(80).svg",
    "R-301_100": "Spain_traffic_signal_r301-100.svg",
    "R-301_120": "Spain_traffic_signal_r301-120.svg",
    "R-305": "Spain_traffic_signal_r305.svg",
    "R-306": "Spain_traffic_signal_r306.svg",
    "P-1": "Spain_traffic_signal_p1.svg",
    "R-3": "Spain_traffic_signal_r3.svg",
    "R-1": "Spain_traffic_signal_r1.svg",
    "R-2": "Spain_traffic_signal_r2.svg",
    "R-100": "Spain_traffic_signal_r100.svg",
    "R-101": "Spain_traffic_signal_r101.svg",
    "P-50": "Spain_traffic_sign_p50.svg",
    "P-13b": "Spain_traffic_signal_p13b.svg",
    "P-13a": "Spain_traffic_signal_p13a.svg",
    "P-14": "Spain_traffic_signal_p14a.svg",
    "P-15": "Spain_traffic_signal_p15.svg",
    "P-19": "Spain_traffic_signal_p19.svg",
    "P-17": "Spain_traffic_signal_p17.svg",
    "P-18": "Spain_traffic_signal_p18.svg",
    "P-3": "Spain_traffic_signal_p3.svg",
    "P-20a": "Spain_traffic_signal_P-20a.svg",
    "P-21a": "Spain_traffic_signal_p21-a,_2023_set.svg",
    "P-22b": "Spain_traffic_signal_P-22b_(2023).svg",
    "R-500": "Spain_traffic_signal_r500.svg",
    "R-400_right": "Spain_traffic_signal_r400a.svg",
    "R-400_left": "Spain_traffic_signal_r400b.svg",
    "R-400_ahead": "Spain_traffic_signal_r400c.svg",
    "R-401": "Spain_traffic_signal_r401a.svg",
    "R-403": "Spain_traffic_signal_r403a.svg",
    "R-506": "Spain_traffic_signal_r506.svg",
}

_USER_AGENT = "RoadSignAI/1.0 (dataset; local research)"


def _commons_thumb_url(filename: str, width: int = 512) -> str:
    digest = hashlib.md5(filename.encode("utf-8")).hexdigest()
    return (
        f"https://upload.wikimedia.org/wikipedia/commons/thumb/"
        f"{digest[0]}/{digest[:2]}/{filename}/{width}px-{filename}.png"
    )


def _commons_svg_url(filename: str) -> str:
    digest = hashlib.md5(filename.encode("utf-8")).hexdigest()
    return f"https://upload.wikimedia.org/wikipedia/commons/{digest[0]}/{digest[:2]}/{filename}"


def catalog_path(key: str, catalog_dir: Path | None = None) -> Path:
    catalog_dir = catalog_dir or CATALOG_DIR
    for suffix in (".svg", ".png"):
        path = catalog_dir / f"{key}{suffix}"
        if path.exists() and path.stat().st_size > 200:
            return path
    raise FileNotFoundError(
        f"No Commons artwork for {key} in {catalog_dir}. "
        "Run `python -m roadsignai.cli download signs`."
    )


def missing_keys(taxonomy: Taxonomy | None = None, catalog_dir: Path | None = None) -> list[str]:
    taxonomy = taxonomy or load_taxonomy()
    catalog_dir = catalog_dir or CATALOG_DIR
    missing: list[str] = []
    for sign in taxonomy.classes:
        try:
            catalog_path(sign.key, catalog_dir)
        except FileNotFoundError:
            missing.append(sign.key)
    return missing


def download_catalog(
    taxonomy: Taxonomy | None = None,
    catalog_dir: Path | None = None,
    pause_s: float = 8.0,
) -> list[Path]:
    """Download one Commons file per class. Prefer SVG; fall back to a PNG thumbnail."""
    taxonomy = taxonomy or load_taxonomy()
    catalog_dir = catalog_dir or CATALOG_DIR
    catalog_dir.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", _USER_AGENT)]
    written: list[Path] = []
    failed: list[str] = []
    for sign in taxonomy.classes:
        dest_svg = catalog_dir / f"{sign.key}.svg"
        dest_png = catalog_dir / f"{sign.key}.png"
        if dest_svg.exists() and dest_svg.stat().st_size > 200:
            written.append(dest_svg)
            continue
        if dest_png.exists() and dest_png.stat().st_size > 200:
            written.append(dest_png)
            continue
        filename = COMMONS_FILES[sign.key]
        got = False
        for url, dest in ((_commons_svg_url(filename), dest_svg), (_commons_thumb_url(filename), dest_png)):
            try:
                with opener.open(url, timeout=40) as resp:
                    data = resp.read()
            except Exception as exc:
                print(f"[signs] {sign.key} {exc}")
                time.sleep(pause_s)
                continue
            if dest.suffix == ".svg" and (data.lstrip().startswith(b"<?xml") or data.lstrip().startswith(b"<svg")):
                dest.write_bytes(data)
                written.append(dest)
                print(f"[signs] {sign.key} svg {len(data)}")
                got = True
                break
            if dest.suffix == ".png" and data.startswith(b"\x89PNG"):
                dest.write_bytes(data)
                written.append(dest)
                print(f"[signs] {sign.key} png {len(data)}")
                got = True
                break
            time.sleep(pause_s)
        if not got:
            failed.append(sign.key)
        time.sleep(pause_s)
    if failed:
        raise FileNotFoundError(f"Commons download incomplete: {failed}")
    return written


def _sanitize_svg(data: bytes) -> bytes:
    text = data.decode("utf-8", errors="replace")
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        start = text.find("<svg")
        if start == -1:
            start = text.find("<SVG")
        if start >= 0:
            text = text[start:]
    return text.encode("utf-8")


def rasterize_svg(svg: str | bytes, size: int) -> np.ndarray:
    import cairosvg

    payload = svg.encode("utf-8") if isinstance(svg, str) else svg
    payload = _sanitize_svg(payload)
    png = cairosvg.svg2png(bytestring=payload, output_width=size, output_height=size)
    arr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise RuntimeError("SVG rasterization produced an empty image")
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGRA)
    elif arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2BGRA)
    return arr


def _png_to_bgra(path: Path, size: int) -> np.ndarray:
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise RuntimeError(f"Failed to read {path}")
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGRA)
    elif arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2BGRA)
    return cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA)


def render_sign(sign: SignClass, size: int, catalog_dir: Path | None = None) -> np.ndarray:
    catalog_dir = catalog_dir or CATALOG_DIR
    svg_path = catalog_dir / f"{sign.key}.svg"
    png_path = catalog_dir / f"{sign.key}.png"
    if svg_path.exists() and svg_path.stat().st_size > 200:
        try:
            return rasterize_svg(svg_path.read_bytes(), size)
        except Exception:
            pass
    if png_path.exists() and png_path.stat().st_size > 200:
        return _png_to_bgra(png_path, size)
    raise FileNotFoundError(
        f"No rasterizable Commons artwork for {sign.key} in {catalog_dir}."
    )
