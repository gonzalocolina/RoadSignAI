"""Official Spanish sign artwork (real SVGs from Wikimedia Commons).

Each class can have several variants because Spanish roads carry more than one
design of the same sign at once (e.g. the 1992 and 2023 Stop, the white and the
yellow works sign, curved and straight mandatory arrows). Files live in
data/signs/catalog/{key}.svg (first variant) and {key}.v2.svg, {key}.v3.svg ...
Nothing is drawn here and there is no PNG fallback.
"""

from __future__ import annotations

import hashlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.taxonomy import SignClass, Taxonomy, load_taxonomy

CATALOG_DIR = REPO_ROOT / "data" / "signs" / "catalog"

# Wikimedia Commons filenames (spaces stored as underscores), Spanish catalogue only.
COMMONS_FILES: dict[str, tuple[str, ...]] = {
    "R-301_20": ("Spain_traffic_signal_r301-20.svg",),
    "R-301_30": ("Spain_traffic_signal_r301-30.svg",),
    "R-301_50": ("Spain_traffic_signal_r301-50.svg",),
    "R-301_60": ("Spain_traffic_signal_r301-60.svg",),
    "R-301_70": ("Spain_traffic_signal_r301-70.svg",),
    "R-301_80": ("Spain_traffic_signal_r301-80.svg",),
    "R-301_90": ("Spain_traffic_signal_r301-90.svg",),
    "R-301_40": ("Spain_traffic_signal_r301-40.svg",),
    "R-501_80": ("Spain_traffic_signal_R-501_(80).svg",),
    "R-301_100": ("Spain_traffic_signal_r301-100.svg",),
    "R-301_120": ("Spain_traffic_signal_r301-120.svg",),
    "R-305": ("Spain_traffic_signal_r305.svg",),
    "R-306": ("Spain_traffic_signal_r306.svg",),
    "P-1": ("Spain_traffic_signal_p1.svg",),
    "R-3": ("Spain_traffic_signal_r3.svg",),
    "R-1": ("Spain_traffic_signal_r1.svg",),
    "R-2": ("Spain_traffic_signal_r2,_2023_set.svg", "Spain_traffic_signal_r2_1992.svg"),
    "R-100": ("Spain_traffic_signal_r100.svg",),
    "R-101": ("Spain_traffic_signal_r101.svg",),
    "P-50": ("Spain_traffic_sign_p50.svg",),
    "P-13b": ("Spain_traffic_signal_p13b.svg",),
    "P-13a": ("Spain_traffic_signal_p13a.svg",),
    # GTSDB only has the double curve that starts to the left: P-14b, not P-14a.
    "P-14b": ("Spain_traffic_signal_p14b.svg",),
    "P-15": ("Spain_traffic_signal_p15.svg",),
    "P-19": ("Spain_traffic_signal_p19.svg",),
    # GTSDB narrowing is on the right side only: P-17a.
    "P-17a": ("Spain_traffic_signal_p17a.svg",),
    # White (permanent) and yellow (temporary works) versions are both on Spanish roads.
    "P-18": ("Spain_traffic_signal_p18.svg", "Spain_traffic_signal_P-18_(2023).svg"),
    "P-3": ("Spain_traffic_signal_p3.svg",),
    "P-20a": ("Spain_traffic_signal_P-20a.svg",),
    "P-21a": ("Spain_traffic_signal_p21-a,_2023_set.svg", "Spain_traffic_signal_p21.svg"),
    "P-22b": ("Spain_traffic_signal_P-22b_(2023).svg", "Spain_traffic_signal_p22.svg"),
    "R-500": ("Spain_traffic_signal_r500.svg",),
    # Straight (R-400a/b) and curved (R-400d/e) arrows mean the same obligation.
    "R-400_right": ("Spain_traffic_signal_r400a.svg", "Spain_traffic_signal_r400d.svg"),
    "R-400_left": ("Spain_traffic_signal_r400b.svg", "Spain_traffic_signal_r400e.svg"),
    "R-400_ahead": ("Spain_traffic_signal_r400c.svg",),
    "R-401": ("Spain_traffic_signal_r401a.svg",),
    "R-402": ("Spain_traffic_signal_r402.svg",),
    "R-502": ("Spain_traffic_signal_r502.svg", "Spain_traffic_signal_R-502_(1985).svg"),
    "S-13": ("Spain_traffic_signal_s13.svg",),
    "R-303": ("Spain_traffic_signal_r303.svg",),
    "P-4": ("Spain_traffic_signal_p4.svg",),
}

_USER_AGENT = "RoadSignAI/1.0 (+https://github.com/gonzalocolina/RoadSignAI) dataset builder"


def _commons_svg_url(filename: str) -> str:
    digest = hashlib.md5(filename.encode("utf-8")).hexdigest()
    return f"https://upload.wikimedia.org/wikipedia/commons/{digest[0]}/{digest[:2]}/{urllib.parse.quote(filename)}"


def variant_name(key: str, index: int) -> str:
    return f"{key}.svg" if index == 0 else f"{key}.v{index + 1}.svg"


def catalog_paths(key: str, catalog_dir: Path | None = None) -> list[Path]:
    """All local SVG variants of a class, first variant first."""
    catalog_dir = catalog_dir or CATALOG_DIR
    paths: list[Path] = []
    first = catalog_dir / variant_name(key, 0)
    if first.exists() and first.stat().st_size > 64:
        paths.append(first)
    extra = sorted(
        catalog_dir.glob(f"{glob_escape(key)}.v*.svg"),
        key=lambda p: int(p.name[len(key) + 2 : -4]) if p.name[len(key) + 2 : -4].isdigit() else 99,
    )
    paths.extend(p for p in extra if p.stat().st_size > 64)
    return paths


def glob_escape(text: str) -> str:
    return re.sub(r"([\[\]*?])", r"[\1]", text)


def catalog_path(key: str, catalog_dir: Path | None = None) -> Path:
    paths = catalog_paths(key, catalog_dir)
    if not paths:
        raise FileNotFoundError(
            f"No Commons SVG for {key} in {catalog_dir or CATALOG_DIR}. "
            "Run `python -m roadsignai.cli download signs`."
        )
    return paths[0]


def missing_keys(taxonomy: Taxonomy | None = None, catalog_dir: Path | None = None) -> list[str]:
    taxonomy = taxonomy or load_taxonomy()
    return [sign.key for sign in taxonomy.classes if not catalog_paths(sign.key, catalog_dir)]


def _fetch(opener: urllib.request.OpenerDirector, url: str, retries: int = 6, base_pause: float = 10.0) -> bytes:
    """GET with exponential backoff: Commons answers 429 or an HTML page when rate limited."""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with opener.open(url, timeout=60) as resp:
                data = resp.read()
            if _looks_like_svg(data):
                return data
            last = RuntimeError(f"not an SVG ({data[:60]!r})")
            wait = base_pause * (2**attempt)
        except urllib.error.HTTPError as exc:
            last = exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            wait = float(retry_after) if retry_after and retry_after.isdigit() else base_pause * (2**attempt)
            if exc.code == 404:
                break
        except Exception as exc:  # network hiccup
            last = exc
            wait = base_pause * (2**attempt)
        time.sleep(wait)
    raise RuntimeError(f"download failed for {url}: {last}")


def _looks_like_svg(data: bytes) -> bool:
    head = data[:4000].lower()
    return b"<svg" in head and b"<html" not in head


def download_catalog(
    taxonomy: Taxonomy | None = None,
    catalog_dir: Path | None = None,
    pause_s: float = 4.0,
    retries: int = 3,
) -> list[Path]:
    """Download every SVG variant listed in COMMONS_FILES that is not on disk yet.

    upload.wikimedia.org answers 429 to bursts of original-file requests: keep
    `pause_s` generous and rerun later if some files fail. Already present files
    are skipped, so reruns only fetch what is missing.
    """
    taxonomy = taxonomy or load_taxonomy()
    catalog_dir = catalog_dir or CATALOG_DIR
    catalog_dir.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", _USER_AGENT)]
    written: list[Path] = []
    failed: list[str] = []
    for sign in taxonomy.classes:
        for index, filename in enumerate(COMMONS_FILES[sign.key]):
            dest = catalog_dir / variant_name(sign.key, index)
            if dest.exists() and dest.stat().st_size > 64:
                written.append(dest)
                continue
            try:
                data = _fetch(opener, _commons_svg_url(filename), retries=retries)
                rasterize_svg(data, 32)  # must render, or it is useless for synthesis
            except Exception as exc:
                print(f"[signs] {sign.key} {filename}: {exc}")
                failed.append(f"{sign.key}:{filename}")
                continue
            dest.write_bytes(data)
            written.append(dest)
            print(f"[signs] {dest.name} <- {filename} ({len(data)} B)")
            time.sleep(pause_s)
    if failed:
        raise FileNotFoundError(f"Commons download incomplete: {failed}")
    return written


_ENTITY_RE = re.compile(r"<!ENTITY\s+([A-Za-z_][\w.-]*)\s+(\"[^\"]*\"|'[^']*')\s*>")


def _sanitize_svg(data: bytes) -> bytes:
    """Drop the DOCTYPE (cairosvg forbids entities) after inlining its internal entities."""
    text = data.decode("utf-8", errors="replace")
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        entities = {name: value[1:-1] for name, value in _ENTITY_RE.findall(text)}
        start = text.find("<svg")
        if start == -1:
            start = text.find("<SVG")
        if start >= 0:
            text = text[start:]
        for name, value in entities.items():
            text = text.replace(f"&{name};", value)
    return text.encode("utf-8")


def rasterize_svg(svg: str | bytes, size: int) -> np.ndarray:
    """Render so the longer side is `size`, keeping the sign's own aspect ratio."""
    import cairosvg

    payload = svg.encode("utf-8") if isinstance(svg, str) else svg
    payload = _sanitize_svg(payload)
    png = cairosvg.svg2png(bytestring=payload, output_width=size)
    arr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is not None and arr.shape[0] > size:
        png = cairosvg.svg2png(bytestring=payload, output_height=size)
        arr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise RuntimeError("SVG rasterization produced an empty image")
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGRA)
    elif arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2BGRA)
    return arr


def n_variants(sign: SignClass, catalog_dir: Path | None = None) -> int:
    return len(catalog_paths(sign.key, catalog_dir))


def render_sign(
    sign: SignClass,
    size: int,
    catalog_dir: Path | None = None,
    variant: int = 0,
) -> np.ndarray:
    """BGRA render of one SVG variant; the longer side is `size` px."""
    paths = catalog_paths(sign.key, catalog_dir)
    if not paths:
        raise FileNotFoundError(f"No Commons SVG for {sign.key} in {catalog_dir or CATALOG_DIR}.")
    return rasterize_svg(paths[variant % len(paths)].read_bytes(), size)
