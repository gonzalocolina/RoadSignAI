from __future__ import annotations

import json
from pathlib import Path

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json


def collect() -> dict:
    metrics_dir = REPO_ROOT / "outputs" / "metrics"
    rows = []
    if metrics_dir.exists():
        for path in sorted(metrics_dir.glob("*.json")):
            with path.open(encoding="utf-8") as handle:
                rows.append({"file": path.name, **json.load(handle)})
    table = {"n_files": len(rows), "results": rows}
    dump_json(REPO_ROOT / "outputs" / "metrics" / "comparison.json", table)
    md_lines = ["# Comparación de experimentos", ""]
    md_lines.append("| archivo | mAP50 | mAP50-95 | FPS | latencia (ms) | VRAM (MB) |")
    md_lines.append("|---|---:|---:|---:|---:|---:|")
    for row in rows:
        md_lines.append(
            "| {file} | {mAP50} | {map95} | {fps} | {lat} | {vram} |".format(
                file=row.get("file", ""),
                mAP50=row.get("mAP50", row.get("val_acc", "")),
                map95=row.get("mAP50-95", ""),
                fps=row.get("fps", ""),
                lat=row.get("latency_ms", ""),
                vram=row.get("vram_mb", ""),
            )
        )
    (REPO_ROOT / "outputs" / "metrics" / "comparison.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    return table


if __name__ == "__main__":
    print(json.dumps(collect(), indent=2, ensure_ascii=False))
