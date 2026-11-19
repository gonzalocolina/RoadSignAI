"""Apply a review export (from outputs/review/uah_test_review.html) to configs/data/uah_labels.json.

    python scripts/apply_uah_review.py outputs/review/uah_test_review.merged.json

Labels: "class" changes the key (an "other:<CODE>" key moves the box to erase),
"box" replaces the box when a new one was drawn, "nosign" drops it, "erase" moves
it to erase. Erase zones: "label" with a taxonomy key becomes a label, "drop"
removes the zone. Missing signs become labels (taxonomy key) or erase zones
(other / unknown). Signs read outside the taxonomy are counted in "other_codes".
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from roadsignai.data.uah import LABELS_PATH, load_labels
from roadsignai.taxonomy import load_taxonomy


def apply(review: dict, labels: dict, keys: set[str]) -> dict:
    stats: Counter[str] = Counter()
    other: Counter[str] = Counter()
    pending: list[str] = []
    for name, rec in review["images"].items():
        entry = labels["images"][name]
        new_labels, new_erase = [], []
        for i, (key, *box) in enumerate(entry["labels"]):
            v = rec.get("labels", {}).get(str(i), {"status": "ok"})
            status = v.get("status", "ok")
            if status == "class" and v.get("key") in keys:
                new_labels.append([v["key"], *box]); stats["label class changed"] += 1
            elif status == "class" and str(v.get("key", "")).startswith("other:"):
                new_erase.append(box); other[v["key"][6:] or "?"] += 1; stats["label -> erase (outside taxonomy)"] += 1
            elif status == "box" and v.get("box"):
                new_labels.append([key, *map(int, v["box"])]); stats["label box redrawn"] += 1
            elif status in ("nosign",):
                stats["label dropped"] += 1
            elif status == "erase":
                new_erase.append(box); stats["label -> erase"] += 1
            else:
                if status != "ok":
                    pending.append(f"{name} L{i} {key}: {status} {v.get('key', '')} (no change applied)")
                new_labels.append([key, *box])
        for i, box in enumerate(entry["erase"]):
            v = rec.get("erase", {}).get(str(i), {"status": "ok"})
            status, key = v.get("status", "ok"), str(v.get("key", ""))
            if status == "label" and key in keys:
                new_labels.append([key, *box]); stats["erase -> label"] += 1
            elif status == "drop":
                stats["erase dropped"] += 1
            else:
                if key.startswith("other:"):
                    other[key[6:] or "?"] += 1
                new_erase.append(box)
        for m in rec.get("missing", []):
            key, box = str(m.get("key", "?")), [int(v) for v in m["box"]]
            if key in keys:
                new_labels.append([key, *box]); stats["missing -> label"] += 1
            else:
                if key.startswith("other:"):
                    other[key[6:] or "?"] += 1
                new_erase.append(box); stats["missing -> erase"] += 1
        entry["labels"], entry["erase"] = new_labels, new_erase
    return {"changes": dict(stats), "other_codes": dict(other.most_common()), "pending": pending}


def dumps_labels(labels: dict) -> str:
    """Same layout as the file in the repo: header on one line, one image per line."""
    compact = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":"))  # noqa: E731
    head = {k: v for k, v in labels.items() if k != "images"}
    rows = [f"{compact(name)}:{compact(entry)}" for name, entry in labels["images"].items()]
    return compact(head)[:-1] + ',\n"images":{' + ",\n".join(rows) + "}}\n"


def main(path: str) -> None:
    review = json.loads(Path(path).read_text(encoding="utf-8"))
    labels = load_labels()
    keys = {c.key for c in load_taxonomy().classes}
    report = apply(review, labels, keys)
    LABELS_PATH.write_text(dumps_labels(labels), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
