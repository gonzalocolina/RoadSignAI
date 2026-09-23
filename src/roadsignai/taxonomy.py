from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from roadsignai import REPO_ROOT

TAXONOMY_PATH = REPO_ROOT / "configs" / "taxonomy.yaml"


@dataclass(frozen=True)
class SignClass:
    id: int
    key: str
    code: str
    panel: str | None
    name_es: str
    display: str
    family: str
    gtsdb: int | None = None


class Taxonomy:
    def __init__(self, path: Path | None = None) -> None:
        path = path or TAXONOMY_PATH
        with path.open(encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle)
        self.version: str = str(raw["version"])
        self.catalog: str = str(raw["catalog"])
        self.notes: str = str(raw.get("notes", "")).strip()
        self.classes: list[SignClass] = [SignClass(**item) for item in raw["classes"]]
        self.dropped_gtsdb: dict[int, str] = {
            int(k): str(v) for k, v in raw.get("dropped_gtsdb", {}).items()
        }
        self._by_id = {c.id: c for c in self.classes}
        self._by_key = {c.key: c for c in self.classes}
        self._gtsdb_to_id = {c.gtsdb: c.id for c in self.classes if c.gtsdb is not None}

    @property
    def names(self) -> list[str]:
        return [c.key for c in self.classes]

    @property
    def display_names(self) -> list[str]:
        return [c.display for c in self.classes]

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def by_id(self, class_id: int) -> SignClass:
        return self._by_id[class_id]

    def by_key(self, key: str) -> SignClass:
        return self._by_key[key]

    def map_gtsdb(self, gtsdb_id: int) -> int | None:
        return self._gtsdb_to_id.get(gtsdb_id)

    def ultralytics_names(self) -> dict[int, str]:
        return {c.id: c.key for c in self.classes}


def load_taxonomy(path: Path | None = None) -> Taxonomy:
    return Taxonomy(path)
