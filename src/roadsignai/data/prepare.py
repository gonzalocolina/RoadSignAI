from __future__ import annotations

from pathlib import Path

from roadsignai.data.gtsdb import convert_gtsdb
from roadsignai.data.gtsrb import convert_gtsrb


def prepare_all(include_classifier: bool = True) -> None:
    convert_gtsdb(generic=False)
    convert_gtsdb(generic=True)
    if include_classifier:
        try:
            convert_gtsrb()
        except FileNotFoundError as exc:
            print(f"[prepare] classifier skipped: {exc}")


def main() -> int:
    prepare_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
