#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/.venv/bin/python"
export PYTHONUNBUFFERED=1

BEST="${1:-${ROOT}/runs/detect/yolo11n_mc_640/weights/best.pt}"
if [[ ! -f "$BEST" ]]; then
  echo "missing weights: $BEST" >&2
  exit 1
fi

"$PY" -m roadsignai.cli eval --weights "$BEST" --split test
"$PY" -m roadsignai.cli bench --weights "$BEST" --imgsz 640
"$PY" -m roadsignai.cli bench --weights "$BEST" --imgsz 640 --fp16
"$PY" -m roadsignai.cli export --weights "$BEST" --imgsz 640
"$PY" -m roadsignai.cli make-demo
"$PY" -m roadsignai.cli infer-video \
  --source "${ROOT}/outputs/videos/gtsdb_test_sequence.mp4" \
  --weights "$BEST" --imgsz 640
"$PY" scripts/collect_results.py
