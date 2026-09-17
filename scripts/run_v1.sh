#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
PY="${ROOT}/.venv/bin/python"

echo "== download =="
"$PY" -m roadsignai.cli download gtsdb gtsrb

echo "== prepare =="
"$PY" -m roadsignai.cli prepare

echo "== experiments =="
for exp in yolo11n_mc_640 yolo11s_mc_640 yolo26n_mc_640 yolo11n_generic_640 classifier_mnv3 yolo11n_mc_960; do
  echo "== train ${exp} =="
  "$PY" -m roadsignai.cli train --exp "$exp"
done

BEST="${ROOT}/runs/detect/yolo11n_mc_640/weights/best.pt"
if [[ -f "$BEST" ]]; then
  echo "== eval / export / bench =="
  "$PY" -m roadsignai.cli eval --weights "$BEST" --split test
  "$PY" -m roadsignai.cli bench --weights "$BEST" --imgsz 640 --fp16
  "$PY" -m roadsignai.cli export --weights "$BEST" --imgsz 640
  "$PY" -m roadsignai.cli make-demo
  DEMO="${ROOT}/outputs/videos/gtsdb_test_sequence.mp4"
  if [[ -f "$DEMO" ]]; then
    "$PY" -m roadsignai.cli infer-video --source "$DEMO" --weights "$BEST" --imgsz 640
  fi
fi
