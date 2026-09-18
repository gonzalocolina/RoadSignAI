from __future__ import annotations

import argparse
from pathlib import Path

from roadsignai import REPO_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="roadsignai", description="Spanish traffic-sign detection toolkit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download", help="Download datasets")
    dl.add_argument("targets", nargs="*", default=["gtsdb", "gtsrb"])

    sub.add_parser("prepare", help="Convert datasets to YOLO / classifier folders")

    tr = sub.add_parser("train", help="Train a configured experiment")
    tr.add_argument("--exp", required=True, help="Experiment yaml name or path")

    ev = sub.add_parser("eval", help="Evaluate a detector checkpoint")
    ev.add_argument("--weights", required=True)
    ev.add_argument("--split", default="test")
    ev.add_argument("--data", default=None)
    ev.add_argument("--classifier", default=None, help="If set, run two-stage eval")
    ev.add_argument("--imgsz", type=int, default=640)

    inf = sub.add_parser("infer-video", help="Run video inference with tracking")
    inf.add_argument("--source", required=True)
    inf.add_argument("--weights", required=True)
    inf.add_argument("--output", default=None)
    inf.add_argument("--imgsz", type=int, default=640)
    inf.add_argument("--classifier", default=None)
    inf.add_argument("--max-frames", type=int, default=None)

    img = sub.add_parser("infer-image", help="Run image inference")
    img.add_argument("--source", required=True)
    img.add_argument("--weights", required=True)
    img.add_argument("--output", default=None)

    ex = sub.add_parser("export", help="Export ONNX")
    ex.add_argument("--weights", required=True)
    ex.add_argument("--imgsz", type=int, default=640)
    ex.add_argument("--half", action="store_true")

    sp = sub.add_parser("bench", help="Measure FPS / latency / VRAM on GTX 1650")
    sp.add_argument("--weights", required=True)
    sp.add_argument("--imgsz", type=int, default=640)
    sp.add_argument("--fp16", action="store_true")
    sp.add_argument("--backend", default="pytorch")

    demo = sub.add_parser("make-demo", help="Stitch GTSDB test frames into a demo clip")
    demo.add_argument("--output", default=None)
    demo.add_argument("--fps", type=int, default=8)
    return parser


def _exp_path(name: str) -> Path:
    path = Path(name)
    if path.exists():
        return path
    candidate = REPO_ROOT / "configs" / "experiments" / name
    if candidate.exists():
        return candidate
    if not name.endswith(".yaml"):
        candidate = REPO_ROOT / "configs" / "experiments" / f"{name}.yaml"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "download":
        from roadsignai.data.download import main as download_main

        return download_main(args.targets)
    if args.cmd == "prepare":
        from roadsignai.data.prepare import prepare_all

        prepare_all()
        return 0
    if args.cmd == "train":
        exp = _exp_path(args.exp)
        from roadsignai.io import load_yaml

        cfg = load_yaml(exp)
        if cfg.get("task") == "classify":
            from roadsignai.training.classify import train_classifier

            print(train_classifier(exp))
        else:
            from roadsignai.training.detect import train_detect

            print(train_detect(exp))
        return 0
    if args.cmd == "eval":
        data = Path(args.data) if args.data else None
        if args.classifier:
            from roadsignai.eval.two_stage import eval_two_stage

            print(eval_two_stage(Path(args.weights), Path(args.classifier), split=args.split))
            return 0
        weights = Path(args.weights)
        if "classif" in weights.stem or weights.parent.name == "classifier_mnv3":
            from roadsignai.eval.classify import eval_classifier

            print(eval_classifier(weights, split=args.split))
            return 0
        from roadsignai.eval.detect import eval_detect

        print(eval_detect(weights, data_yaml=data, split=args.split, imgsz=args.imgsz))
        return 0
    if args.cmd == "infer-video":
        from roadsignai.infer.video import infer_video

        infer_video(
            Path(args.source),
            Path(args.weights),
            output=Path(args.output) if args.output else None,
            imgsz=args.imgsz,
            classifier_weights=Path(args.classifier) if args.classifier else None,
            max_frames=args.max_frames,
        )
        return 0
    if args.cmd == "infer-image":
        from roadsignai.infer.video import infer_image

        infer_image(
            Path(args.source),
            Path(args.weights),
            output=Path(args.output) if args.output else None,
        )
        return 0
    if args.cmd == "export":
        from roadsignai.export import export_onnx

        print(export_onnx(Path(args.weights), imgsz=args.imgsz, half=args.half))
        return 0
    if args.cmd == "bench":
        from roadsignai.eval.speed import measure_detector

        print(
            measure_detector(
                Path(args.weights),
                imgsz=args.imgsz,
                fp16=args.fp16,
                backend=args.backend,
            )
        )
        return 0
    if args.cmd == "make-demo":
        from roadsignai.infer.demo_clip import make_still_clip

        print(make_still_clip(Path(args.output) if args.output else None, fps=args.fps))
        return 0
    raise SystemExit(f"unknown command {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
