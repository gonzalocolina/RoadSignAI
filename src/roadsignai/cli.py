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

    mine = sub.add_parser("mine-videos", help="Pseudo-label dashcam videos into a YOLO split")
    mine.add_argument("--source", action="append", default=None, help="Video path; repeatable. Default: the dashcams already used")
    mine.add_argument("--weights", default=None)
    mine.add_argument("--classifier", default=None)
    mine.add_argument("--imgsz", type=int, default=640)
    mine.add_argument("--conf", type=float, default=0.35)
    mine.add_argument("--max-frames", type=int, default=None)

    syn = sub.add_parser("synthesize", help="Paste DGT SVGs onto backgrounds")
    syn.add_argument("--n-per-class", type=int, default=200)
    syn.add_argument("--backgrounds", default=None)

    aug = sub.add_parser("augment-data", help="Mine videos, synthesize SVG signs, write the merged data yaml")
    aug.add_argument("--source", action="append", default=None)
    aug.add_argument("--weights", default=None)
    aug.add_argument("--classifier", default=None)
    aug.add_argument("--imgsz", type=int, default=640)
    aug.add_argument("--conf", type=float, default=0.35)
    aug.add_argument("--n-per-class", type=int, default=200)
    aug.add_argument("--max-frames", type=int, default=None)
    aug.add_argument("--skip-mine", action="store_true")

    hard = sub.add_parser(
        "label-hard-cases",
        help="Label dashcam failures (distant / R-301 90) without copying detector classes",
    )
    hard.add_argument("--source", default=None)
    hard.add_argument("--stride", type=int, default=5)

    tr = sub.add_parser("train", help="Train a configured experiment")
    tr.add_argument("--exp", required=True, help="Experiment yaml name or path")

    tune = sub.add_parser("tune-gpu", help="One MIOpen NORMAL-find epoch so later ROCm runs train faster")
    tune.add_argument("--exp", required=True, help="Experiment yaml name or path")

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
    inf.add_argument("--imgsz", type=int, default=960, help="Inference size; 960 keeps distant signs")
    inf.add_argument("--classifier", default=None)
    inf.add_argument("--max-frames", type=int, default=None)
    inf.add_argument(
        "--conf",
        type=float,
        default=0.20,
        help="Detector confidence. Flickers are dropped by the temporal gate, not by this floor",
    )
    inf.add_argument("--tracker", default=None, help="Tracker yaml; default is BoT-SORT with ReID")
    inf.add_argument("--min-hits", type=int, default=None, help="If set, confirm after this many hits")
    inf.add_argument("--max-age", type=int, default=None, help="Frames to hold a track after a miss")
    inf.add_argument("--min-track-seconds", type=float, default=None, help="Time before a track is shown")
    inf.add_argument(
        "--min-visibility",
        type=float,
        default=None,
        help="Fraction of the track span that must be detected before it is shown",
    )

    img = sub.add_parser("infer-image", help="Run image inference")
    img.add_argument("--source", required=True)
    img.add_argument("--weights", required=True)
    img.add_argument("--output", default=None)
    img.add_argument("--imgsz", type=int, default=960)

    ex = sub.add_parser("export", help="Export ONNX")
    ex.add_argument("--weights", required=True)
    ex.add_argument("--imgsz", type=int, default=640)
    ex.add_argument("--half", action="store_true")

    sp = sub.add_parser("bench", help="Measure FPS / latency / VRAM on the current GPU")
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
    from roadsignai.rocm import configure

    for key, value in configure().items():  # before torch is imported
        print(f"[rocm] {key}={value}")
    if args.cmd == "download":
        from roadsignai.data.download import main as download_main

        return download_main(args.targets)
    if args.cmd == "prepare":
        from roadsignai.data.prepare import prepare_all

        prepare_all()
        return 0
    if args.cmd == "mine-videos":
        from roadsignai.data.mine_video import discover_sources, mine_sources

        sources = [Path(p) for p in args.source] if args.source else discover_sources()
        print(
            mine_sources(
                sources,
                weights=Path(args.weights) if args.weights else None,
                classifier_weights=Path(args.classifier) if args.classifier else None,
                imgsz=args.imgsz,
                conf=args.conf,
                max_frames=args.max_frames,
            )
        )
        return 0
    if args.cmd == "synthesize":
        from roadsignai.data.synthetic import synthesize_dataset, write_augmented_yaml

        synthesize_dataset(
            background_dir=Path(args.backgrounds) if args.backgrounds else None,
            n_per_class=args.n_per_class,
        )
        write_augmented_yaml()
        return 0
    if args.cmd == "augment-data":
        from roadsignai.data.mine_video import discover_sources, mine_sources
        from roadsignai.data.synthetic import synthesize_dataset, write_augmented_yaml

        if not args.skip_mine:
            sources = [Path(p) for p in args.source] if args.source else discover_sources()
            mine_sources(
                sources,
                weights=Path(args.weights) if args.weights else None,
                classifier_weights=Path(args.classifier) if args.classifier else None,
                imgsz=args.imgsz,
                conf=args.conf,
                max_frames=args.max_frames,
            )
        synthesize_dataset(n_per_class=args.n_per_class)
        print(write_augmented_yaml())
        return 0
    if args.cmd == "label-hard-cases":
        from roadsignai.data.hard_cases import relabel_video_mine_90, write_hard_cases
        from roadsignai.data.synthetic import synthesize_dataset, write_augmented_yaml

        relabel_video_mine_90()
        source = Path(args.source) if args.source else None
        print(write_hard_cases(source=source, stride=args.stride))
        synthesize_dataset(
            only_keys=["R-301_90"],
            wipe=False,
            size_bins=((16, 36), (28, 64), (64, 140), (140, 220)),
        )
        print(write_augmented_yaml())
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
    if args.cmd == "tune-gpu":
        from roadsignai.rocm import tune_miopen

        print(tune_miopen(_exp_path(args.exp)))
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
            conf=args.conf,
            tracker=args.tracker,
            classifier_weights=Path(args.classifier) if args.classifier else None,
            max_frames=args.max_frames,
            min_hits=args.min_hits,
            max_age=args.max_age,
            min_track_seconds=args.min_track_seconds,
            min_visibility_ratio=args.min_visibility,
        )
        return 0
    if args.cmd == "infer-image":
        from roadsignai.infer.video import infer_image

        infer_image(
            Path(args.source),
            Path(args.weights),
            output=Path(args.output) if args.output else None,
            imgsz=args.imgsz,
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
