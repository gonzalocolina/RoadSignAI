from __future__ import annotations

import argparse
from pathlib import Path

from roadsignai import REPO_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="roadsignai", description="Spanish traffic-sign detection toolkit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download", help="Download datasets")
    dl.add_argument("targets", nargs="*", default=["gtsdb", "gtsrb"])

    prep = sub.add_parser("prepare", help="Convert datasets to YOLO / classifier folders")
    prep.add_argument("--dfg", action="store_true", help="Also convert DFG (CC BY-NC-SA) after `download dfg`")

    mine = sub.add_parser("mine-videos", help="Pseudo-label dashcam videos into a YOLO split")
    mine.add_argument("--source", action="append", default=None, help="Video path; repeatable. Default: the dashcams already used")
    mine.add_argument("--weights", default=None)
    mine.add_argument("--classifier", default=None)
    mine.add_argument("--imgsz", type=int, default=640)
    mine.add_argument("--conf", type=float, default=0.35)
    mine.add_argument("--max-frames", type=int, default=None)

    syn = sub.add_parser("synthesize", help="Paste DGT SVGs onto backgrounds")
    syn.add_argument(
        "--target-per-class",
        type=int,
        default=60,
        help="Top every class up to this many instances (real GTSDB + synthetic)",
    )
    syn.add_argument("--min-per-class", type=int, default=10)
    syn.add_argument("--n-per-class", type=int, default=None, help="Flat count per class (overrides the top-up)")
    syn.add_argument("--backgrounds", default=None)

    aug = sub.add_parser("augment-data", help="Mine videos, synthesize SVG signs, write the merged data yaml")
    aug.add_argument("--source", action="append", default=None)
    aug.add_argument("--weights", default=None)
    aug.add_argument("--classifier", default=None)
    aug.add_argument("--imgsz", type=int, default=640)
    aug.add_argument("--conf", type=float, default=0.35)
    aug.add_argument("--n-per-class", type=int, default=None)
    aug.add_argument("--max-frames", type=int, default=None)
    aug.add_argument("--skip-mine", action="store_true")

    hard = sub.add_parser(
        "label-hard-cases",
        help="Label dashcam failures (distant / R-301 90) without copying detector classes",
    )
    hard.add_argument("--source", default=None)
    hard.add_argument("--stride", type=int, default=5)

    fr = sub.add_parser("extract-frames", help="Sample frames of a Spanish dashcam video for hand labelling")
    fr.add_argument("--source", required=True)
    fr.add_argument("--split", choices=["train", "test"], default="test", help="Whole video goes to one split")
    fr.add_argument("--every", type=float, default=1.0, help="Seconds between frames")
    fr.add_argument("--prelabel", default=None, help="Detector weights for *.prelabel.txt boxes to correct")

    tr = sub.add_parser("train", help="Train a configured experiment")
    tr.add_argument("--exp", required=True, help="Experiment yaml name or path")
    tr.add_argument(
        "--folds",
        default=None,
        help="Block cross-validation on GTSDB 0-599: 'all' or e.g. '0,5'. Writes <exp>_cv.json",
    )

    tune = sub.add_parser("tune-gpu", help="One MIOpen NORMAL-find pass so later ROCm runs are faster")
    tune.add_argument("--exp", default=None, help="Experiment yaml name or path (training tuning)")
    tune.add_argument("--weights", default=None, help="Detector weights for inference MIOpen tuning")
    tune.add_argument("--imgsz", type=int, default=1280, help="Inference width to tune (with --weights)")
    tune.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)

    ev = sub.add_parser("eval", help="Evaluate a detector checkpoint")
    ev.add_argument("--weights", required=True)
    ev.add_argument("--split", default="test")
    ev.add_argument("--data", default=None)
    ev.add_argument("--classifier", default=None, help="If set, run two-stage eval")
    ev.add_argument("--speed-reader", default=None, help="Re-read the number of R-301 detections with this reader")
    ev.add_argument("--imgsz", type=int, default=640)
    ev.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="Also report a 95%% CI for mAP from N image resamples (e.g. 1000)",
    )

    inf = sub.add_parser("infer-video", help="Run video inference with tracking")
    inf.add_argument("--source", required=True)
    inf.add_argument("--weights", required=True)
    inf.add_argument("--output", default=None)
    inf.add_argument("--imgsz", type=int, default=960, help="Inference size; 960 keeps distant signs")
    inf.add_argument("--classifier", default=None)
    inf.add_argument("--speed-reader", default=None, help="Re-read the number of R-301 detections")
    inf.add_argument("--max-frames", type=int, default=None)
    inf.add_argument(
        "--conf",
        type=float,
        default=0.20,
        help="Detector confidence. Flickers are dropped by the temporal gate, not by this floor",
    )
    inf.add_argument("--tracker", default=None, help="Tracker yaml; default is fast BoT-SORT (no GMC/ReID)")
    inf.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use FP16 on GPU (default: auto-enabled on ROCm and NVIDIA Ampere+)",
    )
    inf.add_argument(
        "--detect-stride",
        type=int,
        default=1,
        help="Run detector every N frames and propagate tracks in between (default: 1 = every frame)",
    )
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

        prepare_all(include_dfg=args.dfg)
        if args.dfg:
            from roadsignai.data.synthetic import write_augmented_yaml

            write_augmented_yaml(include_dfg=True)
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
            target_per_class=args.target_per_class,
            min_per_class=args.min_per_class,
        )
        write_augmented_yaml()
        if (REPO_ROOT / "data" / "processed" / "dfg_dgt" / "images" / "train").exists():
            write_augmented_yaml(include_dfg=True)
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
    if args.cmd == "extract-frames":
        from roadsignai.data.spain_frames import extract_frames

        print(
            extract_frames(
                Path(args.source),
                split=args.split,
                every_s=args.every,
                prelabel_weights=Path(args.prelabel) if args.prelabel else None,
            )
        )
        return 0
    if args.cmd == "train":
        exp = _exp_path(args.exp)
        from roadsignai.io import load_yaml

        cfg = load_yaml(exp)
        if cfg.get("task") == "classify":
            from roadsignai.training.classify import train_classifier

            print(train_classifier(exp))
        elif cfg.get("task") == "speed_reader":
            from roadsignai.training.speed import train_speed_reader

            print(train_speed_reader(exp))
        elif args.folds:
            from roadsignai.training.detect import train_detect_cv

            print(train_detect_cv(exp, args.folds))
        else:
            from roadsignai.training.detect import train_detect

            print(train_detect(exp))
        return 0
    if args.cmd == "tune-gpu":
        if args.weights:
            from roadsignai.rocm import tune_miopen_infer

            print(tune_miopen_infer(Path(args.weights), imgsz=args.imgsz, fp16=args.fp16))
        elif args.exp:
            from roadsignai.rocm import tune_miopen

            print(tune_miopen(_exp_path(args.exp)))
        else:
            raise SystemExit("tune-gpu requires either --exp <experiment> or --weights <checkpoint>")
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

        reader = Path(args.speed_reader) if args.speed_reader else None
        print(eval_detect(weights, data_yaml=data, split=args.split, imgsz=args.imgsz, speed_reader=reader))
        if args.bootstrap:
            from roadsignai.eval.bootstrap import bootstrap_eval

            boot = bootstrap_eval(
                weights, data_yaml=data, split=args.split, imgsz=args.imgsz, n_boot=args.bootstrap, speed_reader=reader
            )
            print({k: boot[k] for k in ("mAP50", "mAP50_ci95", "mAP50-95", "mAP50-95_ci95")})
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
            fp16=args.fp16,
            min_hits=args.min_hits,
            max_age=args.max_age,
            min_track_seconds=args.min_track_seconds,
            min_visibility_ratio=args.min_visibility,
            speed_reader=Path(args.speed_reader) if args.speed_reader else None,
            detect_stride=args.detect_stride,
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
