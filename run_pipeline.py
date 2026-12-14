"""Command-line entry point of LyTrackNet (README.md walks through every stage).

Each stage can run on its own on stored files, or all of them in a row with ``all``:

    python run_pipeline.py train    --data dataset/data.yaml
    python run_pipeline.py validate --data dataset/data.yaml --weights runs/train/weights/best.pt
    python run_pipeline.py detect   --source video.mp4 --seq tree_01
    python run_pipeline.py track    --dets runs/detect/dets/tree_01.txt --seq tree_01 --source video.mp4
    python run_pipeline.py count    --source video.mp4 --tracks runs/track/tracks/tree_01.txt --seq tree_01
    python run_pipeline.py evaluate --counts runs/count/counts.csv --reference reference.csv
    python run_pipeline.py all      --source video.mp4 --seq tree_01 --reference reference.csv

Any configuration key can be overridden with ``--set a.b=c``. The ablation settings
of the paper are ready-made files under ``configs/``:
``--config configs/tracker/metric_iou.yaml``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lytrack import formats  # noqa: E402
from lytrack.config import load_config  # noqa: E402

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_CONFIG = ROOT / "configs" / "lytracknet.yaml"


def iter_frames(source: str) -> Iterator[np.ndarray]:
    """Yield the BGR frames of a video file, or of a directory of images sorted by name."""
    path = Path(source)
    if path.is_dir():
        for file in sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
            yield cv2.imread(str(file), cv2.IMREAD_COLOR)
        return
    capture = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


def frame_rate(source: str) -> float:
    """Frame rate of a video file; directories of images are assumed to be 30 frames per second."""
    if Path(source).is_dir():
        return 30.0
    capture = cv2.VideoCapture(str(source))
    try:
        return float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    finally:
        capture.release()


def stage_detect(cfg, source: str, seq: str, out: Path) -> Path:
    """Run the detector on ``source`` and write ``<out>/dets/<seq>.txt``."""
    from lytrack import detector

    started = time.perf_counter()
    detector.run_inference(cfg, source, str(out / "dets"), seq)
    seconds = time.perf_counter() - started
    dets_file = out / "dets" / f"{seq}.txt"
    detections, meta = formats.read_detections(dets_file)
    boxes = sum(len(value) for value in detections.values())
    fps = meta.n_frames / seconds if seconds > 0 and meta.n_frames else 0.0
    print(f"[detect] {boxes} boxes on {meta.n_frames} frames of '{seq}'; {fps:.2f} FPS")
    return dets_file


def stage_track(cfg, dets_file: Path, out: Path, seq: str, source: Optional[str] = None):
    """Track one sequence from stored detections and write ``<out>/tracks/<seq>.txt``.

    ``source`` (video file or directory of frames) supplies the frames that camera motion
    compensation and the appearance features need; without it the two are skipped.
    """
    from lytrack import tracker

    detections, meta = formats.read_detections(dets_file)
    result = tracker.track_sequence(detections, meta, cfg, frames=iter_frames(source) if source else None)
    tracks_file = out / "tracks" / f"{seq}.txt"
    formats.write_tracks(tracks_file, result.tracks)
    fps = formats.fps(result.seconds)
    print(f"[track] {len(formats.unique_ids(result.tracks))} IDs, {result.tracks.shape[0]} boxes; {fps:.2f} FPS")
    return tracks_file, meta.n_frames


def stage_count(cfg, source: str, tracks_file: Path, out: Path, seq: str, n_frames: int = 0):
    """Count distinct IDs up to the automatic stop and append a row to ``<out>/counts.csv``."""
    from lytrack import counting

    if not n_frames:
        n_frames = sum(1 for _ in iter_frames(source))
    tracks = formats.read_tracks(tracks_file)
    started = time.perf_counter()
    result = counting.count_sequence(iter_frames(source), tracks, cfg)
    seconds = time.perf_counter() - started
    table = out / "counts.csv"
    rows = [row for row in formats.read_counts_table(table) if row["sequence"] != seq] if table.exists() else []
    stop = "" if result.stop_frame is None else result.stop_frame
    rows.append({"sequence": seq, "count": result.count, "n_frames": n_frames, "stop_frame": stop})
    formats.write_counts_table(table, rows)
    where = "ran to the last frame" if result.stop_frame is None else f"stopped at frame {result.stop_frame}"
    fps = n_frames / seconds if seconds > 0 else 0.0
    print(f"[count] '{seq}': {result.count} fruits; {where}; {fps:.2f} FPS")


def evaluate_pieces(cfg, counts_table=None, reference=None, predicted=None, baseline=None,
                    gt_dir=None, tracks_dir=None, sequences=None, detection=None) -> dict:
    """Compute the evaluation parts whose inputs are given (see README.md, section Evaluation)."""
    from lytrack import evaluation

    report: Dict[str, object] = {}
    samples = int(cfg.get_path("evaluation.bootstrap_samples", 100000))
    seed = int(cfg.get_path("evaluation.bootstrap_seed", 2026))
    if counts_table and reference:
        rows = formats.read_counts_table(counts_table)
        errors = evaluation.counting_errors({row["sequence"]: int(float(row["count"])) for row in rows}, formats.read_counts(reference))
        mean, low, high = evaluation.bootstrap_interval([row["ape"] for row in errors.values()], samples=samples, seed=seed)
        report["counting"] = {**evaluation.counting_summary(errors), "mape_mean": mean, "mape_low": low, "mape_high": high}
        report["per_tree"] = errors
    if predicted and baseline and reference:
        reference_counts = formats.read_counts(reference)
        errors_a = evaluation.counting_errors(formats.read_counts(predicted), reference_counts)
        errors_b = evaluation.counting_errors(formats.read_counts(baseline), reference_counts)
        report["paired"] = evaluation.paired_bootstrap(reference_counts, formats.read_counts(predicted), formats.read_counts(baseline), samples=samples, seed=seed)
        report["paired"]["wilcoxon"] = evaluation.wilcoxon_exact([errors_b[tree]["ape"] - errors_a[tree]["ape"] for tree in sorted(reference_counts)])
    if gt_dir and tracks_dir and sequences:
        report["tracking"] = evaluation.tracking_metrics(str(gt_dir), list(sequences), str(tracks_dir), cfg)
    if detection:
        report["detection"] = evaluation.detection_summary(json.loads(Path(detection).read_text(encoding="utf-8")))
    return report


def run_all(cfg, args, out: Path) -> dict:
    """detect -> track -> count, then evaluation with whatever ground truth was given."""
    started = time.perf_counter()
    dets_file = stage_detect(cfg, args.source, args.seq, out)
    tracks_file, n_frames = stage_track(cfg, dets_file, out, args.seq, source=args.source)
    if not n_frames:
        n_frames = sum(1 for _ in iter_frames(args.source))
    stage_count(cfg, args.source, tracks_file, out, args.seq, n_frames)
    print(f"[all] {n_frames / (time.perf_counter() - started):.2f} FPS end to end")
    return evaluate_pieces(cfg, counts_table=out / "counts.csv", reference=args.reference,
                           gt_dir=args.gt_dir, tracks_dir=out / "tracks", sequences=[args.seq])


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=str(DEFAULT_CONFIG), help="configuration YAML (default: configs/lytracknet.yaml)")
    common.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="override a configuration key, e.g. --set tracker.metric=iou")
    common.add_argument("--out", default=None, help="output directory (default: <output.root>/<stage>)")
    common.add_argument("--threads", type=int, default=4, help="torch CPU threads (default: 4)")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)

    train = stages.add_parser("train", parents=[common], help="fine-tune LyFocusDet")
    train.add_argument("--data", required=True, help="YOLO data.yaml of the dataset")
    validate = stages.add_parser("validate", parents=[common], help="precision, recall and mAP of a checkpoint")
    validate.add_argument("--data", required=True)
    validate.add_argument("--weights", required=True)
    detect = stages.add_parser("detect", parents=[common], help="detect fruits in a video or a directory of frames")
    detect.add_argument("--source", required=True)
    detect.add_argument("--seq", required=True, help="sequence name used for the output files")
    track = stages.add_parser("track", parents=[common], help="track one sequence from stored detections")
    track.add_argument("--dets", required=True, help="detection file <seq>.txt")
    track.add_argument("--seq", required=True)
    track.add_argument("--source", help="video file or directory of frames: camera motion compensation and "
                                        "the appearance features need them")
    count = stages.add_parser("count", parents=[common], help="count distinct IDs with automatic stopping")
    count.add_argument("--source", required=True, help="video file or directory of frames")
    count.add_argument("--tracks", required=True, help="track file of the sequence (MOT format)")
    count.add_argument("--seq", required=True)
    evaluate = stages.add_parser("evaluate", parents=[common], help="counting, tracking and detection metrics")
    evaluate.add_argument("--counts", help="counts.csv written by the count stage")
    evaluate.add_argument("--reference", help="tree,count file with the manual counts")
    evaluate.add_argument("--predicted", help="tree,count file of the method under test (paired comparison)")
    evaluate.add_argument("--baseline", help="tree,count file of the baseline (paired comparison)")
    evaluate.add_argument("--gt-dir", help="TrackEval layout <gt-dir>/<seq>/gt/gt.txt")
    evaluate.add_argument("--tracks-dir", help="directory with <seq>.txt track files")
    evaluate.add_argument("--seq", action="append", default=[], help="sequence to evaluate (repeatable)")
    evaluate.add_argument("--detection", help="validation.json written by the validate stage")
    everything = stages.add_parser("all", parents=[common], help="detect, track, count and evaluate in one go")
    everything.add_argument("--source", required=True, help="video file or directory of frames")
    everything.add_argument("--seq", required=True)
    everything.add_argument("--reference", help="tree,count file with the manual counts")
    everything.add_argument("--gt-dir", help="TrackEval layout with the ground-truth tracks of the sequence")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, overrides=args.overrides)
    import torch

    torch.set_num_threads(args.threads)
    out = Path(args.out) if args.out else Path(cfg.get_path("output.root", "runs")) / args.stage
    out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("train", "validate"):  # the detector writes its runs below output.root: keep them below --out too
        cfg["output"]["root"] = out.as_posix()

    if args.stage == "train":
        from lytrack import detector

        weights = detector.train(cfg, args.data)
        print(f"[train] best weights: {weights}")
        return 0

    if args.stage == "validate":
        from lytrack import detector

        result = detector.validate(cfg, args.data, args.weights)
        (out / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(evaluate_pieces(cfg, detection=out / "validation.json"), indent=2))
        return 0

    if args.stage == "detect":
        stage_detect(cfg, args.source, args.seq, out)
        return 0

    if args.stage == "track":
        stage_track(cfg, Path(args.dets), out, args.seq, source=args.source)
        return 0

    if args.stage == "count":
        stage_count(cfg, args.source, Path(args.tracks), out, args.seq)
        return 0

    if args.stage == "evaluate":
        report = evaluate_pieces(cfg, counts_table=args.counts, reference=args.reference, predicted=args.predicted,
                                 baseline=args.baseline, gt_dir=args.gt_dir, tracks_dir=args.tracks_dir,
                                 sequences=args.seq, detection=args.detection)
        (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    if args.stage == "all":
        report = run_all(cfg, args, out)
        (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if report:
            print(json.dumps(report, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
