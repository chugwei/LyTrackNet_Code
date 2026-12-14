"""End-to-end self-check on the bundled synthetic data (CPU, about five minutes, downloads no weights).

    python scripts/run_smoke.py --out runs/smoke [--threads 4]

It trains LyFocusDet for one epoch from random weights, runs validate, detect and the chain
detect -> track -> count with that model, then track, count and evaluate on the three bundled
synthetic videos with the detections that ship with them, and finally loads every ablation
configuration under ``configs/`` and runs it. It prints one line per step and a table, and exits
with a non-zero code when a step fails.

The detector is trained for one epoch to exercise the training loop. The track, count and
evaluate steps run on the detections that ship with the example videos.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lytrack import formats  # noqa: E402
from lytrack.config import load_config  # noqa: E402

CONFIG = ROOT / "configs" / "lytracknet.yaml"
SYNTHETIC = ROOT / "examples" / "synthetic"
METRICS = ["iou", "diou", "ciou", "eiou", "siou", "giou", "gaussian"]
NOISE = ["cv", "fixed", "low_mid", "mid_high", "all"]
SEQUENCES = ["one_loop", "two_loops", "no_return"]


class SmokeFailure(Exception):
    """Raised inside ``record`` so that the table is still printed when a step fails."""


def config(*overrides: str):
    """The default configuration with appearance features off (no FastReID weights are downloaded)."""
    return load_config(CONFIG, overrides=["tracker.reid.enabled=false", "detector.device=cpu", *overrides])


_FRAMES: dict = {}


def frames_of(sequence: str) -> List[np.ndarray]:
    """The frames of a synthetic sequence, read once and kept in memory."""
    if sequence not in _FRAMES:
        directory = SYNTHETIC / "video" / sequence / "frames"
        files = sorted(directory.glob("*.png"))
        if not files:
            raise AssertionError(f"no frames in {directory}")
        _FRAMES[sequence] = [cv2.imread(str(file), cv2.IMREAD_COLOR) for file in files]
    return _FRAMES[sequence]


def synthetic_tracks(sequence: str, cfg=None):
    """Track the bundled noisy detections of a synthetic sequence, frames included (camera motion
    compensation needs them)."""
    from lytrack import tracker

    detections, meta = formats.read_detections(SYNTHETIC / "video" / sequence / "dets.txt")
    return tracker.track_sequence(detections, meta, cfg if cfg is not None else config(), frames=frames_of(sequence)).tracks


def signature(tracks: np.ndarray) -> bytes:
    """Fingerprint of a track array, used to tell whether two settings behave alike."""
    return np.round(np.asarray(tracks, dtype=float), decimals=2).tobytes()


def ensure_third_party() -> str:
    missing = [name for name in ("EMCAD", "EMO") if not (ROOT / "third_party" / name).is_dir()]
    if not missing:
        return "third_party/EMCAD and third_party/EMO are present"
    script = ROOT / "scripts" / "fetch_third_party.py"
    assert script.exists(), "scripts/fetch_third_party.py is missing"
    import subprocess

    subprocess.run([sys.executable, str(script)], cwd=str(ROOT), check=True)
    still = [name for name in ("EMCAD", "EMO") if not (ROOT / "third_party" / name).is_dir()]
    assert not still, f"scripts/fetch_third_party.py left {still} missing"
    return "fetched EMCAD and EMO with scripts/fetch_third_party.py"


def ensure_ultralytics_config(out: Path) -> str:
    """Keep the settings folder of ultralytics below ``out`` unless YOLO_CONFIG_DIR is already set."""
    if os.environ.get("YOLO_CONFIG_DIR"):
        return "YOLO_CONFIG_DIR is set, ultralytics keeps its settings there"
    target = out / "ultralytics_config"
    target.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(target)
    return f"ultralytics keeps its settings below {target.name}/"


def ensure_synthetic() -> str:
    marker = SYNTHETIC / "video" / "two_loops" / "dets.txt"
    if marker.exists():
        return "examples/synthetic is present"
    from lytrack.data.synthetic import make_synthetic

    make_synthetic(SYNTHETIC)
    assert marker.exists(), "make_synthetic did not write examples/synthetic/video/two_loops/dets.txt"
    return "generated examples/synthetic"


def step_train(out: Path) -> Path:
    from lytrack import detector

    cfg = config("detector.train.epochs=1", "detector.train.batch=4", "detector.imgsz=160", "detector.pretrained=False",
                 f"output.root={(out / 'train').as_posix()}")
    started = time.perf_counter()
    weights = detector.train(cfg, str(SYNTHETIC / "detect" / "data.yaml"))
    assert Path(weights).exists(), f"train() returned {weights}, which does not exist"
    print(f"    1 epoch at imgsz 160 in {time.perf_counter() - started:.0f} s", flush=True)
    return Path(weights)


def step_detect(out: Path, weights: Path) -> str:
    from lytrack import detector

    cfg = config("detector.imgsz=160", "detector.conf=0.25", f"detector.weights={weights.as_posix()}")
    frames_dir = SYNTHETIC / "video" / "one_loop" / "frames"
    started = time.perf_counter()
    detector.run_inference(cfg, str(frames_dir), str(out / "dets"), "one_loop")
    seconds = time.perf_counter() - started
    dets_file = out / "dets" / "one_loop.txt"
    assert dets_file.exists() and dets_file.with_suffix(".json").exists(), "run_inference wrote no detection or meta file"
    stored, meta = formats.read_detections(dets_file)
    frames = len(list(frames_dir.glob("*.png")))
    assert meta.n_frames == frames and meta.width == 320, f"run_inference reports {meta.n_frames} frames of {meta.width} px, expected {frames} frames of 320 px"
    boxes = sum(len(value) for value in stored.values())
    assert all((value[:, 4] >= 0.25).all() for value in stored.values()), "a box below the confidence threshold was written"
    note = "" if boxes else " (one training epoch)"
    return f"{boxes} boxes at confidence 0.25 on {frames} frames, {frames / max(seconds, 1e-6):.2f} FPS{note}"


def step_validate(out: Path, weights: Path) -> str:
    from lytrack import detector, evaluation

    result = detector.validate(config(f"detector.imgsz=160", f"output.root={(out / 'validate').as_posix()}"),
                               str(SYNTHETIC / "detect" / "data.yaml"), str(weights))
    summary = evaluation.detection_summary(result)
    assert result["conf"] == 0.25, "precision and recall must be taken at confidence 0.25 (Sec. IV-A3)"
    assert result["tp"] + result["fp"] > 0 or result["tp"] + result["fn"] > 0, "nothing was validated"
    return (f"P {summary['precision']:.1f}, R {summary['recall']:.1f} at confidence 0.25 ({result['tp']} TP, {result['fp']} FP, "
            f"{result['fn']} FN); mAP50 {summary['map50']:.1f}, mAP50-95 {summary['map5095']:.1f} over the whole curve; "
            f"{summary['speed_fps']:.1f} FPS (one training epoch)")

def step_track(out: Path) -> str:
    from lytrack import tracker

    detections, meta = formats.read_detections(SYNTHETIC / "video" / "one_loop" / "dets.txt")
    frames = frames_of("one_loop")
    # every similarity with the complete process-noise model, and every process-noise model with Gaussian IoU
    settings = [(metric, "all") for metric in METRICS] + [("gaussian", noise) for noise in NOISE if noise != "all"]
    fingerprints = {}
    started = time.perf_counter()
    for metric, noise in settings:
        result = tracker.track_sequence(detections, meta, config(f"tracker.metric={metric}", f"tracker.process_noise={noise}"),
                                        frames=frames)
        assert result.tracks.ndim == 2 and result.tracks.shape[1] == formats.TRACK_COLUMNS, f"bad track shape {result.tracks.shape}"
        assert result.tracks.shape[0] > 0, f"no tracks for metric={metric} process_noise={noise}"
        fingerprints[f"{metric}/{noise}"] = signature(result.tracks)
        formats.write_tracks(out / "tracks" / f"{metric}_{noise}.txt", result.tracks)
    distinct = len(set(fingerprints.values()))
    assert distinct > 1, f"the {len(settings)} metric and process-noise settings produced identical tracks"
    fps = len(settings) * meta.n_frames / max(time.perf_counter() - started, 1e-6)
    return f"{len(settings)} metric x process-noise settings, {distinct} distinct outputs, {fps:.0f} frames/s"


def step_count(out: Path) -> str:
    from lytrack import counting

    notes = []
    for sequence in SEQUENCES:
        tracks = synthetic_tracks(sequence)
        result = counting.count_sequence(frames_of(sequence), tracks, config())
        everything = len(formats.unique_ids(tracks))
        if sequence == "two_loops":
            assert result.stop_frame is not None and result.stop_frame < 300, f"two_loops did not stop at the end of the first circuit (stop_frame={result.stop_frame})"
        if sequence == "one_loop":
            assert result.stop_frame is not None and result.stop_frame >= 170, f"one_loop did not stop after returning to the start (stop_frame={result.stop_frame})"
        if sequence == "no_return":
            assert result.stop_frame is None, f"no_return must run to the last frame (stop_frame={result.stop_frame})"
        notes.append(f"{sequence} stop at {result.stop_frame} ({result.count}/{everything} IDs)")
    tracks = synthetic_tracks("two_loops")
    off = counting.count_sequence(frames_of("two_loops"), tracks, config("counting.auto_stop=false"))
    assert off.stop_frame is None, "counting.auto_stop=false must run to the last frame"
    assert off.count == len(formats.unique_ids(tracks)), "with stopping off every ID must be counted"
    notes.append(f"stopping off: {off.count} IDs to the last frame")
    return "; ".join(notes)


def step_evaluate(out: Path) -> str:
    from lytrack import evaluation

    reference = formats.read_counts(SYNTHETIC / "paired" / "reference.csv")
    ours = formats.read_counts(SYNTHETIC / "paired" / "lytracknet.csv")
    baseline = formats.read_counts(SYNTHETIC / "paired" / "deepocsort.csv")
    errors_a = evaluation.counting_errors(ours, reference)
    errors_b = evaluation.counting_errors(baseline, reference)
    summary = evaluation.counting_summary(errors_a)
    assert summary["mape"] >= 0, "negative MAPE"
    paired = evaluation.paired_bootstrap(reference, ours, baseline, samples=2000, seed=2026)
    assert paired["delta_low"] <= paired["mean_delta"] + 1e-9, "bootstrap interval does not contain its estimate"
    wilcoxon = evaluation.wilcoxon_exact([errors_b[tree]["ape"] - errors_a[tree]["ape"] for tree in sorted(reference)])
    assert 0.0 <= wilcoxon["p"] <= 1.0, f"Wilcoxon p-value out of range: {wilcoxon['p']}"

    gt_dir = out / "gt"
    (gt_dir / "one_loop" / "gt").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SYNTHETIC / "video" / "one_loop" / "gt.txt", gt_dir / "one_loop" / "gt" / "gt.txt")
    (gt_dir / "seqmap.ini").write_text("name\none_loop\n", encoding="utf-8")
    formats.write_tracks(out / "eval_tracks" / "one_loop.txt", synthetic_tracks("one_loop"))
    tracking = evaluation.tracking_metrics(str(gt_dir), ["one_loop"], str(out / "eval_tracks"), config())
    for name in ("HOTA", "MOTA", "IDF1"):
        assert np.isfinite(tracking[name]), f"{name} is not finite: {tracking[name]}"
    return (f"MAPE {summary['mape']:.2f}%, MAE {summary['mae']:.2f}, ME {summary['me']:+.2f}; HOTA {tracking['HOTA']:.1f}, "
            f"MOTA {tracking['MOTA']:.1f}, IDF1 {tracking['IDF1']:.1f}, IDSW {tracking['IDSW']:.1f}; Wilcoxon p = {wilcoxon['p']:.4g}")


def step_chained(out: Path, weights: Path) -> str:
    """detect -> track -> count on the two-circuit video, with the model trained by this self-check."""
    from lytrack import counting, detector, tracker

    cfg = config("detector.imgsz=160", "detector.conf=0.25", f"detector.weights={weights.as_posix()}")
    detector.run_inference(cfg, str(SYNTHETIC / "video" / "two_loops" / "frames"), str(out / "chained" / "dets"), "two_loops")
    dets_file = out / "chained" / "dets" / "two_loops.txt"
    detections, meta = formats.read_detections(dets_file)
    assert meta.n_frames == 400, f"run_inference reports {meta.n_frames} frames, expected 400"
    result = tracker.track_sequence(detections, meta, cfg, frames=frames_of("two_loops"))
    formats.write_tracks(out / "chained" / "tracks" / "two_loops.txt", result.tracks)
    counted = counting.count_sequence(frames_of("two_loops"), result.tracks, cfg)
    assert counted.stop_frame == 200, f"counting stopped at frame {counted.stop_frame}, expected 200 (the return to the start)"
    assert counted.count == len(formats.unique_ids(formats.tracks_up_to(result.tracks, counted.stop_frame + 1))), "the count is not the number of distinct IDs seen up to the stop"
    boxes = sum(len(value) for value in detections.values())
    note = "" if boxes else " (one training epoch)"
    return (f"two_loops through detect, track and count: {boxes} boxes, {len(formats.unique_ids(result.tracks))} IDs, "
            f"count {counted.count}, stop at {counted.stop_frame}{note}")


def step_configs() -> str:
    """Load every ablation configuration and run it on the shortest path."""
    from lytrack import counting, detector, tracker

    detections, meta = formats.read_detections(SYNTHETIC / "video" / "one_loop" / "dets.txt")
    one_loop_frames = frames_of("one_loop")
    two_loops_frames = frames_of("two_loops")
    two_loops_tracks = synthetic_tracks("two_loops")
    notes = []
    for path in sorted((ROOT / "configs").rglob("*.yaml")):
        if path == CONFIG:
            continue
        name = path.relative_to(ROOT / "configs").as_posix()
        cfg = load_config(path, overrides=["tracker.reid.enabled=false", "detector.device=cpu", "detector.pretrained=False"])
        if name.startswith("detector/"):
            import torch

            model = detector.build_model(cfg)
            params = sum(parameter.numel() for parameter in model.model.parameters()) / 1e6
            with torch.no_grad():  # every ablation network has to run, not only build
                model.model.eval()
                model.model(torch.zeros(1, 3, 160, 160))
            notes.append(f"{name} {params:.2f}M parameters, forward pass ok")
        elif name.startswith("tracker/"):
            result = tracker.track_sequence(detections, meta, cfg, frames=one_loop_frames)
            notes.append(f"{name} {len(formats.unique_ids(result.tracks))} IDs")
        elif name.startswith("counting/"):
            result = counting.count_sequence(two_loops_frames, two_loops_tracks, cfg)
            notes.append(f"{name} stop at {result.stop_frame}")
        else:
            notes.append(name)
    assert notes, "no ablation configuration found under configs/"
    return f"{len(notes)} configurations ran: " + "; ".join(notes)


def run(out: Path, threads: int) -> int:
    import torch

    torch.set_num_threads(threads)
    results: List[List[str]] = []

    def record(name: str, function: Callable, *args):
        started = time.perf_counter()
        try:
            value = function(*args)
        except Exception as error:
            traceback.print_exc()
            results.append([name, "FAILED", f"{type(error).__name__}: {error}"])
            raise SmokeFailure(name) from error
        detail = value.name if isinstance(value, Path) else str(value)
        results.append([name, "ok", detail])
        print(f"[ok] {name} ({time.perf_counter() - started:.0f} s): {detail}", flush=True)
        return value

    try:
        record("ultralytics settings", ensure_ultralytics_config, out)
        record("third-party code", ensure_third_party)
        record("synthetic data", ensure_synthetic)
        weights = record("train", step_train, out)
        record("detect", step_detect, out, weights)
        record("validate", step_validate, out, weights)
        record("track", step_track, out)
        record("count", step_count, out)
        record("evaluate", step_evaluate, out)
        record("detect-track-count", step_chained, out, weights)
        record("ablation configs", step_configs)
    except SmokeFailure:
        pass
    finally:
        for cache in (SYNTHETIC / "detect" / "labels").glob("*.cache"):
            cache.unlink()  # ultralytics writes its label cache next to the labels; it is not part of the example
        print()
        print(f"{'step':<22}{'result':<10}detail")
        for name, status, detail in results:
            print(f"{name:<22}{status:<10}{detail}")
    return 0 if all(status == "ok" for _, status, _ in results) else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="runs/smoke", help="output directory")
    parser.add_argument("--threads", type=int, default=4, help="torch CPU threads (default: 4)")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    return run(out, args.threads)


if __name__ == "__main__":
    sys.exit(main())
