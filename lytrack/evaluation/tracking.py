"""Tracking metrics of the paper (HOTA, MOTA, IDF1, IDSW; Sec. IV-A3, Tables tab:metrics and tab:identity),
computed with the vendored TrackEval (``third_party/TrackEval``, kept unmodified; see its SOURCES.md).

TrackEval reads the MOT Challenge layout::

    <gt_dir>/<seq>/gt/gt.txt          ground truth: frame,id,x,y,w,h,flag,class,visibility
    <gt_dir>/seqmap.ini               sequence list
    <trackers_dir>/<tracker>/data/<seq>.txt   tracker output: frame,id,x,y,w,h,conf,-1,-1,-1

:func:`prepare_ground_truth` and :func:`prepare_tracker_folder` write it from the tracker's own files.
The ground truth may also be left in the tracker's format of ``lytrack.formats`` (rows ending in
``conf,-1,-1,-1``): :func:`tracking_metrics` then converts it on the fly. In both forms a row whose
seventh column is 0 is not a fruit and is left out.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import shutil
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple, Union

import numpy as np

from lytrack import formats
from lytrack.evaluation.config import evaluation_config

TRACKEVAL_DIR = Path(__file__).resolve().parents[2] / "third_party" / "TrackEval"
CLASS = "pedestrian"  # the single class of TrackEval's MOT loader (class id 1); the fruits are stored in it
TRACKEVAL_METRICS = ("HOTA", "CLEAR", "Identity")  # TrackEval metric classes: HOTA; MOTA and IDSW; IDF1
PERCENT_FIELDS = frozenset({
    "HOTA", "OWTA", "DetA", "AssA", "DetRe", "DetPr", "AssRe", "AssPr", "LocA", "HOTALocA",
    "MOTA", "MOTP", "MODA", "CLR_Re", "CLR_Pr", "CLR_F1", "MTR", "PTR", "MLR",
    "IDF1", "IDR", "IDP",
})  # ratio-valued TrackEval fields, reported in percent like the paper's tables; IDSW and the others stay counts
_LEGACY_ALIASES = {"float": float, "int": int, "bool": bool}

TracksSource = Union[str, Mapping[str, np.ndarray]]


def trackeval_root() -> Path:
    """Folder of the vendored repository: next to the ``lytrack`` package, or below the working directory."""
    for candidate in (TRACKEVAL_DIR, Path.cwd() / "third_party" / "TrackEval"):
        if (candidate / "trackeval" / "__init__.py").is_file():
            return candidate
    raise ImportError("third_party/TrackEval was not found next to the lytrack package or below the "
                      "working directory; run from the package root")


def import_trackeval():
    """Import ``trackeval`` from the vendored copy, ahead of any pip-installed one."""
    root = trackeval_root().resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    for name, module in list(sys.modules.items()):
        location = Path(getattr(module, "__file__", "") or ".").resolve()
        if (name == "trackeval" or name.startswith("trackeval.")) and root not in location.parents:
            del sys.modules[name]  # loaded from elsewhere: the pinned copy takes its place
    write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # leaves no __pycache__ inside the vendored copy
    try:
        return importlib.import_module("trackeval")
    finally:
        sys.dont_write_bytecode = write_bytecode


@contextlib.contextmanager
def _legacy_numpy_aliases():
    """Lend numpy the aliases ``np.float``, ``np.int`` and ``np.bool`` for the duration of a call.

    TrackEval commit 12c8791 still uses them and NumPy 1.24 removed them. The vendored copy stays
    unmodified, so the shim lives here and is withdrawn afterwards.
    """
    missing = {name: alias for name, alias in _LEGACY_ALIASES.items() if not hasattr(np, name)}
    for name, alias in missing.items():
        setattr(np, name, alias)
    try:
        yield
    finally:
        for name in missing:
            delattr(np, name)


def _counted_rows(tracks: np.ndarray) -> np.ndarray:
    """Ground-truth rows that count: those whose seventh column (the flag) is not 0."""
    rows = np.asarray(tracks, dtype=float).reshape(-1, formats.TRACK_COLUMNS)
    return rows[rows[:, 6] != 0]


def _ground_truth_lines(tracks: np.ndarray) -> List[str]:
    """Ground-truth rows as TrackEval wants them: the box columns, then ``zero_marked, class, visibility``.

    Every fruit that counts gets ``1,1,1``: it is evaluated, belongs to class 1 and is visible.
    """
    return [f"{int(row[0])},{int(row[1])}," + ",".join(format(value, ".10g") for value in row[2:6]) + ",1,1,1"
            for row in _counted_rows(tracks)]


def _write_ground_truth(tracks: np.ndarray, target: Path) -> int:
    """Write ground-truth rows to ``target`` as :func:`_ground_truth_lines` formats them; returns how many count."""
    lines = _ground_truth_lines(tracks)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def _read_tracks(source: TracksSource, sequence: str, file_name: Path) -> np.ndarray:
    """Track array of one sequence, from a mapping or from ``<folder>/<file_name>``."""
    if isinstance(source, Mapping):
        if sequence not in source:
            raise KeyError(f"no tracks for sequence {sequence!r}")
        rows = np.asarray(source[sequence], dtype=float)
        if rows.size == 0:
            return np.zeros((0, formats.TRACK_COLUMNS))
        if rows.ndim != 2 or rows.shape[1] < 7:
            raise ValueError(f"tracks of sequence {sequence!r} must be an (n, >= 7) array of MOT rows")
        padding = np.full((len(rows), formats.TRACK_COLUMNS - 7), -1.0)  # MOT placeholders x, y, z
        return np.concatenate([rows[:, :7], padding], axis=1)
    return formats.read_tracks(Path(source) / file_name)


def prepare_ground_truth(gt_source: TracksSource, gt_dir: str, sequences: Sequence[str]) -> Path:
    """Write the ground truth in the layout TrackEval reads.

    ``gt_source`` is either a folder of MOT files ``<seq>/gt.txt`` (the tracker's format, first seven
    columns used) or a mapping ``{seq: (n, >= 7) array}``. Writes ``<gt_dir>/<seq>/gt/gt.txt`` for
    every sequence and ``<gt_dir>/seqmap.ini`` listing them; returns ``gt_dir``.
    """
    gt_dir = Path(gt_dir)
    for sequence in sequences:
        _write_ground_truth(_read_tracks(gt_source, sequence, Path(sequence) / "gt.txt"),
                            gt_dir / sequence / "gt" / "gt.txt")
    seqmap = gt_dir / "seqmap.ini"
    listed = []  # keep the sequences an earlier call already listed
    if seqmap.is_file():
        listed = [line.strip() for line in seqmap.read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
    listed += [sequence for sequence in sequences if sequence not in listed]
    seqmap.write_text("\n".join(["name", *listed]) + "\n", encoding="utf-8")
    return gt_dir


def prepare_tracker_folder(tracks: TracksSource, trackers_dir: str, sequences: Sequence[str],
                           tracker_name: str = "lytracknet") -> Path:
    """Write tracker results in the layout TrackEval reads: ``<trackers_dir>/<tracker_name>/data/<seq>.txt``.

    ``tracks`` is either a folder of MOT files ``<seq>.txt``, which are copied, or a mapping
    ``{seq: (n, >= 7) array}``, which is written with :func:`lytrack.formats.write_tracks`.
    Returns the tracker folder ``<trackers_dir>/<tracker_name>``.
    """
    data_dir = Path(trackers_dir) / tracker_name / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for sequence in sequences:
        target = data_dir / f"{sequence}.txt"
        if isinstance(tracks, Mapping):
            formats.write_tracks(target, _read_tracks(tracks, sequence, Path(f"{sequence}.txt")))
        else:
            shutil.copyfile(Path(tracks) / f"{sequence}.txt", target)
    return data_dir.parent


def _last_frame(path: Path) -> int:
    """Largest 1-based frame index in a MOT file (0 when the file has no row)."""
    tracks = formats.read_tracks(path)
    return int(tracks[:, 0].max()) if tracks.size else 0


def _sequence_length(gt_file: Path, tracker_file: Path) -> int:
    """Number of frames of a sequence: the last frame that the ground truth or the tracker annotates.

    TrackEval rejects rows beyond the length, so both files have to be looked at.
    """
    return max(_last_frame(gt_file), _last_frame(tracker_file))


def _tracker_folder(tracks_dir: Path, sequences: Sequence[str], tracker_name: str,
                    staging: Path) -> Tuple[Path, str]:
    """Locate the tracker results: ``(trackers folder, tracker name)``.

    ``tracks_dir`` either holds the MOT files ``<seq>.txt`` themselves, which are staged into the
    temporary ``staging`` folder, or it is a TrackEval trackers folder with exactly one ``<tracker>/data/``.
    """
    if all((tracks_dir / f"{sequence}.txt").is_file() for sequence in sequences):
        trackers = staging / "trackers"
        prepare_tracker_folder(tracks_dir, trackers, sequences, tracker_name)
        return trackers, tracker_name
    folders = sorted(entry.name for entry in tracks_dir.iterdir()
                     if entry.is_dir() and (entry / "data").is_dir()) if tracks_dir.is_dir() else []
    if len(folders) != 1:
        missing = [sequence for sequence in sequences if not (tracks_dir / f"{sequence}.txt").is_file()]
        raise ValueError(f"{tracks_dir} neither holds a MOT file for every sequence (missing: {missing}) "
                         f"nor exactly one <tracker>/data folder (found: {folders})")
    return tracks_dir, folders[0]


def tracking_metrics(gt_dir: str, sequences: List[str], tracks_dir: str, cfg=None) -> Dict[str, float]:
    """HOTA, MOTA, IDF1 (percent) and IDSW (a count) through TrackEval, each averaged over ``sequences``.

    ``gt_dir`` holds ``<seq>/gt/gt.txt``, in the layout of :func:`prepare_ground_truth` or in the
    tracker's format (it is converted into a temporary copy). ``tracks_dir`` holds the tracker results,
    either as MOT files ``<seq>.txt`` or as a trackers folder with one ``<tracker>/data/``. Boxes match
    at IoU ``cfg.evaluation.trackeval_threshold`` (0.5) for MOTA, IDF1 and IDSW; HOTA uses its own
    19 localization thresholds and is averaged over them. The keys are ``cfg.evaluation.trackeval_metrics``,
    ``["HOTA", "MOTA", "IDF1", "IDSW"]`` by default; any summary field of TrackEval's HOTA, CLEAR and
    Identity metrics may be named.
    """
    config = evaluation_config(cfg)
    sequences = list(sequences)
    if not sequences:
        raise ValueError("sequences must name at least one sequence")
    gt_dir, tracks_dir = Path(gt_dir), Path(tracks_dir)
    with ExitStack() as stack:
        staging = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="lytrack_trackeval_")))
        gt_folder = staging / "gt"
        trackers_folder, tracker = _tracker_folder(tracks_dir, sequences, config["trackeval_tracker_name"], staging)
        lengths = {}
        for sequence in sequences:
            gt_file = gt_dir / sequence / "gt" / "gt.txt"
            if not gt_file.is_file():
                raise FileNotFoundError(f"no ground truth for sequence {sequence!r}: {gt_file}")
            staged = gt_folder / sequence / "gt" / "gt.txt"
            if not _write_ground_truth(formats.read_tracks(gt_file), staged):
                raise ValueError(f"sequence {sequence!r} has no ground-truth box, its metrics are undefined")
            tracker_file = trackers_folder / tracker / "data" / f"{sequence}.txt"
            lengths[sequence] = _sequence_length(staged, tracker_file)

        trackeval = import_trackeval()
        data_config = {
            "GT_FOLDER": str(gt_folder),
            "TRACKERS_FOLDER": str(trackers_folder),
            "TRACKERS_TO_EVAL": [tracker],
            "BENCHMARK": "LyTrackNet",
            "SPLIT_TO_EVAL": "train",
            "SKIP_SPLIT_FOL": True,
            "SEQ_INFO": lengths,
            "CLASSES_TO_EVAL": [CLASS],
            "TRACKER_SUB_FOLDER": "data",
            "DO_PREPROC": True,
            "PRINT_CONFIG": False,
        }
        metrics_config = {"METRICS": list(TRACKEVAL_METRICS), "THRESHOLD": float(config["trackeval_threshold"]),
                          "PRINT_CONFIG": False}
        eval_config = {
            "USE_PARALLEL": False,
            "PRINT_RESULTS": False,
            "PRINT_CONFIG": False,
            "TIME_PROGRESS": False,
            "OUTPUT_SUMMARY": False,
            "OUTPUT_DETAILED": False,
            "PLOT_CURVES": False,
            "LOG_ON_ERROR": None,  # the default would write error_log.txt into the vendored copy
        }
        dataset = trackeval.datasets.MotChallenge2DBox(data_config)
        metrics = [getattr(trackeval.metrics, name)(metrics_config) for name in TRACKEVAL_METRICS]
        with _legacy_numpy_aliases(), contextlib.redirect_stdout(io.StringIO()):
            output_res, output_msg = trackeval.Evaluator(eval_config).evaluate([dataset], metrics)
        if output_msg[dataset.get_name()][tracker] != "Success":
            raise RuntimeError(f"TrackEval could not evaluate {tracker!r}: {output_msg[dataset.get_name()][tracker]}")

        # res[seq][class][metric][field]. Each sequence gets one value per summary field of each
        # metric, reduced the way TrackEval's own summary tables reduce it (_BaseMetric._summary_row):
        # the array fields of HOTA, one value per localization threshold 0.05, 0.10, ..., 0.95, are
        # averaged (the HOTA of Luiten et al., 2021); the other fields are scalars. "(0)" fields
        # would be the value at the single threshold 0.05 and are not reported.
        res = output_res[dataset.get_name()][tracker]
        sources = {}  # reported name: (metric name, field, holds one value per threshold)
        for metric in metrics:
            for field in metric.summary_fields:
                value = res[sequences[0]][CLASS][metric.get_name()][field]
                sources[field] = (metric.get_name(), field, np.ndim(value) > 0)
        result: Dict[str, float] = {}
        for reported in config["trackeval_metrics"]:
            if reported not in sources:
                raise ValueError(f"unknown tracking metric {reported!r}; available: {sorted(sources)}")
            metric_name, field, per_threshold = sources[reported]
            values = []
            for sequence in sequences:  # the paper averages over the sequences; COMBINED_SEQ would pool the boxes
                value = np.asarray(res[sequence][CLASS][metric_name][field], dtype=float)
                if not np.all(np.isfinite(value)):
                    raise ValueError(f"tracking metric {reported!r} is undefined for a sequence; every sequence "
                                     "needs ground-truth boxes that count")
                values.append(float(value.mean()))
            mean = sum(values) / len(values)
            result[reported] = 100.0 * mean if reported in PERCENT_FIELDS else mean
        return result
