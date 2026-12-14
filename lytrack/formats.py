"""File formats exchanged between the stages of LyTrackNet.

Coordinate convention
---------------------
Every box stored in a file uses the pixel coordinate system of the *original video
frame*: origin at the top-left corner, ``x`` growing to the right, ``y`` growing
down. Boxes are ``xywh`` (top-left corner plus width and height). Frame indices are
0-based in the detection format and 1-based in the track format, as MOT Challenge
tools require. Only the tracker converts between this system and the 640 x 640
detector input; the other stages never need to.

Detection file (detector -> tracker), ``<dets_dir>/<seq>.txt``
    One detection per line, whitespace separated::

        frame x y w h conf

    Lines starting with ``#`` are comments.

Sequence meta file, ``<dets_dir>/<seq>.json``
    ``{"width": W, "height": H, "fps": F, "n_frames": N, "video": path or null}``
    where ``W`` and ``H`` are the size of the original frames.

Track file (tracker -> counting and evaluation), ``<tracks_dir>/<seq>.txt``
    MOT Challenge format, one box per line::

        frame id x y w h conf x y z

    ``frame`` is 1-based, ``id`` starts at 1, ``conf`` is -1 when unknown and the
    last three columns are the MOT placeholders for the 3D location (all -1).
    Ground truth for TrackEval uses the same layout under ``<gt_dir>/<seq>/gt/gt.txt``
    together with a ``<gt_dir>/seqmap.ini`` file.

Count table (counting -> evaluation), ``counts.csv``
    ``sequence,count,n_frames,stop_frame``. ``stop_frame`` is the 0-based frame at
    which counting stopped, or ``n_frames - 1`` when automatic stopping is off or
    never triggered.

Reference and predicted counts, ``*.csv``
    ``tree,count`` with one row per tree. MAPE, MAE, ME, the paired bootstrap and
    the Wilcoxon test all work on two such files (reference and predicted).
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

DET_COLUMNS = 6
TRACK_COLUMNS = 10


@dataclass
class SequenceMeta:
    """Size and timing of the original frames a sequence refers to."""

    width: int
    height: int
    fps: float = 30.0
    n_frames: int = 0
    video: Optional[str] = None


def write_detections(path, detections: Dict[int, np.ndarray], meta: SequenceMeta) -> None:
    """Write a detection file and its meta file.

    ``detections`` maps a 0-based frame index to an array of shape ``(n, 5)`` holding
    ``x, y, w, h, conf`` in original-frame pixels.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# frame x y w h conf  (original-frame pixels, frame is 0-based)"]
    for frame in sorted(detections):
        for box in np.asarray(detections[frame], dtype=float).reshape(-1, 5):
            lines.append(f"{frame} " + " ".join(f"{value:.3f}" for value in box))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")


def read_detections(path) -> Tuple[Dict[int, np.ndarray], SequenceMeta]:
    """Read a detection file and its meta file written by :func:`write_detections`."""
    path = Path(path)
    rows: Dict[int, List[List[float]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [float(value) for value in line.split()]
        if len(parts) != DET_COLUMNS:
            raise ValueError(f"{path}: expected {DET_COLUMNS} columns, got {line!r}")
        rows.setdefault(int(parts[0]), []).append(parts[1:])
    meta_file = path.with_suffix(".json")
    meta = SequenceMeta(**json.loads(meta_file.read_text(encoding="utf-8"))) if meta_file.exists() else SequenceMeta(width=0, height=0)
    return {frame: np.asarray(value, dtype=float).reshape(-1, 5) for frame, value in rows.items()}, meta


def read_tracks(path) -> np.ndarray:
    """Read a MOT Challenge track file into an array of shape ``(n, 10)``."""
    path = Path(path)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [float(value) for value in line.replace(",", " ").split()]
        if len(parts) < 7:
            raise ValueError(f"{path}: expected at least 7 columns, got {line!r}")
        rows.append(parts[:7] + [-1.0] * (TRACK_COLUMNS - 7))
    return np.asarray(rows, dtype=float).reshape(-1, TRACK_COLUMNS)


def write_tracks(path, tracks: np.ndarray) -> None:
    """Write tracks given as an array of shape ``(n, >= 7)`` in MOT Challenge format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tracks = np.asarray(tracks, dtype=float)
    tracks = tracks.reshape(-1, tracks.shape[-1]) if tracks.size else tracks.reshape(0, TRACK_COLUMNS)
    lines = []
    for row in tracks:
        row = list(row[:7]) + [-1.0] * (TRACK_COLUMNS - 7)
        lines.append(f"{int(row[0])},{int(row[1])}," + ",".join(f"{value:.2f}" for value in row[2:]))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def unique_ids(tracks: np.ndarray) -> List[int]:
    """Distinct track IDs of a track array, sorted."""
    tracks = np.asarray(tracks, dtype=float).reshape(-1, TRACK_COLUMNS)
    return sorted({int(value) for value in tracks[:, 1]})


def tracks_up_to(tracks: np.ndarray, last_frame: Optional[int]) -> np.ndarray:
    """Rows of a track array whose 1-based frame is at most ``last_frame`` (all rows when ``None``)."""
    tracks = np.asarray(tracks, dtype=float).reshape(-1, TRACK_COLUMNS)
    if last_frame is None or tracks.size == 0:
        return tracks
    return tracks[tracks[:, 0] <= last_frame]


def fps(seconds_per_frame: Iterable[float]) -> float:
    """Frames per second from the per-frame wall-clock seconds (zero entries are ignored)."""
    seconds = [float(value) for value in seconds_per_frame if value > 0]
    return len(seconds) / sum(seconds) if seconds else 0.0


def write_counts_table(path, rows: Iterable[dict]) -> None:
    """Write ``counts.csv`` rows with the keys ``sequence, count, n_frames, stop_frame``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sequence", "count", "n_frames", "stop_frame"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def read_counts_table(path) -> List[dict]:
    """Read a ``counts.csv`` written by :func:`write_counts_table`."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_counts(path) -> Dict[str, int]:
    """Read a ``tree,count`` file into ``{tree: count}``."""
    counts: Dict[str, int] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            counts[row["tree"]] = int(float(row["count"]))
    return counts


def write_counts(path, counts: Dict[str, int]) -> None:
    """Write a ``tree,count`` file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tree", "count"])
        for tree in sorted(counts):
            writer.writerow([tree, counts[tree]])
